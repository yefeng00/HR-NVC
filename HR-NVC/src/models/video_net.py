import torch
from torch import nn
import torch.nn.functional as F

from .layers import (
    DepthConv,
    DepthConvBlock,
    ResBlock,
    ResidualBlockWithStride,
    ResidualBlockUpsample,
    ResidualBlock,
    UNet,
    DepthConvBlock2,
    subpel_conv1x1,
)
from .common_model import BaseFrame, padding_tensor
from .entropy_models import MvConditionHyperPriorEntropy, ResConditionHyperPriorEntropy
from ..global_motion import (
    affine_flow_field,
    params_to_matrix,
    scale_theta_translation,
)


backward_grid = [{} for _ in range(9)]


def add_grid_cache(flow):
    device_id = -1 if flow.device == torch.device("cpu") else flow.device.index
    if str(flow.size()) not in backward_grid[device_id]:
        N, _, H, W = flow.size()
        tensor_hor = (
            torch.linspace(-1.0, 1.0, W, device=flow.device, dtype=torch.float32)
            .view(1, 1, 1, W)
            .expand(N, -1, H, -1)
        )
        tensor_ver = (
            torch.linspace(-1.0, 1.0, H, device=flow.device, dtype=torch.float32)
            .view(1, 1, H, 1)
            .expand(N, -1, -1, W)
        )
        backward_grid[device_id][str(flow.size())] = torch.cat(
            [tensor_hor, tensor_ver], 1
        )


def torch_warp(feature, flow):
    device_id = -1 if feature.device == torch.device("cpu") else feature.device.index
    add_grid_cache(flow)
    flow = torch.cat(
        [
            flow[:, 0:1, :, :] / ((feature.size(3) - 1.0) / 2.0),
            flow[:, 1:2, :, :] / ((feature.size(2) - 1.0) / 2.0),
        ],
        1,
    )

    grid = backward_grid[device_id][str(flow.size())] + flow
    return torch.nn.functional.grid_sample(
        input=feature,
        grid=grid.permute(0, 2, 3, 1),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def flow_warp(im, flow):
    return torch_warp(im, flow)


def bilinear_upsample(x):
    height, width = x.shape[-2:]
    return F.interpolate(
        x, (height * 2, width * 2), mode="bilinear", align_corners=False
    )


def bilinear_downsample(x):
    height, width = x.shape[-2:]
    return F.interpolate(
        x, (height // 2, width // 2), mode="bilinear", align_corners=False
    )


class MEBasic(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(8, 32, 7, 1, padding=3)
        self.conv2 = nn.Conv2d(32, 64, 7, 1, padding=3)
        self.conv3 = nn.Conv2d(64, 32, 7, 1, padding=3)
        self.conv4 = nn.Conv2d(32, 16, 7, 1, padding=3)
        self.conv5 = nn.Conv2d(16, 2, 7, 1, padding=3)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.conv5(x)
        return x


class ME_Spynet(nn.Module):
    def __init__(self):
        super().__init__()
        self.L = 4
        self.moduleBasic = torch.nn.ModuleList([MEBasic() for _ in range(self.L)])

    def forward(self, im1, im2, flow_init=None):
        batchsize = im1.size()[0]
        im1_pre = im1
        im2_pre = im2

        im1_list = [im1_pre]
        im2_list = [im2_pre]
        for level in range(self.L - 1):
            im1_list.append(F.avg_pool2d(im1_list[level], kernel_size=2, stride=2))
            im2_list.append(F.avg_pool2d(im2_list[level], kernel_size=2, stride=2))

        shape_fine = im2_list[self.L - 1].size()
        zero_shape = [batchsize, 2, shape_fine[2] // 2, shape_fine[3] // 2]
        flow = torch.zeros(zero_shape, dtype=im1.dtype, device=im1.device)
        if flow_init != None:
            flow_init = bilinear_downsample(flow_init) * 0.5
            flow_init = bilinear_downsample(flow_init) * 0.5
            flow_init = bilinear_downsample(flow_init) * 0.5
            flow = flow_init
        for level in range(self.L):
            flow_up = bilinear_upsample(flow) * 2.0
            img_index = self.L - 1 - level
            flow = flow_up + self.moduleBasic[level](
                torch.cat(
                    [
                        im1_list[img_index],
                        flow_warp(im2_list[img_index], flow_up),
                        flow_up,
                    ],
                    1,
                )
            )

        return flow


class UNet2(nn.Module):
    def __init__(self, in_ch=64, out_ch=64, inplace=False):
        super().__init__()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv1 = DepthConvBlock2(in_ch, 32, inplace=inplace)
        self.conv2 = DepthConvBlock2(32, 64, inplace=inplace)
        self.conv3 = DepthConvBlock2(64, 128, inplace=inplace)

        self.context_refine = nn.Sequential(
            DepthConvBlock2(128, 128, inplace=inplace),
            DepthConvBlock2(128, 128, inplace=inplace),
            DepthConvBlock2(128, 128, inplace=inplace),
            DepthConvBlock2(128, 128, inplace=inplace),
        )

        self.up3 = subpel_conv1x1(128, 64, 2)
        self.up_conv3 = DepthConvBlock2(128, 64, inplace=inplace)

        self.up2 = subpel_conv1x1(64, 32, 2)
        self.up_conv2 = DepthConvBlock2(64, out_ch, inplace=inplace)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.max_pool(x1)

        x2 = self.conv2(x2)
        x3 = self.max_pool(x2)

        x3 = self.conv3(x3)
        x3 = self.context_refine(x3)

        d3 = self.up3(x3)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.up_conv3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.up_conv2(d2)
        return d2


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.PReLU(out_planes),
    )


class IFBlock(nn.Module):
    def __init__(self, in_planes=16, c=64):
        super(IFBlock, self).__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
        )
        self.lastconv = nn.ConvTranspose2d(c, 4, 4, 2, 1)

    def forward(self, x, flow, scale):
        if scale != 1:
            x = F.interpolate(
                x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False
            )
        if flow != None:
            flow = (
                F.interpolate(
                    flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False
                )
                * 1.0
                / scale
            )
            x = torch.cat((x, flow), 1)
        x = self.conv0(x)
        x = self.convblock(x) + x
        tmp = self.lastconv(x)
        tmp = F.interpolate(
            tmp, scale_factor=scale * 2, mode="bilinear", align_corners=False
        )
        flow = tmp[:, :4] * scale * 2
        return flow


class Scaling(nn.Module):
    def __init__(self, channel):
        super(Scaling, self).__init__()
        self.base = nn.Parameter(torch.ones((4, channel, 1, 1)))

    def forward(self, idx):
        return self.base[idx : idx + 1]


class ScalingBase(nn.Module):
    def __init__(self, channel):
        super(ScalingBase, self).__init__()
        self.base = nn.Parameter(torch.ones((3, channel, 1, 1)))

    def forward(self, lambda_):
        if lambda_ == 1.3:
            return self.base[0:1]
        elif lambda_ == 0.6:
            return self.base[1:2]
        elif lambda_ == 0.2:
            return self.base[2:3]
        return None


class FeatExtractor(nn.Module):
    def __init__(self, c_in=3, c_out=64, stride=1):
        super(FeatExtractor, self).__init__()
        self.layer = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1)
        self.layers = nn.ModuleList(
            [nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1) for _ in range(3)]
        )

    def forward(self, x, i):
        x = self.layers[i](x)
        return x


class FeatAdaptor(nn.Module):
    def __init__(self, c_in=3, c_out=64):
        super(FeatAdaptor, self).__init__()
        self.layer = nn.ModuleList([nn.Conv2d(c_in, c_out, 1) for _ in range(3)])

    def forward(self, x, f, i):
        x = self.layer[i](torch.cat([x, f], 1))
        return x


class FeatureExtractor(nn.Module):
    def __init__(self, channel=64):
        super().__init__()
        channel_2 = 64
        channel_3 = 96
        self.conv1 = nn.Conv2d(channel, channel, 3, stride=1, padding=1)
        self.res_block1 = ResBlock(channel)
        self.conv2 = nn.Conv2d(channel, channel_2, 3, stride=2, padding=1)
        self.res_block2 = ResBlock(channel_2)
        self.conv3 = nn.Conv2d(channel_2, channel_3, 3, stride=2, padding=1)
        self.res_block3 = ResBlock(channel_3)

    def forward(self, feature):
        feature1 = self.conv1(feature)
        feature1 = self.res_block1(feature1)

        feature2 = self.conv2(feature1)
        feature2 = self.res_block2(feature2)

        feature3 = self.conv3(feature2)
        feature3 = self.res_block3(feature3)
        return feature1, feature2, feature3


class FeatRec(nn.Module):
    def __init__(self, c_in=48, c_prior=32, c_out=3):
        super(FeatRec, self).__init__()
        channel = 48
        self.feature_conv = nn.Sequential(
            nn.Conv2d(c_in + c_prior, channel, 3, stride=1, padding=1),
            UNet(channel, channel),
            UNet(channel, channel),
        )
        self.recon_conv = nn.Conv2d(channel, c_out, 3, stride=1, padding=1)

    def forward(self, x):
        feature = self.feature_conv(x)
        recon = self.recon_conv(feature)
        return recon, feature


class EncoderResNet_3Layer(nn.Module):
    def __init__(self, c_out=128):
        super(EncoderResNet_3Layer, self).__init__()
        channel = 48
        channel_2 = 64
        channel_3 = 96
        self.conv1 = nn.Conv2d(channel + 3, channel_2, 3, stride=2, padding=1)
        self.res1 = ResBlock(
            channel_2 * 2, bottleneck=True, slope=0.1, end_with_relu=True
        )

        self.conv2 = nn.Conv2d(channel_2 * 2, channel_3, 3, stride=2, padding=1)
        self.res2 = ResBlock(
            channel_3 * 2, bottleneck=True, slope=0.1, end_with_relu=True
        )

        self.conv3 = nn.Conv2d(channel_3 * 2, channel_3, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(channel_3, c_out, 3, stride=2, padding=1)

        self.attn3 = LinearGlobalIntraContextKVFirst(channel_3)
        self.fused3 = nn.Sequential(
            DepthConvBlock(channel_3 * 2, channel_3),
            DepthConvBlock(channel_3, channel_3),
        )
        self.reduction3 = nn.Sequential(
            DepthConvBlock(channel_3 * 2, channel_3),
            DepthConvBlock(channel_3, channel_3),
        )
        self.condition3 = nn.Sequential(
            DepthConvBlock(channel_3 * 3, channel_3 * 2),
            DepthConvBlock(channel_3 * 2, channel_3),
        )

        self.attn2 = LinearGlobalIntraContextKVFirst(channel_2)
        self.fused2 = nn.Sequential(
            DepthConvBlock(channel_2 * 2, channel_2),
            DepthConvBlock(channel_2, channel_2),
        )
        self.reduction2 = nn.Sequential(
            DepthConvBlock(channel_2 * 2, channel_2),
            DepthConvBlock(channel_2, channel_2),
        )
        self.condition2 = nn.Sequential(
            DepthConvBlock(channel_2 * 3, channel_2 * 2),
            DepthConvBlock(channel_2 * 2, channel_2),
        )

    def forward(
        self,
        x,
        context1,
        context2,
        context3,
        f_ref_rec_l_2,
        f_ref_rec_r_2,
        f_ref_rec_l_3,
        f_ref_rec_r_3,
        quant_step,
    ):
        feature = self.conv1(torch.cat([x, context1], dim=1))

        context_attn_l2 = self.attn2(feature, f_ref_rec_l_2)
        context_attn_r2 = self.attn2(feature, f_ref_rec_r_2)
        context2_attn = self.fused2(torch.cat([context_attn_l2, context_attn_r2], 1))

        context2_refine = self.reduction2(torch.cat([context2, context2_attn], dim=1))
        condition2 = self.condition2(
            torch.cat([feature, context2, context2_attn], dim=1)
        )
        condition2 = torch.sigmoid(condition2)

        feature = self.res1(torch.cat([feature, condition2 * context2_refine], dim=1))
        feature = feature * quant_step
        feature = self.conv2(feature)

        context_attn_l3 = self.attn3(feature, f_ref_rec_l_3)
        context_attn_r3 = self.attn3(feature, f_ref_rec_r_3)
        context3_attn = self.fused3(torch.cat([context_attn_l3, context_attn_r3], 1))

        context3_refine = self.reduction3(torch.cat([context3, context3_attn], dim=1))
        condition3 = self.condition3(
            torch.cat([feature, context3, context3_attn], dim=1)
        )
        condition3 = torch.sigmoid(condition3)

        feature = self.res2(torch.cat([feature, condition3 * context3_refine], dim=1))
        feature = self.conv3(feature)
        feature = self.conv4(feature)
        return feature


class DecoderResNet_3Layer(nn.Module):
    def __init__(self, c_in=128, c_out=64):
        super(DecoderResNet_3Layer, self).__init__()
        channel_2 = 64
        channel_3 = 96
        self.up1 = nn.Sequential(
            nn.Conv2d(c_in, channel_3 * 2**2, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(channel_3, channel_3 * 2**2, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
        )
        self.res1 = ResBlock(
            channel_3 * 2, bottleneck=True, slope=0.1, end_with_relu=True
        )
        self.up3 = nn.Sequential(
            nn.Conv2d(channel_3 * 2, channel_2 * 2**2, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
        )
        self.res2 = ResBlock(
            channel_2 * 2, bottleneck=True, slope=0.1, end_with_relu=True
        )
        self.up4 = nn.Sequential(
            nn.Conv2d(channel_2 * 2, c_out * 2**2, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
        )

        self.attn3 = LinearGlobalIntraContextKVFirst(channel_3)
        self.fused3 = nn.Sequential(
            DepthConvBlock(channel_3 * 2, channel_3),
            DepthConvBlock(channel_3, channel_3),
        )
        self.reduction3 = nn.Sequential(
            DepthConvBlock(channel_3 * 2, channel_3),
            DepthConvBlock(channel_3, channel_3),
        )
        self.condition3 = nn.Sequential(
            DepthConvBlock(channel_3 * 3, channel_3 * 2),
            DepthConvBlock(channel_3 * 2, channel_3),
        )

        self.attn2 = LinearGlobalIntraContextKVFirst(channel_2)
        self.fused2 = nn.Sequential(
            DepthConvBlock(channel_2 * 2, channel_2),
            DepthConvBlock(channel_2, channel_2),
        )
        self.reduction2 = nn.Sequential(
            DepthConvBlock(channel_2 * 2, channel_2),
            DepthConvBlock(channel_2, channel_2),
        )
        self.condition2 = nn.Sequential(
            DepthConvBlock(channel_2 * 3, channel_2 * 2),
            DepthConvBlock(channel_2 * 2, channel_2),
        )

    def forward(
        self,
        feature,
        context2,
        context3,
        f_ref_rec_l_2,
        f_ref_rec_r_2,
        f_ref_rec_l_3,
        f_ref_rec_r_3,
        quant_step,
    ):
        feature = self.up1(feature)
        feature = self.up2(feature)

        context_attn_l3 = self.attn3(feature, f_ref_rec_l_3)
        context_attn_r3 = self.attn3(feature, f_ref_rec_r_3)
        context3_attn = self.fused3(torch.cat([context_attn_l3, context_attn_r3], 1))

        context3_refine = self.reduction3(torch.cat([context3, context3_attn], dim=1))
        condition3 = self.condition3(
            torch.cat([feature, context3, context3_attn], dim=1)
        )
        condition3 = torch.sigmoid(condition3)

        feature = self.res1(torch.cat([feature, condition3 * context3_refine], dim=1))
        feature = self.up3(feature)
        feature = feature * quant_step

        context_attn_l2 = self.attn2(feature, f_ref_rec_l_2)
        context_attn_r2 = self.attn2(feature, f_ref_rec_r_2)
        context2_attn = self.fused2(torch.cat([context_attn_l2, context_attn_r2], 1))

        context2_refine = self.reduction2(torch.cat([context2, context2_attn], dim=1))
        condition2 = self.condition2(
            torch.cat([feature, context2, context2_attn], dim=1)
        )
        condition2 = torch.sigmoid(condition2)

        feature = self.res2(torch.cat([feature, condition2 * context2_refine], dim=1))
        feature = self.up4(feature)
        return feature


class MotionCompensation(nn.Module):
    def __init__(self):
        super().__init__()
        self.align = OffsetDiversity()

    def forward(
        self, f_ref_rec, f_ref_rec_2, f_ref_rec_3, mv_rec, mv_rec_2, mv_rec_3, x_pred
    ):
        context_1_init = flow_warp(f_ref_rec, mv_rec)
        context_1 = self.align(
            f_ref_rec, torch.cat((context_1_init, x_pred, mv_rec), dim=1), mv_rec
        )
        context_2 = flow_warp(f_ref_rec_2, mv_rec_2)
        context_3 = flow_warp(f_ref_rec_3, mv_rec_3)
        return context_1, context_2, context_3


class ContextRefine(nn.Module):
    def __init__(self, c_in=48):
        super().__init__()
        channel = 48
        channel_2 = 64
        channel_3 = 96

        self.conv3_up = nn.Sequential(
            nn.Conv2d(channel_3, channel_3 * 2**2, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
        )
        self.res_block3_up = ResBlock(channel_3)
        self.conv3_out = nn.Conv2d(channel_3, channel_3, 3, padding=1)
        self.res_block3_out = ResBlock(channel_3)
        self.conv2_up = nn.Sequential(
            nn.Conv2d(
                channel_2 + channel_3, channel_2 * 2**2, kernel_size=3, padding=1
            ),
            nn.PixelShuffle(2),
        )
        self.res_block2_up = ResBlock(channel_2)
        self.conv2_out = nn.Conv2d(channel_2 + channel_3, channel_2, 3, padding=1)
        self.res_block2_out = ResBlock(channel_2)
        self.conv1_out = nn.Conv2d(channel + channel_2, c_in, 3, padding=1)
        self.res_block1_out = ResBlock(c_in)

    def forward(
        self,
        f_pred_l,
        f_pred_l_2,
        f_pred_l_3,
        f_pred_r,
        f_pred_r_2,
        f_pred_r_3,
        feature_mul_l,
        feature_mul_l_2,
        feature_mul_l_3,
        feature_mul_r,
        feature_mul_r_2,
        feature_mul_r_3,
    ):
        feature_mul_l = torch.sigmoid(feature_mul_l)
        feature_mul_r = torch.sigmoid(feature_mul_r)
        feature_mul_l_2 = torch.sigmoid(feature_mul_l_2)
        feature_mul_r_2 = torch.sigmoid(feature_mul_r_2)
        feature_mul_l_3 = torch.sigmoid(feature_mul_l_3)
        feature_mul_r_3 = torch.sigmoid(feature_mul_r_3)

        mul_sum = feature_mul_l + feature_mul_r
        feature_mul_l = feature_mul_l / mul_sum
        feature_mul_r = feature_mul_r / mul_sum

        mul_sum_2 = feature_mul_l_2 + feature_mul_r_2
        feature_mul_l_2 = feature_mul_l_2 / mul_sum_2
        feature_mul_r_2 = feature_mul_r_2 / mul_sum_2

        mul_sum_3 = feature_mul_l_3 + feature_mul_r_3
        feature_mul_l_3 = feature_mul_l_3 / mul_sum_3
        feature_mul_r_3 = feature_mul_r_3 / mul_sum_3

        context_1 = f_pred_l * feature_mul_l + f_pred_r * feature_mul_r
        context_2 = f_pred_l_2 * feature_mul_l_2 + f_pred_r_2 * feature_mul_r_2
        context_3 = f_pred_l_3 * feature_mul_l_3 + f_pred_r_3 * feature_mul_r_3

        context3_up = self.conv3_up(context_3)
        context3_up = self.res_block3_up(context3_up)
        context3_out = self.conv3_out(context_3)
        context3_out = self.res_block3_out(context3_out)
        context2_up = self.conv2_up(torch.cat((context3_up, context_2), dim=1))
        context2_up = self.res_block2_up(context2_up)
        context2_out = self.conv2_out(torch.cat((context3_up, context_2), dim=1))
        context2_out = self.res_block2_out(context2_out)
        context1_out = self.conv1_out(torch.cat((context2_up, context_1), dim=1))
        context1_out = self.res_block1_out(context1_out)
        context1 = context_1 + context1_out
        context2 = context_2 + context2_out
        context3 = context_3 + context3_out
        return context1, context2, context3


class OffsetDiversity(nn.Module):
    def __init__(
        self,
        in_channel=48,
        aux_feature_num=48 + 3 + 2,
        offset_num=2,
        group_num=16,
        max_residue_magnitude=40,
        inplace=False,
    ):
        super().__init__()
        self.in_channel = in_channel
        self.offset_num = offset_num
        self.group_num = group_num
        self.max_residue_magnitude = max_residue_magnitude
        self.conv_offset = nn.Sequential(
            nn.Conv2d(aux_feature_num, 64, 3, 2, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=inplace),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=inplace),
            nn.Conv2d(64, 3 * group_num * offset_num, 3, 1, 1),
        )
        self.fusion = nn.Conv2d(
            in_channel * offset_num, in_channel, 1, 1, groups=group_num
        )

    def forward(self, x, aux_feature, flow):
        B, C, H, W = x.shape
        out = self.conv_offset(aux_feature)
        out = bilinear_upsample(out)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        mask = torch.sigmoid(mask)
        offset = self.max_residue_magnitude * torch.tanh(torch.cat((o1, o2), dim=1))
        offset = offset + flow.repeat(1, self.group_num * self.offset_num, 1, 1)

        offset = offset.view(B * self.group_num * self.offset_num, 2, H, W)
        mask = mask.view(B * self.group_num * self.offset_num, 1, H, W)
        x = x.view(B * self.group_num, C // self.group_num, H, W)
        x = x.repeat(self.offset_num, 1, 1, 1)
        x = flow_warp(x, offset)
        x = x * mask
        x = x.view(B, C * self.offset_num, H, W)
        x = self.fusion(x)

        return x


class EncoderResNetWCond_3Layer(nn.Module):
    def __init__(self, c_in=64, c_mid=96, c_out=128, c_prior=0, slope=0.01):
        super().__init__()
        self.c_mid = c_mid
        self.c_out = c_out
        self.down1 = ResidualBlockWithStride(c_in, c_mid, stride=2)
        self.dblock1 = DepthConvBlock(c_mid, c_mid)

        self.down2 = ResidualBlockWithStride(c_mid + 4, c_mid, stride=2)
        self.dblock2 = DepthConvBlock(c_mid, c_mid)

        self.down3 = ResidualBlockWithStride(c_mid * 2 + 4, c_mid, stride=2)
        self.dblock3 = DepthConvBlock(c_mid, c_mid)

        self.dblock4_0 = DepthConvBlock(c_mid, c_out)
        self.dblock4_1 = DepthConvBlock(c_mid + c_prior, c_out)
        self.dblock4_2 = DepthConvBlock(c_mid + c_prior, c_out)
        self.dblock4_3 = DepthConvBlock(c_mid + c_prior * 2, c_out)
        self.down4 = ResidualBlockWithStride(c_out, c_out)
        self.dblock5 = DepthConvBlock(c_out, c_out)

        self.adaptor = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, stride=2, padding=1),
            nn.LeakyReLU(negative_slope=slope, inplace=False),
            nn.Conv2d(c_mid, c_mid, 3, stride=1, padding=1),
        )

    def forward(
        self,
        x_l,
        x_small_l,
        x_ref_small_l,
        x_r,
        x_small_r,
        x_ref_small_r,
        x_pred,
        prior1,
        prior2,
        scalars=None,
    ):
        x_l = self.down1(x_l)
        x_l = self.dblock1(x_l)

        x_l = self.down2(torch.cat([x_l, x_small_l, x_ref_small_l], 1))
        x_l = self.dblock2(x_l)

        x_r = self.down1(x_r)
        x_r = self.dblock1(x_r)

        x_r = self.down2(torch.cat([x_r, x_small_r, x_ref_small_r], 1))
        x_r = self.dblock2(x_r)

        x = self.down3(torch.cat([x_l, x_r, x_pred], 1))
        x = self.dblock3(x)

        x = x * scalars

        if prior1 is None and prior2 is None:
            x = self.dblock4_0(torch.cat([x], dim=1))
        elif prior1 is None:
            prior2 = self.adaptor(prior2)
            x = self.dblock4_1(torch.cat([x, prior2], dim=1))
        elif prior2 is None:
            prior1 = self.adaptor(prior1)
            x = self.dblock4_2(torch.cat([x, prior1], dim=1))
        else:
            prior1 = self.adaptor(prior1)
            prior2 = self.adaptor(prior2)
            x = self.dblock4_3(torch.cat([x, prior1, prior2], dim=1))
        x = self.down4(x)
        x = self.dblock5(x)
        return x


class DecoderResNetGCond_3Layer(nn.Module):
    def __init__(self, c_in=128, c_out=64):
        super().__init__()
        c_mid = c_in
        self.dblock1 = DepthConvBlock(c_in, c_mid)
        self.up1 = ResidualBlockUpsample(c_mid, c_mid, 2)

        self.dblock2 = DepthConvBlock(c_mid, c_mid)
        self.up2 = ResidualBlockUpsample(c_mid, c_mid, 2)

        self.dblock3 = DepthConv(4, c_mid)
        self.rblock3 = ResidualBlock(c_mid * 2, c_mid * 2)

        self.up4 = ResidualBlockUpsample(c_mid, c_mid, 2)
        self.adaptor = DepthConv(2, c_mid)
        self.dblock4 = DepthConvBlock(c_mid * 2, c_mid)

        self.up5 = ResidualBlockUpsample(c_mid, c_mid, 2)
        self.dblock5 = DepthConvBlock(c_mid, c_mid)

        self.conv3 = nn.Conv2d(c_mid, c_out, 3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(c_mid, c_out, 3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(c_mid, c_out, 3, stride=1, padding=1)

    def forward(self, x, x_ref_small_l, x_ref_small_r, x_pred, scalars=None):
        x = self.dblock1(x)
        x = self.up1(x)

        x = self.dblock2(x)
        feature = self.up2(x)

        f_pred = self.dblock3(x_pred)
        x_l, x_r = self.rblock3(torch.cat([feature, f_pred], dim=1)).chunk(2, 1)

        x_l = x_l * scalars
        mv_l_3, mul_pixel_l_3 = self.conv3(x_l).split([2, 1], dim=1)

        x_l = self.up4(x_l)
        f_pred_l = self.adaptor(x_ref_small_l)
        x_l = self.dblock4(torch.cat([x_l, f_pred_l], dim=1))
        mv_l_2, mul_pixel_l_2 = self.conv4(x_l).split([2, 1], dim=1)

        x_l = self.up5(x_l)
        x_l = self.dblock5(x_l)
        mv_l, mul_pixel_l = self.conv5(x_l).split([2, 1], dim=1)

        x_r = x_r * scalars
        mv_r_3, mul_pixel_r_3 = self.conv3(x_r).split([2, 1], dim=1)

        x_r = self.up4(x_r)
        f_pred_r = self.adaptor(x_ref_small_r)
        x_r = self.dblock4(torch.cat([x_r, f_pred_r], dim=1))
        mv_r_2, mul_pixel_r_2 = self.conv4(x_r).split([2, 1], dim=1)

        x_r = self.up5(x_r)
        x_r = self.dblock5(x_r)
        mv_r, mul_pixel_r = self.conv5(x_r).split([2, 1], dim=1)

        return (
            mv_l,
            mul_pixel_l,
            mv_r,
            mul_pixel_r,
            mv_l_2,
            mul_pixel_l_2,
            mv_r_2,
            mul_pixel_r_2,
            mv_l_3,
            mul_pixel_l_3,
            mv_r_3,
            mul_pixel_r_3,
            feature,
        )


class LinearGlobalIntraContextKVFirst(nn.Module):
    def __init__(self, dim=32, num_heads=2, kv_downsample=1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.kv_downsample = max(1, int(kv_downsample))

        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.q_dw = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=False
        )
        self.k_dw = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=False
        )
        self.v_dw = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=False
        )

        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.reprojection = nn.Sequential(
            DepthConvBlock(dim, dim), DepthConvBlock(dim, dim)
        )

    def _downsample_kv(self, x):
        if self.kv_downsample == 1:
            return x
        return F.avg_pool2d(
            x, kernel_size=self.kv_downsample, stride=self.kv_downsample
        )

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        assert C == self.dim, f"channel mismatch: {C} != {self.dim}"

        q = self.q_proj(x1)
        q = self.q_dw(q)
        Nq = H * W
        q = q.view(B, self.num_heads, self.head_dim, Nq)

        x2_ds = self._downsample_kv(x2)
        k = self.k_proj(x2_ds)
        v = self.v_proj(x2_ds)
        k = self.k_dw(k)
        v = self.v_dw(v)
        Hk, Wk = k.shape[2], k.shape[3]
        Nk = Hk * Wk
        k = k.view(B, self.num_heads, self.head_dim, Nk)
        v = v.view(B, self.num_heads, self.head_dim, Nk)

        k = F.softmax(k, dim=-1)

        q = F.softmax(q, dim=2)

        context = torch.matmul(k, v.transpose(-1, -2))

        attended = torch.matmul(context.transpose(-1, -2), q)

        attended = attended.contiguous().view(B, self.num_heads * self.head_dim, Nq)
        attended = attended.view(B, self.dim, H, W)

        out = self.out_proj(attended)
        out = self.reprojection(out)

        return out


class PVrFrame(BaseFrame):
    def __init__(self):
        super().__init__()
        self.block0 = IFBlock()
        self.block1 = IFBlock()
        self.mv_encoder = EncoderResNetWCond_3Layer(
            c_in=2, c_prior=64, c_mid=64, c_out=64
        )
        self.mv_decoder = DecoderResNetGCond_3Layer(c_in=64, c_out=3)
        self.mv_entropy = MvConditionHyperPriorEntropy(c_in=64, c_prior=64)
        self.scalar_mv_encoder_base = ScalingBase(64)
        self.scalar_mv_decoder_base = ScalingBase(64)
        self.optic_flow = ME_Spynet()
        self.feature_adaptor_I = FeatExtractor(c_in=3, c_out=48, stride=1)
        self.feature_adaptor_P = FeatAdaptor(c_in=51, c_out=48)
        self.feature_extractor = FeatureExtractor(channel=48)
        self.motion_compensation = MotionCompensation()
        self.context_refine = ContextRefine(c_in=48)
        self.r_encoder = EncoderResNet_3Layer(c_out=128)
        self.r_decoder = DecoderResNet_3Layer(c_in=128, c_out=32)
        self.r_entropy = ResConditionHyperPriorEntropy(c_in=128, c_prior=128)
        self.feature_rec = FeatRec(c_in=48, c_prior=32, c_out=3)
        self.scalar_res_encoder_base = ScalingBase(128)
        self.scalar_res_decoder_base = ScalingBase(64)
        self.scalar_mv_encoder = Scaling(64)
        self.scalar_mv_decoder = Scaling(64)
        self.scalar_res_encoder = Scaling(128)
        self.scalar_res_decoder = Scaling(64)

        self.sub_models = {
            "block0": self.block0,
            "block1": self.block1,
            "mv_encoder": self.mv_encoder,
            "mv_decoder": self.mv_decoder,
            "mv_entropy": self.mv_entropy,
            "scalar_mv_encoder_base": self.scalar_mv_encoder_base,
            "scalar_mv_decoder_base": self.scalar_mv_decoder_base,
            "optic_flow": self.optic_flow,
            "feature_adaptor_I": self.feature_adaptor_I,
            "feature_adaptor_P": self.feature_adaptor_P,
            "feature_extractor": self.feature_extractor,
            "motion_compensation": self.motion_compensation,
            "context_refine": self.context_refine,
            "r_encoder": self.r_encoder,
            "r_decoder": self.r_decoder,
            "r_entropy": self.r_entropy,
            "feature_rec": self.feature_rec,
            "scalar_res_encoder_base": self.scalar_res_encoder_base,
            "scalar_res_decoder_base": self.scalar_res_decoder_base,
            "scalar_mv_encoder": self.scalar_mv_encoder,
            "scalar_mv_decoder": self.scalar_mv_decoder,
            "scalar_res_encoder": self.scalar_res_encoder,
            "scalar_res_decoder": self.scalar_res_decoder,
        }
        self.sub_model_names = list(self.sub_models.keys())
        self.global_motion_estimator = None
        self.global_motion_quantizer = None
        self.global_motion_enabled = True
        self.gm_gate_threshold = 1.0
        self.gm_err_margin = 1.0

    def set_global_motion(self, estimator, quantizer):
        self.global_motion_estimator = estimator
        self.global_motion_quantizer = quantizer

    @property
    def use_global_motion(self):
        return (
            self.global_motion_enabled
            and self.global_motion_estimator is not None
            and self.global_motion_quantizer is not None
        )

    def global_motion_warps(
        self,
        theta,
        gates,
        x,
        x_ref_rec_l,
        x_ref_rec_r,
        x_ref_rec_l_small,
        x_ref_rec_r_small,
        x_ref_rec_l_small2,
        x_ref_rec_r_small2,
    ):
        _, _, h0, w0 = x.shape
        _, _, h, w = x_ref_rec_l_small.shape
        _, _, h2, w2 = x_ref_rec_l_small2.shape
        batch = x.shape[0]

        def side(theta_s, gate, ref, ref_s, ref_s2):
            if not gate:
                flow = x.new_zeros((batch, 2, h0, w0))
                flow_s = x.new_zeros((batch, 2, h, w))
                flow_s2 = x.new_zeros((batch, 2, h2, w2))
                return flow, flow_s, flow_s2, ref, ref_s, ref_s2
            flow = affine_flow_field(theta_s, h0, w0)
            flow_s = affine_flow_field(scale_theta_translation(theta_s, 0.5), h, w)
            flow_s2 = affine_flow_field(scale_theta_translation(theta_s, 0.25), h2, w2)
            return (
                flow,
                flow_s,
                flow_s2,
                flow_warp(ref, flow),
                flow_warp(ref_s, flow_s),
                flow_warp(ref_s2, flow_s2),
            )

        flow_l, flow_l_s, flow_l_s2, warp_l, warp_l_s, warp_l_s2 = side(
            theta[0:1], gates[0], x_ref_rec_l, x_ref_rec_l_small, x_ref_rec_l_small2
        )
        flow_r, flow_r_s, flow_r_s2, warp_r, warp_r_s, warp_r_s2 = side(
            theta[1:2], gates[1], x_ref_rec_r, x_ref_rec_r_small, x_ref_rec_r_small2
        )
        return (
            flow_l,
            flow_r,
            flow_l_s,
            flow_r_s,
            flow_l_s2,
            flow_r_s2,
            warp_l,
            warp_r,
            warp_l_s,
            warp_r_s,
            warp_l_s2,
            warp_r_s2,
        )

    def identity_global_motion(
        self,
        x,
        x_ref_rec_l,
        x_ref_rec_r,
        x_ref_rec_l_small,
        x_ref_rec_r_small,
        x_ref_rec_l_small2,
        x_ref_rec_r_small2,
    ):
        _, _, h0, w0 = x.shape
        _, _, h, w = x_ref_rec_l_small.shape
        _, _, h2, w2 = x_ref_rec_l_small2.shape
        batch = x.shape[0]
        flow = x.new_zeros((batch, 2, h0, w0))
        flow_s = x.new_zeros((batch, 2, h, w))
        flow_s2 = x.new_zeros((batch, 2, h2, w2))
        return (
            flow,
            flow,
            flow_s,
            flow_s,
            flow_s2,
            flow_s2,
            x_ref_rec_l,
            x_ref_rec_r,
            x_ref_rec_l_small,
            x_ref_rec_r_small,
            x_ref_rec_l_small2,
            x_ref_rec_r_small2,
        )

    def global_motion_align(
        self,
        x,
        x_ref_rec_l,
        x_ref_rec_r,
        x_ref_rec_l_small,
        x_ref_rec_r_small,
        x_ref_rec_l_small2,
        x_ref_rec_r_small2,
    ):
        estimator = self.global_motion_estimator
        quantizer = self.global_motion_quantizer
        params = torch.cat(
            [estimator(x, x_ref_rec_l), estimator(x, x_ref_rec_r)], dim=0
        )
        idx_gm = quantizer.quantize(params)
        params_dq = quantizer.dequantize(idx_gm).to(x.dtype)
        translations = params_dq[:, -2:]
        gates = [
            int(g)
            for g in (
                translations.abs().max(dim=1).values > self.gm_gate_threshold
            ).tolist()
        ]
        theta = params_to_matrix(params_dq, estimator.motion_model)
        with torch.no_grad():
            for i, ref in enumerate((x_ref_rec_l, x_ref_rec_r)):
                if gates[i]:
                    flow = affine_flow_field(theta[i : i + 1], x.shape[2], x.shape[3])
                    error_identity = (x - ref).abs().mean()
                    error_aligned = (x - flow_warp(ref, flow)).abs().mean()
                    gates[i] = int(error_aligned < error_identity * self.gm_err_margin)
        self._gm_stream = quantizer.pack_frame_gated(idx_gm, gates)
        gm_bits = float(quantizer.frame_bits_gated(gates))
        assert (1 + len(self._gm_stream)) * 8 == gm_bits
        return (gm_bits,) + self.global_motion_warps(
            theta,
            gates,
            x,
            x_ref_rec_l,
            x_ref_rec_r,
            x_ref_rec_l_small,
            x_ref_rec_r_small,
            x_ref_rec_l_small2,
            x_ref_rec_r_small2,
        )

    def global_motion_restore(
        self,
        gm_stream,
        x,
        x_ref_rec_l,
        x_ref_rec_r,
        x_ref_rec_l_small,
        x_ref_rec_r_small,
        x_ref_rec_l_small2,
        x_ref_rec_r_small2,
    ):
        quantizer = self.global_motion_quantizer
        idx_gm, gates = quantizer.unpack_frame_gated(gm_stream)
        params_dq = quantizer.dequantize(idx_gm.to(x.device)).to(x.dtype)
        theta = params_to_matrix(params_dq, quantizer.motion_model)
        return self.global_motion_warps(
            theta,
            gates,
            x,
            x_ref_rec_l,
            x_ref_rec_r,
            x_ref_rec_l_small,
            x_ref_rec_r_small,
            x_ref_rec_l_small2,
            x_ref_rec_r_small2,
        )

    def process_vr_mv(self, lambda_val):
        mv_enc_base = self.scalar_mv_encoder_base(lambda_val)
        mv_dec_base = self.scalar_mv_decoder_base(lambda_val)
        return mv_enc_base, mv_dec_base

    def process_vr_res(self, lambda_val):
        r_enc_base = self.scalar_res_encoder_base(lambda_val)
        r_dec_base = self.scalar_res_decoder_base(lambda_val)
        return r_enc_base, r_dec_base

    def process_vr_scalar(self, lambda_val):
        mv_enc_scalar = self.scalar_mv_encoder(lambda_val)
        mv_dec_scalar = self.scalar_mv_decoder(lambda_val)
        r_enc_scalar = self.scalar_res_encoder(lambda_val)
        r_dec_scalar = self.scalar_res_decoder(lambda_val)
        return mv_enc_scalar, mv_dec_scalar, r_enc_scalar, r_dec_scalar

    def process_infos(self, x, infos, ref_l=-1, ref_r=-1):
        x_ref_rec_l = infos[ref_l]["x_ref_rec"] if "x_ref_rec" in infos[ref_l] else x
        f_ref_rec_l = infos[ref_l]["f_ref_rec"] if "f_ref_rec" in infos[ref_l] else None
        mv_tprior_l = infos[ref_l]["mv_tprior"] if "mv_tprior" in infos[ref_l] else None
        mv_ctx_l = infos[ref_l]["mv_ctx"] if "mv_ctx" in infos[ref_l] else None
        res_tprior_l = (
            infos[ref_l]["res_tprior"] if "res_tprior" in infos[ref_l] else None
        )

        x_ref_rec_r = infos[ref_r]["x_ref_rec"] if "x_ref_rec" in infos[ref_r] else x
        f_ref_rec_r = infos[ref_r]["f_ref_rec"] if "f_ref_rec" in infos[ref_r] else None
        mv_tprior_r = infos[ref_r]["mv_tprior"] if "mv_tprior" in infos[ref_r] else None
        mv_ctx_r = infos[ref_r]["mv_ctx"] if "mv_ctx" in infos[ref_r] else None
        res_tprior_r = (
            infos[ref_r]["res_tprior"] if "res_tprior" in infos[ref_r] else None
        )
        return (
            x_ref_rec_l,
            f_ref_rec_l,
            mv_tprior_l,
            mv_ctx_l,
            res_tprior_l,
            x_ref_rec_r,
            f_ref_rec_r,
            mv_tprior_r,
            mv_ctx_r,
            res_tprior_r,
        )

    def forward(
        self,
        x,
        infos=None,
        idx=-1,
        ref_l=-1,
        ref_r=-1,
        layer=-1,
        qp=None,
        ec_mode="forward",
    ):
        if infos is None:
            infos = {}
        mv_enc_base, mv_dec_base = self.process_vr_mv(infos[idx]["lambda"])
        r_enc_base, r_dec_base = self.process_vr_res(infos[idx]["lambda"])
        (
            mv_enc_scalar,
            mv_dec_scalar,
            r_enc_scalar,
            r_dec_scalar,
        ) = self.process_vr_scalar(qp)
        (
            x_ref_rec_l,
            f_ref_rec_l,
            mv_tprior_l,
            mv_ctx_l,
            res_tprior_l,
            x_ref_rec_r,
            f_ref_rec_r,
            mv_tprior_r,
            mv_ctx_r,
            res_tprior_r,
        ) = self.process_infos(x, infos, ref_l, ref_r)

        x_small, x_ref_rec_l_small, x_ref_rec_r_small = (
            bilinear_downsample(x),
            bilinear_downsample(x_ref_rec_l),
            bilinear_downsample(x_ref_rec_r),
        )
        x_small2, x_ref_rec_l_small2, x_ref_rec_r_small2 = (
            bilinear_downsample(x_small),
            bilinear_downsample(x_ref_rec_l_small),
            bilinear_downsample(x_ref_rec_r_small),
        )
        _, _, h, w = x_small.shape
        _, _, h2, w2 = x_small2.shape
        if self.use_global_motion:
            (
                gm_bits,
                est_mv_l_affine,
                est_mv_r_affine,
                est_mv_l_affine_small,
                est_mv_r_affine_small,
                est_mv_l_affine_small2,
                est_mv_r_affine_small2,
                x_ref_rec_l_affine,
                x_ref_rec_r_affine,
                x_ref_rec_l_small_affine,
                x_ref_rec_r_small_affine,
                x_ref_rec_l_small2_affine,
                x_ref_rec_r_small2_affine,
            ) = self.global_motion_align(
                x,
                x_ref_rec_l,
                x_ref_rec_r,
                x_ref_rec_l_small,
                x_ref_rec_r_small,
                x_ref_rec_l_small2,
                x_ref_rec_r_small2,
            )
        else:
            gm_bits = 0.0
            (
                est_mv_l_affine,
                est_mv_r_affine,
                est_mv_l_affine_small,
                est_mv_r_affine_small,
                est_mv_l_affine_small2,
                est_mv_r_affine_small2,
                x_ref_rec_l_affine,
                x_ref_rec_r_affine,
                x_ref_rec_l_small_affine,
                x_ref_rec_r_small_affine,
                x_ref_rec_l_small2_affine,
                x_ref_rec_r_small2_affine,
            ) = self.identity_global_motion(
                x,
                x_ref_rec_l,
                x_ref_rec_r,
                x_ref_rec_l_small,
                x_ref_rec_r_small,
                x_ref_rec_l_small2,
                x_ref_rec_r_small2,
            )

        x_ref_rec_l_small2_affine_inflate = padding_tensor(
            x_ref_rec_l_small2_affine, 16
        )
        x_ref_rec_r_small2_affine_inflate = padding_tensor(
            x_ref_rec_r_small2_affine, 16
        )
        est_mv_ref_l_small2_inflate = (
            self.optic_flow(
                x_ref_rec_r_small2_affine_inflate, x_ref_rec_l_small2_affine_inflate
            )
            * 0.5
        )
        est_mv_ref_r_small2_inflate = (
            self.optic_flow(
                x_ref_rec_l_small2_affine_inflate, x_ref_rec_r_small2_affine_inflate
            )
            * 0.5
        )

        img0 = x_ref_rec_l_small2_affine_inflate
        img1 = x_ref_rec_r_small2_affine_inflate
        scale = [2, 1]
        flow_inflate = torch.cat(
            [est_mv_ref_l_small2_inflate, est_mv_ref_r_small2_inflate], 1
        )
        warped_img0 = flow_warp(img0, flow_inflate[:, :2])
        warped_img1 = flow_warp(img1, flow_inflate[:, 2:])
        stu = [self.block0, self.block1]
        for i in range(2):
            flow_d = stu[i](
                torch.cat((img0, img1, warped_img0, warped_img1), 1),
                flow_inflate,
                scale=scale[i],
            )
            flow_inflate = flow_inflate + flow_d
            warped_img0 = flow_warp(img0, flow_inflate[:, :2])
            warped_img1 = flow_warp(img1, flow_inflate[:, 2:])
        flow = flow_inflate[:, :, :h2, :w2]

        x_small_inflate = padding_tensor(x_small, 16)
        x_ref_rec_l_small_affine_inflate = padding_tensor(x_ref_rec_l_small_affine, 16)
        x_ref_rec_r_small_affine_inflate = padding_tensor(x_ref_rec_r_small_affine, 16)
        est_mv_ref_l_small_inflate = (
            self.optic_flow(
                x_ref_rec_r_small_affine_inflate, x_ref_rec_l_small_affine_inflate
            )
            * 0.5
        )
        est_mv_ref_r_small_inflate = (
            self.optic_flow(
                x_ref_rec_l_small_affine_inflate, x_ref_rec_r_small_affine_inflate
            )
            * 0.5
        )
        est_mv_ref_l_small = est_mv_ref_l_small_inflate[:, :, :h, :w]
        est_mv_ref_r_small = est_mv_ref_r_small_inflate[:, :, :h, :w]

        est_mv_l_small_inflate = self.optic_flow(
            x_small_inflate, x_ref_rec_l_small_affine_inflate
        )
        est_mv_r_small_inflate = self.optic_flow(
            x_small_inflate, x_ref_rec_r_small_affine_inflate
        )
        est_mv_l_small = est_mv_l_small_inflate[:, :, :h, :w]
        est_mv_r_small = est_mv_r_small_inflate[:, :, :h, :w]
        est_mv_l = self.optic_flow(x, x_ref_rec_l_affine, est_mv_l_small)
        est_mv_r = self.optic_flow(x, x_ref_rec_r_affine, est_mv_r_small)
        mv_y = self.mv_encoder(
            est_mv_l,
            est_mv_l_small,
            est_mv_ref_l_small,
            est_mv_r,
            est_mv_r_small,
            est_mv_ref_r_small,
            flow,
            mv_ctx_l,
            mv_ctx_r,
            scalars=mv_enc_base * mv_enc_scalar,
        )

        if ec_mode == "encode":
            mv_bytes, mv_latent_hat = self.mv_entropy.compress(
                mv_y, mv_tprior_l, mv_tprior_r
            )
            mv_rate = torch.tensor(len(mv_bytes) * 8.0)
        else:
            mv_rate, mv_latent_hat = self.mv_entropy(mv_y, mv_tprior_l, mv_tprior_r)
        (
            mv_rec_l,
            pixel_mul_l,
            mv_rec_r,
            pixel_mul_r,
            mv_rec_l_2,
            pixel_mul_l_2,
            mv_rec_r_2,
            pixel_mul_r_2,
            mv_rec_l_3,
            pixel_mul_l_3,
            mv_rec_r_3,
            pixel_mul_r_3,
            mv_ctx,
        ) = self.mv_decoder(
            mv_latent_hat,
            est_mv_ref_l_small,
            est_mv_ref_r_small,
            flow,
            scalars=mv_dec_base * mv_dec_scalar,
        )

        mv_rec_l = mv_rec_l + est_mv_l_affine
        mv_rec_r = mv_rec_r + est_mv_r_affine
        mv_rec_l_2 = mv_rec_l_2 + est_mv_l_affine_small
        mv_rec_r_2 = mv_rec_r_2 + est_mv_r_affine_small
        mv_rec_l_3 = mv_rec_l_3 + est_mv_l_affine_small2
        mv_rec_r_3 = mv_rec_r_3 + est_mv_r_affine_small2

        x_pred_l = flow_warp(x_ref_rec_l, mv_rec_l)
        x_pred_r = flow_warp(x_ref_rec_r, mv_rec_r)

        layer_r = layer
        layer_l = layer
        if f_ref_rec_l is None:
            f_ref_rec_l = self.feature_adaptor_I(x_ref_rec_l, layer_l)
        else:
            f_ref_rec_l_P = self.feature_adaptor_P(x_ref_rec_l, f_ref_rec_l, layer_l)
            f_ref_rec_l = f_ref_rec_l_P
        f_ref_rec_l, f_ref_rec_l_2, f_ref_rec_l_3 = self.feature_extractor(f_ref_rec_l)
        f_pred_l, f_pred_l_2, f_pred_l_3 = self.motion_compensation(
            f_ref_rec_l,
            f_ref_rec_l_2,
            f_ref_rec_l_3,
            mv_rec_l,
            mv_rec_l_2,
            mv_rec_l_3,
            x_pred_l,
        )

        if f_ref_rec_r is None:
            f_ref_rec_r = self.feature_adaptor_I(x_ref_rec_r, layer_r)
        else:
            f_ref_rec_r_P = self.feature_adaptor_P(x_ref_rec_r, f_ref_rec_r, layer_r)
            f_ref_rec_r = f_ref_rec_r_P
        f_ref_rec_r, f_ref_rec_r_2, f_ref_rec_r_3 = self.feature_extractor(f_ref_rec_r)
        f_pred_r, f_pred_r_2, f_pred_r_3 = self.motion_compensation(
            f_ref_rec_r,
            f_ref_rec_r_2,
            f_ref_rec_r_3,
            mv_rec_r,
            mv_rec_r_2,
            mv_rec_r_3,
            x_pred_r,
        )

        f_pred, f_pred_2, f_pred_3 = self.context_refine(
            f_pred_l,
            f_pred_l_2,
            f_pred_l_3,
            f_pred_r,
            f_pred_r_2,
            f_pred_r_3,
            pixel_mul_l,
            pixel_mul_l_2,
            pixel_mul_l_3,
            pixel_mul_r,
            pixel_mul_r_2,
            pixel_mul_r_3,
        )

        res_latent = self.r_encoder(
            x,
            f_pred,
            f_pred_2,
            f_pred_3,
            f_ref_rec_l_2,
            f_ref_rec_r_2,
            f_ref_rec_l_3,
            f_ref_rec_r_3,
            r_enc_base * r_enc_scalar,
        )
        if ec_mode == "encode":
            res_bytes, res_latent_hat = self.r_entropy.compress(
                res_latent, res_tprior_l, res_tprior_r, f_pred_3
            )
            res_rate = torch.tensor(len(res_bytes) * 8.0)
        else:
            res_rate, res_latent_hat = self.r_entropy(
                res_latent, res_tprior_l, res_tprior_r, f_pred_3
            )
        f_res_rec = self.r_decoder(
            res_latent_hat,
            f_pred_2,
            f_pred_3,
            f_ref_rec_l_2,
            f_ref_rec_r_2,
            f_ref_rec_l_3,
            f_ref_rec_r_3,
            r_dec_base * r_dec_scalar,
        )
        x_rec, f_rec = self.feature_rec(torch.cat([f_res_rec, f_pred], dim=1))

        infos[idx].update(
            {
                "mv_tprior": mv_latent_hat,
                "res_tprior": res_latent_hat,
                "f_ref_rec": f_rec,
                "mv_ctx": mv_ctx,
            }
        )
        if ec_mode == "encode":
            infos[idx].update(
                {
                    "stream": mv_bytes,
                    "res_stream": res_bytes,
                    "gm_stream": self._gm_stream if self.use_global_motion else b"",
                    "mv_y_shape": (mv_y.shape[2], mv_y.shape[3]),
                    "res_y_shape": (res_latent.shape[2], res_latent.shape[3]),
                }
            )
        bit = {"mv": mv_rate, "res": res_rate}
        if self.use_global_motion:
            bit["gm"] = mv_rate.new_tensor(gm_bits)
        return x_rec, bit, infos

    def compress(
        self,
        x,
        infos=None,
        idx=-1,
        ref_l=-1,
        ref_r=-1,
        layer=-1,
        qp=None,
        ec_mode="encode",
    ):
        return self.forward(
            x,
            infos,
            idx=idx,
            ref_l=ref_l,
            ref_r=ref_r,
            layer=layer,
            qp=qp,
            ec_mode=ec_mode,
        )

    def update(self, force=False):
        self.mv_entropy.update(force=force)
        self.r_entropy.update(force=force)

    def decompress(self, infos=None, idx=-1, ref_l=-1, ref_r=-1, layer=-1, qp=None):
        if infos is None:
            infos = {}
        lambda_val = infos[idx]["lambda"]
        _, mv_dec_base = self.process_vr_mv(lambda_val)
        _, r_dec_base = self.process_vr_res(lambda_val)
        _, mv_dec_scalar, _, r_dec_scalar = self.process_vr_scalar(qp)

        (
            x_ref_rec_l,
            f_ref_rec_l,
            mv_tprior_l,
            _,
            res_tprior_l,
            x_ref_rec_r,
            f_ref_rec_r,
            mv_tprior_r,
            _,
            res_tprior_r,
        ) = self.process_infos(None, infos, ref_l, ref_r)

        mv_stream = infos[idx]["stream"]
        res_stream = infos[idx]["res_stream"]
        mv_y_h, mv_y_w = infos[idx]["mv_y_shape"]
        res_y_h, res_y_w = infos[idx]["res_y_shape"]

        x_ref_rec_l_small, x_ref_rec_r_small = bilinear_downsample(
            x_ref_rec_l
        ), bilinear_downsample(x_ref_rec_r)
        x_ref_rec_l_small2, x_ref_rec_r_small2 = bilinear_downsample(
            x_ref_rec_l_small
        ), bilinear_downsample(x_ref_rec_r_small)
        _, _, h, w = x_ref_rec_l_small.shape
        _, _, h2, w2 = x_ref_rec_l_small2.shape

        if self.use_global_motion:
            (
                est_mv_l_affine,
                est_mv_r_affine,
                est_mv_l_affine_small,
                est_mv_r_affine_small,
                est_mv_l_affine_small2,
                est_mv_r_affine_small2,
                x_ref_rec_l_affine,
                x_ref_rec_r_affine,
                x_ref_rec_l_small_affine,
                x_ref_rec_r_small_affine,
                x_ref_rec_l_small2_affine,
                x_ref_rec_r_small2_affine,
            ) = self.global_motion_restore(
                infos[idx]["gm_stream"],
                x_ref_rec_l,
                x_ref_rec_l,
                x_ref_rec_r,
                x_ref_rec_l_small,
                x_ref_rec_r_small,
                x_ref_rec_l_small2,
                x_ref_rec_r_small2,
            )
        else:
            (
                est_mv_l_affine,
                est_mv_r_affine,
                est_mv_l_affine_small,
                est_mv_r_affine_small,
                est_mv_l_affine_small2,
                est_mv_r_affine_small2,
                x_ref_rec_l_affine,
                x_ref_rec_r_affine,
                x_ref_rec_l_small_affine,
                x_ref_rec_r_small_affine,
                x_ref_rec_l_small2_affine,
                x_ref_rec_r_small2_affine,
            ) = self.identity_global_motion(
                x_ref_rec_l,
                x_ref_rec_l,
                x_ref_rec_r,
                x_ref_rec_l_small,
                x_ref_rec_r_small,
                x_ref_rec_l_small2,
                x_ref_rec_r_small2,
            )

        x_ref_rec_l_small2_affine_inflate = padding_tensor(
            x_ref_rec_l_small2_affine, 16
        )
        x_ref_rec_r_small2_affine_inflate = padding_tensor(
            x_ref_rec_r_small2_affine, 16
        )
        est_mv_ref_l_small2_inflate = (
            self.optic_flow(
                x_ref_rec_r_small2_affine_inflate, x_ref_rec_l_small2_affine_inflate
            )
            * 0.5
        )
        est_mv_ref_r_small2_inflate = (
            self.optic_flow(
                x_ref_rec_l_small2_affine_inflate, x_ref_rec_r_small2_affine_inflate
            )
            * 0.5
        )

        img0 = x_ref_rec_l_small2_affine_inflate
        img1 = x_ref_rec_r_small2_affine_inflate
        scale = [2, 1]
        flow_inflate = torch.cat(
            [est_mv_ref_l_small2_inflate, est_mv_ref_r_small2_inflate], 1
        )
        warped_img0 = flow_warp(img0, flow_inflate[:, :2])
        warped_img1 = flow_warp(img1, flow_inflate[:, 2:])
        stu = [self.block0, self.block1]
        for i in range(2):
            flow_d = stu[i](
                torch.cat((img0, img1, warped_img0, warped_img1), 1),
                flow_inflate,
                scale=scale[i],
            )
            flow_inflate = flow_inflate + flow_d
            warped_img0 = flow_warp(img0, flow_inflate[:, :2])
            warped_img1 = flow_warp(img1, flow_inflate[:, 2:])
        flow = flow_inflate[:, :, :h2, :w2]

        x_ref_rec_l_small_affine_inflate = padding_tensor(x_ref_rec_l_small_affine, 16)
        x_ref_rec_r_small_affine_inflate = padding_tensor(x_ref_rec_r_small_affine, 16)
        est_mv_ref_l_small_inflate = (
            self.optic_flow(
                x_ref_rec_r_small_affine_inflate, x_ref_rec_l_small_affine_inflate
            )
            * 0.5
        )
        est_mv_ref_r_small_inflate = (
            self.optic_flow(
                x_ref_rec_l_small_affine_inflate, x_ref_rec_r_small_affine_inflate
            )
            * 0.5
        )
        est_mv_ref_l_small = est_mv_ref_l_small_inflate[:, :, :h, :w]
        est_mv_ref_r_small = est_mv_ref_r_small_inflate[:, :, :h, :w]

        mv_latent_hat = self.mv_entropy.decompress(
            mv_y_h, mv_y_w, mv_tprior_l, mv_tprior_r, mv_stream
        )
        (
            mv_rec_l,
            pixel_mul_l,
            mv_rec_r,
            pixel_mul_r,
            mv_rec_l_2,
            pixel_mul_l_2,
            mv_rec_r_2,
            pixel_mul_r_2,
            mv_rec_l_3,
            pixel_mul_l_3,
            mv_rec_r_3,
            pixel_mul_r_3,
            mv_ctx,
        ) = self.mv_decoder(
            mv_latent_hat,
            est_mv_ref_l_small,
            est_mv_ref_r_small,
            flow,
            scalars=mv_dec_base * mv_dec_scalar,
        )

        mv_rec_l = mv_rec_l + est_mv_l_affine
        mv_rec_r = mv_rec_r + est_mv_r_affine
        mv_rec_l_2 = mv_rec_l_2 + est_mv_l_affine_small
        mv_rec_r_2 = mv_rec_r_2 + est_mv_r_affine_small
        mv_rec_l_3 = mv_rec_l_3 + est_mv_l_affine_small2
        mv_rec_r_3 = mv_rec_r_3 + est_mv_r_affine_small2

        x_pred_l = flow_warp(x_ref_rec_l, mv_rec_l)
        x_pred_r = flow_warp(x_ref_rec_r, mv_rec_r)

        layer_l = layer
        layer_r = layer
        if f_ref_rec_l is None:
            f_ref_rec_l = self.feature_adaptor_I(x_ref_rec_l, layer_l)
        else:
            f_ref_rec_l_P = self.feature_adaptor_P(x_ref_rec_l, f_ref_rec_l, layer_l)
            f_ref_rec_l = f_ref_rec_l_P
        f_ref_rec_l, f_ref_rec_l_2, f_ref_rec_l_3 = self.feature_extractor(f_ref_rec_l)
        f_pred_l, f_pred_l_2, f_pred_l_3 = self.motion_compensation(
            f_ref_rec_l,
            f_ref_rec_l_2,
            f_ref_rec_l_3,
            mv_rec_l,
            mv_rec_l_2,
            mv_rec_l_3,
            x_pred_l,
        )

        if f_ref_rec_r is None:
            f_ref_rec_r = self.feature_adaptor_I(x_ref_rec_r, layer_r)
        else:
            f_ref_rec_r_P = self.feature_adaptor_P(x_ref_rec_r, f_ref_rec_r, layer_r)
            f_ref_rec_r = f_ref_rec_r_P
        f_ref_rec_r, f_ref_rec_r_2, f_ref_rec_r_3 = self.feature_extractor(f_ref_rec_r)
        f_pred_r, f_pred_r_2, f_pred_r_3 = self.motion_compensation(
            f_ref_rec_r,
            f_ref_rec_r_2,
            f_ref_rec_r_3,
            mv_rec_r,
            mv_rec_r_2,
            mv_rec_r_3,
            x_pred_r,
        )

        f_pred, f_pred_2, f_pred_3 = self.context_refine(
            f_pred_l,
            f_pred_l_2,
            f_pred_l_3,
            f_pred_r,
            f_pred_r_2,
            f_pred_r_3,
            pixel_mul_l,
            pixel_mul_l_2,
            pixel_mul_l_3,
            pixel_mul_r,
            pixel_mul_r_2,
            pixel_mul_r_3,
        )

        res_latent_hat = self.r_entropy.decompress(
            res_y_h, res_y_w, res_tprior_l, res_tprior_r, f_pred_3, res_stream
        )
        f_res_rec = self.r_decoder(
            res_latent_hat,
            f_pred_2,
            f_pred_3,
            f_ref_rec_l_2,
            f_ref_rec_r_2,
            f_ref_rec_l_3,
            f_ref_rec_r_3,
            r_dec_base * r_dec_scalar,
        )
        x_rec, f_rec = self.feature_rec(torch.cat([f_res_rec, f_pred], dim=1))

        infos[idx].update(
            {
                "mv_tprior": mv_latent_hat,
                "res_tprior": res_latent_hat,
                "f_ref_rec": f_rec,
                "mv_ctx": mv_ctx,
            }
        )
        return x_rec, {}, infos
