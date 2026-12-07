import numpy as np
import torch
from torch import nn

from .entropy_models import EntropyCoder, GaussianEncoder, BitEstimator, EntropyModel
from .layers import (
    conv3x3,
    DepthConvBlock2,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
)
from .video_net import UNet2


class IntraEncoder(nn.Module):
    def __init__(self, N=256, inplace=False):
        super().__init__()

        self.enc_1 = nn.Sequential(
            ResidualBlockWithStride(3, 128, stride=2, inplace=inplace),
            DepthConvBlock2(128, 128, inplace=inplace),
        )
        self.enc_2 = nn.Sequential(
            ResidualBlockWithStride(128, 192, stride=2, inplace=inplace),
            DepthConvBlock2(192, 192, inplace=inplace),
            ResidualBlockWithStride(192, N, stride=2, inplace=inplace),
            DepthConvBlock2(N, N, inplace=inplace),
            nn.Conv2d(N, N, 3, stride=2, padding=1),
        )

    def forward(self, x, quant_step):
        out = self.enc_1(x)
        out = out * quant_step
        return self.enc_2(out)


class IntraDecoder(nn.Module):
    def __init__(self, N=256, inplace=False):
        super().__init__()

        self.dec_1 = nn.Sequential(
            DepthConvBlock2(N, N, inplace=inplace),
            ResidualBlockUpsample(N, N, 2, inplace=inplace),
            DepthConvBlock2(N, N, inplace=inplace),
            ResidualBlockUpsample(N, 192, 2, inplace=inplace),
            DepthConvBlock2(192, 192, inplace=inplace),
            ResidualBlockUpsample(192, 128, 2, inplace=inplace),
        )
        self.dec_2 = nn.Sequential(
            DepthConvBlock2(128, 128, inplace=inplace),
            ResidualBlockUpsample(128, 16, 2, inplace=inplace),
        )

    def forward(self, x, quant_step):
        out = self.dec_1(x)
        out = out * quant_step
        return self.dec_2(out)


class HyperEncoder(nn.Module):
    def __init__(self, N=256, inplace=False):
        super().__init__()
        self.hyper_enc = nn.Sequential(
            DepthConvBlock2(N, N, inplace=inplace),
            nn.Conv2d(N, N, 3, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(N, N, 3, stride=2, padding=1),
        )

    def forward(self, x):
        return self.hyper_enc(x)


class HyperDecoder(nn.Module):
    def __init__(self, N=256, inplace=False):
        super().__init__()
        self.hyper_dec = nn.Sequential(
            ResidualBlockUpsample(N, N, 2, inplace=inplace),
            ResidualBlockUpsample(N, N, 2, inplace=inplace),
            DepthConvBlock2(N, N),
        )

    def forward(self, x):
        return self.hyper_dec(x)


class PriorFusionY(nn.Module):
    def __init__(self, N=256, inplace=False):
        super().__init__()
        self.y_prior_fusion = nn.Sequential(
            DepthConvBlock2(N, N * 2, inplace=inplace),
            DepthConvBlock2(N * 2, N * 3, inplace=inplace),
        )

    def forward(self, x):
        return self.y_prior_fusion(x)


class SpatialPriorAdaptor1(nn.Module):
    def __init__(self, N=256):
        super().__init__()
        self.y_spatial_prior_adaptor_1 = nn.Conv2d(N * 4, N * 3, 1)

    def forward(self, x):
        return self.y_spatial_prior_adaptor_1(x)


class SpatialPriorAdaptor2(nn.Module):
    def __init__(self, N=256):
        super().__init__()
        self.y_spatial_prior_adaptor_2 = nn.Conv2d(N * 4, N * 3, 1)

    def forward(self, x):
        return self.y_spatial_prior_adaptor_2(x)


class SpatialPriorAdaptor3(nn.Module):
    def __init__(self, N=256):
        super().__init__()
        self.y_spatial_prior_adaptor_3 = nn.Conv2d(N * 4, N * 3, 1)

    def forward(self, x):
        return self.y_spatial_prior_adaptor_3(x)


class SpatialPrior(nn.Module):
    def __init__(self, N=256, inplace=False):
        super().__init__()
        self.y_spatial_prior = nn.Sequential(
            DepthConvBlock2(N * 3, N * 3, inplace=inplace),
            DepthConvBlock2(N * 3, N * 2, inplace=inplace),
            DepthConvBlock2(N * 2, N * 2, inplace=inplace),
        )

    def forward(self, x):
        return self.y_spatial_prior(x)


class Refine(nn.Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.refine = nn.Sequential(
            UNet2(16, 16, inplace=inplace),
            conv3x3(16, 3),
        )

    def forward(self, x):
        return self.refine(x)


class ScaleEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_scale_enc = nn.Parameter(torch.ones((4, 1, 1, 1)))


class BasicEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_basic_enc = nn.Parameter(torch.ones((1, 128, 1, 1)))


class ScaleDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_scale_dec = nn.Parameter(torch.ones((4, 1, 1, 1)))


class BasicDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_basic_dec = nn.Parameter(torch.ones((1, 128, 1, 1)))


class IFrame(EntropyModel):
    def __init__(self):
        super().__init__()
        self.enc = IntraEncoder()
        self.hyper_enc = HyperEncoder()
        self.hyper_dec = HyperDecoder()
        self.y_prior_fusion = PriorFusionY()
        self.y_spatial_prior_adaptor_1 = SpatialPriorAdaptor1()
        self.y_spatial_prior_adaptor_2 = SpatialPriorAdaptor2()
        self.y_spatial_prior_adaptor_3 = SpatialPriorAdaptor3()
        self.y_spatial_prior = SpatialPrior()
        self.dec = IntraDecoder()
        self.refine = Refine()
        self.q_scale_enc = ScaleEnc()
        self.q_basic_enc = BasicEnc()
        self.q_scale_dec = ScaleDec()
        self.q_basic_dec = BasicDec()
        self.bit_estimator_z = BitEstimator()

        self.sub_models = {
            "enc": self.enc,
            "hyper_enc": self.hyper_enc,
            "hyper_dec": self.hyper_dec,
            "y_prior_fusion": self.y_prior_fusion,
            "y_spatial_prior_adaptor_1": self.y_spatial_prior_adaptor_1,
            "y_spatial_prior_adaptor_2": self.y_spatial_prior_adaptor_2,
            "y_spatial_prior_adaptor_3": self.y_spatial_prior_adaptor_3,
            "y_spatial_prior": self.y_spatial_prior,
            "dec": self.dec,
            "refine": self.refine,
            "q_scale_enc": self.q_scale_enc,
            "q_basic_enc": self.q_basic_enc,
            "q_scale_dec": self.q_scale_dec,
            "q_basic_dec": self.q_basic_dec,
            "bit_estimator_z": self.bit_estimator_z,
        }
        self.sub_model_names = list(self.sub_models.keys())

        self.entropy_coder = None
        self.gaussian_encoder = None
        self.masks = {}

    def resume(self, ckpt):
        for name in self.sub_model_names:
            self.sub_models[name].load_state_dict(ckpt[name], strict=True)
        self.q_scale_fine()

    def get_q_for_inference(self, q_in_ckpt, q_index):
        q_scale_enc = (
            self.q_scale_enc.q_scale_enc[:, 0, 0, 0]
            if q_in_ckpt
            else self.q_scale_enc_fine
        )
        curr_q_enc = self.get_curr_q(
            q_scale_enc, self.q_basic_enc.q_basic_enc, q_index=q_index
        )
        q_scale_dec = (
            self.q_scale_dec.q_scale_dec[:, 0, 0, 0]
            if q_in_ckpt
            else self.q_scale_dec_fine
        )
        curr_q_dec = self.get_curr_q(
            q_scale_dec, self.q_basic_dec.q_basic_dec, q_index=q_index
        )
        return curr_q_enc, curr_q_dec

    def q_scale_fine(self):
        with torch.no_grad():
            q_scale_enc_fine = np.linspace(
                np.log(self.q_scale_enc.q_scale_enc[0, 0, 0, 0]),
                np.log(self.q_scale_enc.q_scale_enc[3, 0, 0, 0]),
                64,
            )
            self.q_scale_enc_fine = np.exp(q_scale_enc_fine)
            q_scale_dec_fine = np.linspace(
                np.log(self.q_scale_dec.q_scale_dec[0, 0, 0, 0]),
                np.log(self.q_scale_dec.q_scale_dec[3, 0, 0, 0]),
                64,
            )
            self.q_scale_dec_fine = np.exp(q_scale_dec_fine)

    def quant(self, x):
        return torch.round(x)

    def forward(self, x, q_in_ckpt=False, q_index=None):
        curr_q_enc, curr_q_dec = self.get_q_for_inference(q_in_ckpt, q_index)

        y = self.enc(x, curr_q_enc)
        y_pad, slice_shape = self.pad_for_y(y)
        z = self.hyper_enc(y_pad)
        z_hat = self.quant(z)

        params = self.hyper_dec(z_hat)
        params = self.y_prior_fusion(params)
        params = self.slice_to_y(params, slice_shape)
        _, y_q, y_hat, scales_hat = self.forward_four_part_prior(
            y,
            params,
            self.y_spatial_prior_adaptor_1,
            self.y_spatial_prior_adaptor_2,
            self.y_spatial_prior_adaptor_3,
            self.y_spatial_prior,
        )

        x_hat = self.dec(y_hat, curr_q_dec)
        x_hat = self.refine(x_hat)

        y_for_bit = y_q
        z_for_bit = z_hat
        bits_y = self.get_y_gaussian_bits(y_for_bit, scales_hat)
        bits_z = self.get_z_bits(z_for_bit, self.bit_estimator_z)
        _, _, H, W = x.size()
        pixel_num = H * W
        bpp_y = torch.sum(bits_y, dim=(1, 2, 3)) / pixel_num
        bpp_z = torch.sum(bits_z, dim=(1, 2, 3)) / pixel_num
        bits = torch.sum(bpp_y + bpp_z) * pixel_num

        return {
            "x_hat": x_hat,
            "bit": bits,
        }

    def update(self, force=False):
        self.entropy_coder = EntropyCoder()
        self.gaussian_encoder = GaussianEncoder(distribution="gaussian")
        self.gaussian_encoder.update(force=force, entropy_coder=self.entropy_coder)
        self.bit_estimator_z.update(force=force, entropy_coder=self.entropy_coder)

    def compress(self, x, q_in_ckpt=False, q_index=None):
        assert self.entropy_coder is not None, "Please call update() before compress"
        curr_q_enc, curr_q_dec = self.get_q_for_inference(q_in_ckpt, q_index)

        y = self.enc(x, curr_q_enc)
        y_pad, slice_shape = self.pad_for_y(y)
        z = self.hyper_enc(y_pad)
        z_hat = self.quant(z)

        params = self.hyper_dec(z_hat)
        params = self.y_prior_fusion(params)
        params = self.slice_to_y(params, slice_shape)
        (
            y_q_w_0,
            y_q_w_1,
            y_q_w_2,
            y_q_w_3,
            scales_w_0,
            scales_w_1,
            scales_w_2,
            scales_w_3,
            y_hat,
        ) = self.forward_four_part_prior(
            y,
            params,
            self.y_spatial_prior_adaptor_1,
            self.y_spatial_prior_adaptor_2,
            self.y_spatial_prior_adaptor_3,
            self.y_spatial_prior,
            write=True,
        )

        self.entropy_coder.reset()
        self.bit_estimator_z.encode(z_hat)
        self.gaussian_encoder.encode(y_q_w_0, scales_w_0)
        self.gaussian_encoder.encode(y_q_w_1, scales_w_1)
        self.gaussian_encoder.encode(y_q_w_2, scales_w_2)
        self.gaussian_encoder.encode(y_q_w_3, scales_w_3)
        self.entropy_coder.flush()

        x_hat = self.dec(y_hat, curr_q_dec)
        x_hat = self.refine(x_hat)

        result = {
            "x_hat": x_hat,
            "stream": self.entropy_coder.get_encoded_stream(),
            "y_shape": (y.shape[2], y.shape[3]),
        }
        return result

    def decompress(self, stream, y_h, y_w, q_in_ckpt=False, q_index=None):
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        _, curr_q_dec = self.get_q_for_inference(q_in_ckpt, q_index)

        self.entropy_coder.set_stream(stream)
        padding_l, padding_r, padding_t, padding_b = self.get_padding_size(y_h, y_w, 4)
        z_h = (y_h + padding_t + padding_b) // 4
        z_w = (y_w + padding_l + padding_r) // 4
        slice_shape = (-padding_l, -padding_r, -padding_t, -padding_b)
        z_hat = self.bit_estimator_z.decode_stream((z_h, z_w), dtype, device)

        params = self.hyper_dec(z_hat)
        params = self.y_prior_fusion(params)
        params = self.slice_to_y(params, slice_shape)
        y_hat = self.decompress_four_part_prior(
            params,
            self.y_spatial_prior_adaptor_1,
            self.y_spatial_prior_adaptor_2,
            self.y_spatial_prior_adaptor_3,
            self.y_spatial_prior,
        )

        x_hat = self.dec(y_hat, curr_q_dec)
        x_hat = self.refine(x_hat)
        return {"x_hat": x_hat}

    @staticmethod
    def get_curr_q(q_scale, q_basic, q_index=None):
        q_scale = q_scale[q_index]
        return q_basic * q_scale
