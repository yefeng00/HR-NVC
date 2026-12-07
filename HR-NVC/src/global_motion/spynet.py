import torch
import torch.nn.functional as F
from torch import nn

backward_grid = [{} for _ in range(9)]


def load_frozen_spynet(ckpt_path=None):
    spynet = ME_Spynet()
    if ckpt_path is not None:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = raw["state_dict"] if "state_dict" in raw else raw
        prefix = "module.optic_flow."
        sub = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
        assert len(sub) == 40, f"expected 40 spynet tensors, got {len(sub)}"
        spynet.load_state_dict(sub)
    spynet.eval()
    for p in spynet.parameters():
        p.requires_grad_(False)
    return spynet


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
    return F.grid_sample(
        input=feature,
        grid=grid.permute(0, 2, 3, 1),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def flow_warp(im, flow):
    return torch_warp(im, flow)


def bilinearupsacling(inputfeature):
    inputheight = inputfeature.size(2)
    inputwidth = inputfeature.size(3)
    outfeature = F.interpolate(
        inputfeature,
        (inputheight * 2, inputwidth * 2),
        mode="bilinear",
        align_corners=False,
    )
    return outfeature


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

    def forward(self, im1, im2):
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
        for level in range(self.L):
            flow_up = bilinearupsacling(flow) * 2.0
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
