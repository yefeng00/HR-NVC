import math

import torch
import torch.nn.functional as F
from torch import nn

from .spynet import flow_warp, load_frozen_spynet


def weighted_lsq_params(flow, weight, motion_model, out_scale):
    if motion_model != "affine":
        raise ValueError(f"unknown motion_model: {motion_model}")
    B, _, h, w = flow.shape
    dtype, device = flow.dtype, flow.device

    def lsolve(M, rhs):
        return torch.linalg.solve(M.cpu(), rhs.cpu()).to(device)

    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=dtype, device=device),
        torch.arange(w, dtype=dtype, device=device),
        indexing="ij",
    )
    cx, cy = (w - 1.0) / 2.0, (h - 1.0) / 2.0
    xc = (xs - cx).reshape(1, 1, -1)
    yc = (ys - cy).reshape(1, 1, -1)
    u = flow[:, 0].reshape(B, 1, -1)
    v = flow[:, 1].reshape(B, 1, -1)
    wt = weight.reshape(B, 1, -1) + 1e-6

    def moment(f, g):
        return (wt * f * g).sum(dim=2)

    one = torch.ones_like(xc)
    M11, M12, M13 = moment(xc, xc), moment(xc, yc), moment(xc, one)
    M22, M23 = moment(yc, yc), moment(yc, one)
    M33 = wt.sum(dim=2)

    def solve3(rhs_f):
        r1 = (wt * xc * rhs_f).sum(dim=2)
        r2 = (wt * yc * rhs_f).sum(dim=2)
        r3 = (wt * rhs_f).sum(dim=2)
        M = torch.stack(
            [
                torch.cat([M11, M12, M13], dim=1),
                torch.cat([M12, M22, M23], dim=1),
                torch.cat([M13, M23, M33], dim=1),
            ],
            dim=1,
        )
        M = M + torch.eye(3, dtype=dtype, device=device) * 1e-3
        rhs = torch.cat([r1, r2, r3], dim=1).unsqueeze(2)
        return lsolve(M, rhs).squeeze(2)

    pu = solve3(u)
    pv = solve3(v)
    return torch.stack(
        [
            pu[:, 0],
            pu[:, 1],
            pv[:, 0],
            pv[:, 1],
            pu[:, 2] * out_scale,
            pv[:, 2] * out_scale,
        ],
        dim=1,
    )


class ConfLSQEstimator(nn.Module):
    def __init__(
        self,
        motion_model="affine",
        downsample=4,
        base_channels=32,
        max_translation=512.0,
        max_scale_dev=0.25,
        max_rotation_deg=15.0,
        spynet_ckpt=None,
        normalize="zero_mean",
    ):
        super().__init__()
        if motion_model != "affine":
            raise ValueError(f"unknown motion_model: {motion_model}")
        if downsample != 4:
            raise ValueError("ConfLSQEstimator requires downsample=4")
        self.motion_model = motion_model
        self.num_params = 6
        self.downsample = downsample
        self.normalize = normalize
        self.spynet = load_frozen_spynet(spynet_ckpt)
        c = base_channels
        self.conf_net = nn.Sequential(
            nn.Conv2d(9, c, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c, c, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.ConvTranspose2d(c, c, 4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c, 1, 3, padding=1),
        )
        nn.init.zeros_(self.conf_net[-1].weight)
        nn.init.zeros_(self.conf_net[-1].bias)
        rot = math.tan(math.radians(max_rotation_deg))
        scale = [
            max_scale_dev,
            rot,
            rot,
            max_scale_dev,
            max_translation,
            max_translation,
        ]
        self.register_buffer("param_scale", torch.tensor(scale, dtype=torch.float32))

    def _coarse_flow(self, x_cur, x_ref, downsample):
        x_cur = F.avg_pool2d(x_cur, downsample)
        x_ref = F.avg_pool2d(x_ref, downsample)
        h, w = x_cur.shape[2], x_cur.shape[3]
        ph = (32 - h % 32) % 32
        pw = (32 - w % 32) % 32
        xc, xr = x_cur, x_ref
        if ph or pw:
            xc = F.pad(xc, (0, pw, 0, ph), mode="replicate")
            xr = F.pad(xr, (0, pw, 0, ph), mode="replicate")
        with torch.no_grad():
            flow = self.spynet(xc, xr)
        if ph or pw:
            flow = flow[:, :, :h, :w]
        return flow, x_cur, x_ref

    def _conf_input(self, flow, xc, xr, downsample):
        with torch.no_grad():
            pred = flow_warp(xr, flow)
            err = (xc - pred).abs().mean(dim=1, keepdim=True)
        flow_scale = self.downsample / downsample
        feat_in = torch.cat([flow * flow_scale / 32.0, xc, pred, err], dim=1)
        if self.normalize == "zero_mean":
            feat_in = feat_in * 2.0 - 1.0
        return feat_in

    def forward(self, x_cur, x_ref):
        downsample = self.downsample
        if x_cur.shape[-2] * x_cur.shape[-1] >= 3840 * 2160:
            downsample = 8
        flow, xc, xr = self._coarse_flow(x_cur, x_ref, downsample)
        w = torch.sigmoid(self.conf_net(self._conf_input(flow, xc, xr, downsample)))
        return weighted_lsq_params(flow, w, self.motion_model, float(downsample))
