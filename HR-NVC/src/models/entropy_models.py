import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .layers import DepthConvBlock, conv3x3, subpel_conv1x1


class EntropyCoder:
    def __init__(self):
        super().__init__()
        from .MLCodec_rans import BufferedRansEncoder, RansDecoder

        self.encoder = BufferedRansEncoder()
        self.decoder = RansDecoder()

    @staticmethod
    def pmf_to_quantized_cdf(pmf, precision=16):
        from .MLCodec_CXX import pmf_to_quantized_cdf as _pmf_to_quantized_cdf

        cdf = _pmf_to_quantized_cdf(pmf.tolist(), precision)
        cdf = torch.IntTensor(cdf)
        return cdf

    @staticmethod
    def pmf_to_cdf(pmf, tail_mass, pmf_length, max_length):
        entropy_coder_precision = 16
        cdf = torch.zeros((len(pmf_length), max_length + 2), dtype=torch.int32)
        for i, p in enumerate(pmf):
            prob = torch.cat((p[: pmf_length[i]], tail_mass[i]), dim=0)
            _cdf = EntropyCoder.pmf_to_quantized_cdf(prob, entropy_coder_precision)
            cdf[i, : _cdf.size(0)] = _cdf
        return cdf

    def reset(self):
        self.encoder.reset()

    def encode_with_indexes(self, symbols, indexes, cdf, cdf_length, offset):
        self.encoder.encode_with_indexes(
            symbols.clamp(-30000, 30000).to(torch.int16).cpu().numpy(),
            indexes.to(torch.int16).cpu().numpy(),
            cdf,
            cdf_length,
            offset,
        )

    def flush(self):
        self._stream = self.encoder.flush()

    def get_encoded_stream(self):
        return self._stream

    def set_stream(self, stream):
        if isinstance(stream, (bytes, bytearray)):
            stream = np.frombuffer(stream, dtype=np.uint8)
        self.decoder.set_stream(stream.tobytes())

    def decode_stream(self, indexes, cdf, cdf_length, offset):
        rv = self.decoder.decode_stream(
            indexes.to(torch.int16).cpu().numpy(), cdf, cdf_length, offset
        )
        rv = torch.Tensor(rv)
        return rv


class Bitparm(nn.Module):
    def __init__(self, channel, final=False):
        super().__init__()
        self.final = final
        self.h = nn.Parameter(
            torch.nn.init.normal_(torch.empty(channel).view(1, -1, 1, 1), 0, 0.01)
        )
        self.b = nn.Parameter(
            torch.nn.init.normal_(torch.empty(channel).view(1, -1, 1, 1), 0, 0.01)
        )
        if not final:
            self.a = nn.Parameter(
                torch.nn.init.normal_(torch.empty(channel).view(1, -1, 1, 1), 0, 0.01)
            )
        else:
            self.a = None

    def forward(self, x):
        x = x * F.softplus(self.h) + self.b
        if self.final:
            return x

        return x + torch.tanh(x) * torch.tanh(self.a)


class AEHelper:
    def __init__(self):
        super().__init__()
        self.entropy_coder = None
        self._offset = None
        self._quantized_cdf = None
        self._cdf_length = None

    def set_cdf_info(self, quantized_cdf, cdf_length, offset):
        self._quantized_cdf = quantized_cdf.cpu().numpy()
        self._cdf_length = cdf_length.reshape(-1).int().cpu().numpy()
        self._offset = offset.reshape(-1).int().cpu().numpy()

    def get_cdf_info(self):
        return self._quantized_cdf, self._cdf_length, self._offset


class BitEstimator(AEHelper, nn.Module):
    def __init__(self, channel=256):
        super().__init__()
        self.f1 = Bitparm(channel)
        self.f2 = Bitparm(channel)
        self.f3 = Bitparm(channel)
        self.f4 = Bitparm(channel, True)
        self.channel = channel

    def forward(self, x):
        return self.get_cdf(x)

    def get_logits_cdf(self, x):
        x = self.f1(x)
        x = self.f2(x)
        x = self.f3(x)
        x = self.f4(x)
        return x

    def get_cdf(self, x):
        return torch.sigmoid(self.get_logits_cdf(x))

    def update(self, force=False, entropy_coder=None):
        if entropy_coder is not None:
            self.entropy_coder = entropy_coder

        if not force and self._offset is not None:
            return

        with torch.no_grad():
            device = next(self.parameters()).device
            medians = torch.zeros((self.channel), device=device)

            minima = medians + 50
            for i in range(50, 1, -1):
                samples = torch.zeros_like(medians) - i
                samples = samples[None, :, None, None]
                probs = self.forward(samples)
                probs = torch.squeeze(probs)
                minima = torch.where(
                    probs < torch.zeros_like(medians) + 0.0001,
                    torch.zeros_like(medians) + i,
                    minima,
                )

            maxima = medians + 50
            for i in range(50, 1, -1):
                samples = torch.zeros_like(medians) + i
                samples = samples[None, :, None, None]
                probs = self.forward(samples)
                probs = torch.squeeze(probs)
                maxima = torch.where(
                    probs > torch.zeros_like(medians) + 0.9999,
                    torch.zeros_like(medians) + i,
                    maxima,
                )

            minima = minima.int()
            maxima = maxima.int()

            offset = -minima

            pmf_start = medians - minima
            pmf_length = maxima + minima + 1

            max_length = pmf_length.max()
            device = pmf_start.device
            samples = torch.arange(max_length, device=device)

            samples = samples[None, :] + pmf_start[:, None, None]

            half = float(0.5)

            lower = self.forward(samples - half).squeeze(0)
            upper = self.forward(samples + half).squeeze(0)
            pmf = upper - lower

            pmf = pmf[:, 0, :]
            tail_mass = lower[:, 0, :1] + (1.0 - upper[:, 0, -1:])

            quantized_cdf = EntropyCoder.pmf_to_cdf(
                pmf, tail_mass, pmf_length, max_length
            )
            cdf_length = pmf_length + 2
            self.set_cdf_info(quantized_cdf, cdf_length, offset)

    @staticmethod
    def build_indexes(size):
        N, C, H, W = size
        indexes = torch.arange(C, dtype=torch.int).view(1, -1, 1, 1)
        return indexes.repeat(N, 1, H, W)

    def encode(self, x):
        indexes = self.build_indexes(x.size())
        return self.entropy_coder.encode_with_indexes(
            x.reshape(-1), indexes.reshape(-1), *self.get_cdf_info()
        )

    def decode_stream(self, size, dtype, device):
        output_size = (1, self.channel, size[0], size[1])
        indexes = self.build_indexes(output_size)
        val = self.entropy_coder.decode_stream(
            indexes.reshape(-1), *self.get_cdf_info()
        )
        val = val.reshape(indexes.shape)
        return val.to(dtype).to(device)


class GaussianEncoder(AEHelper):
    def __init__(self, distribution="laplace"):
        super().__init__()
        assert distribution in ["laplace", "gaussian"]
        self.distribution = distribution
        if distribution == "laplace":
            self.cdf_distribution = torch.distributions.laplace.Laplace
            self.scale_min = 0.01
            self.scale_max = 64.0
            self.scale_level = 256
        elif distribution == "gaussian":
            self.cdf_distribution = torch.distributions.normal.Normal
            self.scale_min = 0.11
            self.scale_max = 64.0
            self.scale_level = 256
        self.scale_table = self.get_scale_table(
            self.scale_min, self.scale_max, self.scale_level
        )

        self.log_scale_min = math.log(self.scale_min)
        self.log_scale_max = math.log(self.scale_max)
        self.log_scale_step = (self.log_scale_max - self.log_scale_min) / (
            self.scale_level - 1
        )

    @staticmethod
    def get_scale_table(min_val, max_val, levels):
        return torch.exp(torch.linspace(math.log(min_val), math.log(max_val), levels))

    def update(self, force=False, entropy_coder=None):
        if entropy_coder is not None:
            self.entropy_coder = entropy_coder

        if not force and self._offset is not None:
            return

        pmf_center = torch.zeros_like(self.scale_table) + 50
        scales = torch.zeros_like(pmf_center) + self.scale_table
        mu = torch.zeros_like(scales)
        cdf_distribution = self.cdf_distribution(mu, scales)
        for i in range(50, 1, -1):
            samples = torch.zeros_like(pmf_center) + i
            probs = cdf_distribution.cdf(samples)
            probs = torch.squeeze(probs)
            pmf_center = torch.where(
                probs > torch.zeros_like(pmf_center) + 0.9999,
                torch.zeros_like(pmf_center) + i,
                pmf_center,
            )

        pmf_center = pmf_center.int()
        pmf_length = 2 * pmf_center + 1
        max_length = torch.max(pmf_length).item()

        device = pmf_center.device
        samples = torch.arange(max_length, device=device) - pmf_center[:, None]
        samples = samples.float()

        scales = torch.zeros_like(samples) + self.scale_table[:, None]
        mu = torch.zeros_like(scales)
        cdf_distribution = self.cdf_distribution(mu, scales)

        upper = cdf_distribution.cdf(samples + 0.5)
        lower = cdf_distribution.cdf(samples - 0.5)
        pmf = upper - lower

        tail_mass = 2 * lower[:, :1]

        quantized_cdf = EntropyCoder.pmf_to_cdf(pmf, tail_mass, pmf_length, max_length)

        self.set_cdf_info(quantized_cdf, pmf_length + 2, -pmf_center)

    def build_indexes(self, scales):
        scales = torch.maximum(scales, torch.zeros_like(scales) + 1e-5)
        indexes = (torch.log(scales) - self.log_scale_min) / self.log_scale_step
        indexes = indexes.clamp_(0, self.scale_level - 1)
        return indexes.int()

    def encode(self, x, scales):
        indexes = self.build_indexes(scales)
        return self.entropy_coder.encode_with_indexes(
            x.reshape(-1), indexes.reshape(-1), *self.get_cdf_info()
        )

    def decode_stream(self, scales, dtype, device):
        indexes = self.build_indexes(scales)
        val = self.entropy_coder.decode_stream(
            indexes.reshape(-1), *self.get_cdf_info()
        )
        val = val.reshape(scales.shape)
        return val.to(device).to(dtype)


class EntropyModel(nn.Module):
    def __init__(self):
        super(EntropyModel, self).__init__()
        self.entropy_coder = None
        self.gaussian_encoder = GaussianEncoder(distribution="gaussian")

    def update(self, force=False):
        self.entropy_coder = EntropyCoder()
        self.gaussian_encoder.update(force=force, entropy_coder=self.entropy_coder)
        for attr in ("bit_estimator_z", "mv_bit_estimator_z"):
            estimator = getattr(self, attr, None)
            if estimator is not None:
                estimator.update(force=force, entropy_coder=self.entropy_coder)

    def get_encoded_stream(self):
        self.entropy_coder.flush()
        return self.entropy_coder.get_encoded_stream()

    def quantize(self, x, mean=None):
        if mean is not None:
            x = x - mean
        x = x.round()
        return x + mean if mean is not None else x

    @staticmethod
    def separate_prior(params):
        return params.chunk(3, 1)

    def process_with_mask(self, y, scales, means, mask):
        scales_hat = scales * mask
        means_hat = means * mask

        y_res = (y - means_hat) * mask
        y_q = self.quantize(y_res)
        y_hat = y_q + means_hat

        return y_res, y_q, y_hat, scales_hat

    def get_mask_four_parts(self, height, width, dtype, device):
        curr_mask_str = f"{width}x{height}"
        if curr_mask_str not in self.masks:
            micro_mask_0 = torch.tensor(((1, 0), (0, 0)), dtype=dtype, device=device)
            mask_0 = micro_mask_0.repeat((height + 1) // 2, (width + 1) // 2)
            mask_0 = mask_0[:height, :width]
            mask_0 = torch.unsqueeze(mask_0, 0)
            mask_0 = torch.unsqueeze(mask_0, 0)

            micro_mask_1 = torch.tensor(((0, 1), (0, 0)), dtype=dtype, device=device)
            mask_1 = micro_mask_1.repeat((height + 1) // 2, (width + 1) // 2)
            mask_1 = mask_1[:height, :width]
            mask_1 = torch.unsqueeze(mask_1, 0)
            mask_1 = torch.unsqueeze(mask_1, 0)

            micro_mask_2 = torch.tensor(((0, 0), (1, 0)), dtype=dtype, device=device)
            mask_2 = micro_mask_2.repeat((height + 1) // 2, (width + 1) // 2)
            mask_2 = mask_2[:height, :width]
            mask_2 = torch.unsqueeze(mask_2, 0)
            mask_2 = torch.unsqueeze(mask_2, 0)

            micro_mask_3 = torch.tensor(((0, 0), (0, 1)), dtype=dtype, device=device)
            mask_3 = micro_mask_3.repeat((height + 1) // 2, (width + 1) // 2)
            mask_3 = mask_3[:height, :width]
            mask_3 = torch.unsqueeze(mask_3, 0)
            mask_3 = torch.unsqueeze(mask_3, 0)
            self.masks[curr_mask_str] = [mask_0, mask_1, mask_2, mask_3]
        return self.masks[curr_mask_str]

    @staticmethod
    def combine_four_parts(
        x_0_0,
        x_0_1,
        x_0_2,
        x_0_3,
        x_1_0,
        x_1_1,
        x_1_2,
        x_1_3,
        x_2_0,
        x_2_1,
        x_2_2,
        x_2_3,
        x_3_0,
        x_3_1,
        x_3_2,
        x_3_3,
    ):
        x_0 = x_0_0 + x_0_1 + x_0_2 + x_0_3
        x_1 = x_1_0 + x_1_1 + x_1_2 + x_1_3
        x_2 = x_2_0 + x_2_1 + x_2_2 + x_2_3
        x_3 = x_3_0 + x_3_1 + x_3_2 + x_3_3
        return torch.cat((x_0, x_1, x_2, x_3), dim=1)

    def get_padding_size(self, height, width, p=64):
        new_h = (height + p - 1) // p * p
        new_w = (width + p - 1) // p * p
        padding_left = 0
        padding_right = new_w - width - padding_left
        padding_top = 0
        padding_bottom = new_h - height - padding_top
        return padding_left, padding_right, padding_top, padding_bottom

    def pad_for_y(self, y):
        _, _, H, W = y.size()
        padding_l, padding_r, padding_t, padding_b = self.get_padding_size(H, W, 4)
        y_pad = torch.nn.functional.pad(
            y,
            (padding_l, padding_r, padding_t, padding_b),
            mode="replicate",
        )
        return y_pad, (-padding_l, -padding_r, -padding_t, -padding_b)

    def slice_to_y(self, param, slice_shape):
        return torch.nn.functional.pad(param, slice_shape)

    def forward_four_part_prior(
        self,
        y,
        common_params,
        y_spatial_prior_adaptor_1,
        y_spatial_prior_adaptor_2,
        y_spatial_prior_adaptor_3,
        y_spatial_prior,
        write=False,
    ):
        quant_step, scales, means = self.separate_prior(common_params)
        dtype = y.dtype
        device = y.device
        _, _, H, W = y.size()
        mask_0, mask_1, mask_2, mask_3 = self.get_mask_four_parts(H, W, dtype, device)

        quant_step = torch.clamp_min(quant_step, 0.5)
        y = y / quant_step
        y_0, y_1, y_2, y_3 = y.chunk(4, 1)

        scales_0, scales_1, scales_2, scales_3 = scales.chunk(4, 1)
        means_0, means_1, means_2, means_3 = means.chunk(4, 1)

        y_res_0_0, y_q_0_0, y_hat_0_0, s_hat_0_0 = self.process_with_mask(
            y_0, scales_0, means_0, mask_0
        )
        y_res_1_1, y_q_1_1, y_hat_1_1, s_hat_1_1 = self.process_with_mask(
            y_1, scales_1, means_1, mask_1
        )
        y_res_2_2, y_q_2_2, y_hat_2_2, s_hat_2_2 = self.process_with_mask(
            y_2, scales_2, means_2, mask_2
        )
        y_res_3_3, y_q_3_3, y_hat_3_3, s_hat_3_3 = self.process_with_mask(
            y_3, scales_3, means_3, mask_3
        )
        y_hat_curr_step = torch.cat((y_hat_0_0, y_hat_1_1, y_hat_2_2, y_hat_3_3), dim=1)

        y_hat_so_far = y_hat_curr_step
        params = torch.cat((y_hat_so_far, common_params), dim=1)
        (
            scales_0,
            scales_1,
            scales_2,
            scales_3,
            means_0,
            means_1,
            means_2,
            means_3,
        ) = y_spatial_prior(y_spatial_prior_adaptor_1(params)).chunk(8, 1)

        y_res_0_3, y_q_0_3, y_hat_0_3, s_hat_0_3 = self.process_with_mask(
            y_0, scales_0, means_0, mask_3
        )
        y_res_1_2, y_q_1_2, y_hat_1_2, s_hat_1_2 = self.process_with_mask(
            y_1, scales_1, means_1, mask_2
        )
        y_res_2_1, y_q_2_1, y_hat_2_1, s_hat_2_1 = self.process_with_mask(
            y_2, scales_2, means_2, mask_1
        )
        y_res_3_0, y_q_3_0, y_hat_3_0, s_hat_3_0 = self.process_with_mask(
            y_3, scales_3, means_3, mask_0
        )
        y_hat_curr_step = torch.cat((y_hat_0_3, y_hat_1_2, y_hat_2_1, y_hat_3_0), dim=1)

        y_hat_so_far = y_hat_so_far + y_hat_curr_step
        params = torch.cat((y_hat_so_far, common_params), dim=1)
        (
            scales_0,
            scales_1,
            scales_2,
            scales_3,
            means_0,
            means_1,
            means_2,
            means_3,
        ) = y_spatial_prior(y_spatial_prior_adaptor_2(params)).chunk(8, 1)

        y_res_0_2, y_q_0_2, y_hat_0_2, s_hat_0_2 = self.process_with_mask(
            y_0, scales_0, means_0, mask_2
        )
        y_res_1_3, y_q_1_3, y_hat_1_3, s_hat_1_3 = self.process_with_mask(
            y_1, scales_1, means_1, mask_3
        )
        y_res_2_0, y_q_2_0, y_hat_2_0, s_hat_2_0 = self.process_with_mask(
            y_2, scales_2, means_2, mask_0
        )
        y_res_3_1, y_q_3_1, y_hat_3_1, s_hat_3_1 = self.process_with_mask(
            y_3, scales_3, means_3, mask_1
        )
        y_hat_curr_step = torch.cat((y_hat_0_2, y_hat_1_3, y_hat_2_0, y_hat_3_1), dim=1)

        y_hat_so_far = y_hat_so_far + y_hat_curr_step
        params = torch.cat((y_hat_so_far, common_params), dim=1)
        (
            scales_0,
            scales_1,
            scales_2,
            scales_3,
            means_0,
            means_1,
            means_2,
            means_3,
        ) = y_spatial_prior(y_spatial_prior_adaptor_3(params)).chunk(8, 1)

        y_res_0_1, y_q_0_1, y_hat_0_1, s_hat_0_1 = self.process_with_mask(
            y_0, scales_0, means_0, mask_1
        )
        y_res_1_0, y_q_1_0, y_hat_1_0, s_hat_1_0 = self.process_with_mask(
            y_1, scales_1, means_1, mask_0
        )
        y_res_2_3, y_q_2_3, y_hat_2_3, s_hat_2_3 = self.process_with_mask(
            y_2, scales_2, means_2, mask_3
        )
        y_res_3_2, y_q_3_2, y_hat_3_2, s_hat_3_2 = self.process_with_mask(
            y_3, scales_3, means_3, mask_2
        )

        y_res = self.combine_four_parts(
            y_res_0_0,
            y_res_0_1,
            y_res_0_2,
            y_res_0_3,
            y_res_1_0,
            y_res_1_1,
            y_res_1_2,
            y_res_1_3,
            y_res_2_0,
            y_res_2_1,
            y_res_2_2,
            y_res_2_3,
            y_res_3_0,
            y_res_3_1,
            y_res_3_2,
            y_res_3_3,
        )
        y_q = self.combine_four_parts(
            y_q_0_0,
            y_q_0_1,
            y_q_0_2,
            y_q_0_3,
            y_q_1_0,
            y_q_1_1,
            y_q_1_2,
            y_q_1_3,
            y_q_2_0,
            y_q_2_1,
            y_q_2_2,
            y_q_2_3,
            y_q_3_0,
            y_q_3_1,
            y_q_3_2,
            y_q_3_3,
        )
        y_hat = self.combine_four_parts(
            y_hat_0_0,
            y_hat_0_1,
            y_hat_0_2,
            y_hat_0_3,
            y_hat_1_0,
            y_hat_1_1,
            y_hat_1_2,
            y_hat_1_3,
            y_hat_2_0,
            y_hat_2_1,
            y_hat_2_2,
            y_hat_2_3,
            y_hat_3_0,
            y_hat_3_1,
            y_hat_3_2,
            y_hat_3_3,
        )
        scales_hat = self.combine_four_parts(
            s_hat_0_0,
            s_hat_0_1,
            s_hat_0_2,
            s_hat_0_3,
            s_hat_1_0,
            s_hat_1_1,
            s_hat_1_2,
            s_hat_1_3,
            s_hat_2_0,
            s_hat_2_1,
            s_hat_2_2,
            s_hat_2_3,
            s_hat_3_0,
            s_hat_3_1,
            s_hat_3_2,
            s_hat_3_3,
        )

        y_hat = y_hat * quant_step

        if write:
            y_q_w_0 = y_q_0_0 + y_q_1_1 + y_q_2_2 + y_q_3_3
            y_q_w_1 = y_q_0_3 + y_q_1_2 + y_q_2_1 + y_q_3_0
            y_q_w_2 = y_q_0_2 + y_q_1_3 + y_q_2_0 + y_q_3_1
            y_q_w_3 = y_q_0_1 + y_q_1_0 + y_q_2_3 + y_q_3_2
            scales_w_0 = s_hat_0_0 + s_hat_1_1 + s_hat_2_2 + s_hat_3_3
            scales_w_1 = s_hat_0_3 + s_hat_1_2 + s_hat_2_1 + s_hat_3_0
            scales_w_2 = s_hat_0_2 + s_hat_1_3 + s_hat_2_0 + s_hat_3_1
            scales_w_3 = s_hat_0_1 + s_hat_1_0 + s_hat_2_3 + s_hat_3_2
            return (
                y_q_w_0,
                y_q_w_1,
                y_q_w_2,
                y_q_w_3,
                scales_w_0,
                scales_w_1,
                scales_w_2,
                scales_w_3,
                y_hat,
            )
        return y_res, y_q, y_hat, scales_hat

    def decompress_four_part_prior(
        self,
        common_params,
        y_spatial_prior_adaptor_1,
        y_spatial_prior_adaptor_2,
        y_spatial_prior_adaptor_3,
        y_spatial_prior,
    ):
        quant_step, scales, means = self.separate_prior(common_params)
        dtype = means.dtype
        device = means.device
        _, _, H, W = means.size()
        mask_0, mask_1, mask_2, mask_3 = self.get_mask_four_parts(H, W, dtype, device)
        quant_step = torch.clamp_min(quant_step, 0.5)

        scales_0, scales_1, scales_2, scales_3 = scales.chunk(4, 1)
        means_0, means_1, means_2, means_3 = means.chunk(4, 1)

        scales_r = (
            scales_0 * mask_0
            + scales_1 * mask_1
            + scales_2 * mask_2
            + scales_3 * mask_3
        )
        y_q_r = self.gaussian_encoder.decode_stream(scales_r, dtype, device)
        y_hat_0_0 = (y_q_r + means_0) * mask_0
        y_hat_1_1 = (y_q_r + means_1) * mask_1
        y_hat_2_2 = (y_q_r + means_2) * mask_2
        y_hat_3_3 = (y_q_r + means_3) * mask_3
        y_hat_curr_step = torch.cat((y_hat_0_0, y_hat_1_1, y_hat_2_2, y_hat_3_3), dim=1)
        y_hat_so_far = y_hat_curr_step

        params = torch.cat((y_hat_so_far, common_params), dim=1)
        (
            scales_0,
            scales_1,
            scales_2,
            scales_3,
            means_0,
            means_1,
            means_2,
            means_3,
        ) = y_spatial_prior(y_spatial_prior_adaptor_1(params)).chunk(8, 1)
        scales_r = (
            scales_0 * mask_3
            + scales_1 * mask_2
            + scales_2 * mask_1
            + scales_3 * mask_0
        )
        y_q_r = self.gaussian_encoder.decode_stream(scales_r, dtype, device)
        y_hat_0_3 = (y_q_r + means_0) * mask_3
        y_hat_1_2 = (y_q_r + means_1) * mask_2
        y_hat_2_1 = (y_q_r + means_2) * mask_1
        y_hat_3_0 = (y_q_r + means_3) * mask_0
        y_hat_curr_step = torch.cat((y_hat_0_3, y_hat_1_2, y_hat_2_1, y_hat_3_0), dim=1)
        y_hat_so_far = y_hat_so_far + y_hat_curr_step

        params = torch.cat((y_hat_so_far, common_params), dim=1)
        (
            scales_0,
            scales_1,
            scales_2,
            scales_3,
            means_0,
            means_1,
            means_2,
            means_3,
        ) = y_spatial_prior(y_spatial_prior_adaptor_2(params)).chunk(8, 1)
        scales_r = (
            scales_0 * mask_2
            + scales_1 * mask_3
            + scales_2 * mask_0
            + scales_3 * mask_1
        )
        y_q_r = self.gaussian_encoder.decode_stream(scales_r, dtype, device)
        y_hat_0_2 = (y_q_r + means_0) * mask_2
        y_hat_1_3 = (y_q_r + means_1) * mask_3
        y_hat_2_0 = (y_q_r + means_2) * mask_0
        y_hat_3_1 = (y_q_r + means_3) * mask_1
        y_hat_curr_step = torch.cat((y_hat_0_2, y_hat_1_3, y_hat_2_0, y_hat_3_1), dim=1)
        y_hat_so_far = y_hat_so_far + y_hat_curr_step

        params = torch.cat((y_hat_so_far, common_params), dim=1)
        (
            scales_0,
            scales_1,
            scales_2,
            scales_3,
            means_0,
            means_1,
            means_2,
            means_3,
        ) = y_spatial_prior(y_spatial_prior_adaptor_3(params)).chunk(8, 1)
        scales_r = (
            scales_0 * mask_1
            + scales_1 * mask_0
            + scales_2 * mask_3
            + scales_3 * mask_2
        )
        y_q_r = self.gaussian_encoder.decode_stream(scales_r, dtype, device)
        y_hat_0_1 = (y_q_r + means_0) * mask_1
        y_hat_1_0 = (y_q_r + means_1) * mask_0
        y_hat_2_3 = (y_q_r + means_2) * mask_3
        y_hat_3_2 = (y_q_r + means_3) * mask_2
        y_hat_curr_step = torch.cat((y_hat_0_1, y_hat_1_0, y_hat_2_3, y_hat_3_2), dim=1)
        y_hat_so_far = y_hat_so_far + y_hat_curr_step

        y_hat = y_hat_so_far * quant_step

        return y_hat

    def probs_to_bits(self, probs):
        bits = -1.0 * torch.log(probs + 1e-5) / math.log(2.0)
        bits = torch.clamp_min(bits, 0)
        return bits

    def get_y_gaussian_bits(self, y, sigma):
        mu = torch.zeros_like(sigma)
        sigma = sigma.clamp(1e-5, 1e10)
        gaussian = torch.distributions.normal.Normal(mu, sigma)
        probs = gaussian.cdf(y + 0.5) - gaussian.cdf(y - 0.5)
        return self.probs_to_bits(probs)

    def get_z_bits(self, z, bit_estimator):
        probs = bit_estimator.get_cdf(z + 0.5) - bit_estimator.get_cdf(z - 0.5)
        return self.probs_to_bits(probs)


class MvConditionHyperPriorEntropy(EntropyModel):
    def __init__(self, c_in=128, c_prior=128):
        super(MvConditionHyperPriorEntropy, self).__init__()
        self.mv_hyper_prior_encoder = nn.Sequential(
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in, stride=2),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in, stride=2),
        )

        self.mv_hyper_prior_decoder = nn.Sequential(
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            subpel_conv1x1(c_in, c_in, 2),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            subpel_conv1x1(c_in, c_in, 2),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in),
        )
        self.mv_y_prior_fusion_adaptor_0 = DepthConvBlock(c_in * 1, c_in * 2)
        self.mv_y_prior_fusion_adaptor_1 = DepthConvBlock(c_in * 2, c_in * 2)
        self.mv_y_prior_fusion_adaptor_2 = DepthConvBlock(c_in * 2, c_in * 2)
        self.mv_y_prior_fusion_adaptor_3 = DepthConvBlock(c_in * 3, c_in * 2)

        self.mv_y_prior_fusion = nn.Sequential(
            DepthConvBlock(c_in * 2, c_in * 3), DepthConvBlock(c_in * 3, c_in * 3)
        )
        self.mv_y_spatial_prior_adaptor_1 = nn.Conv2d(c_in * 4, c_in * 3, 1)
        self.mv_y_spatial_prior_adaptor_2 = nn.Conv2d(c_in * 4, c_in * 3, 1)
        self.mv_y_spatial_prior_adaptor_3 = nn.Conv2d(c_in * 4, c_in * 3, 1)
        self.mv_y_spatial_prior = nn.Sequential(
            DepthConvBlock(c_in * 3, c_in * 3),
            DepthConvBlock(c_in * 3, c_in * 3),
            DepthConvBlock(c_in * 3, c_in * 2),
        )
        self.mv_bit_estimator_z = BitEstimator(c_in)
        self.masks = {}

    def _fusion_prior(self, mv_params, prior_l, prior_r):
        if prior_l is None and prior_r is None:
            mv_params = self.mv_y_prior_fusion_adaptor_0(mv_params)
        elif prior_l is not None and prior_r is None:
            mv_params = torch.cat((mv_params, prior_l), dim=1)
            mv_params = self.mv_y_prior_fusion_adaptor_1(mv_params)
        elif prior_l is None and prior_r is not None:
            mv_params = torch.cat((mv_params, prior_r), dim=1)
            mv_params = self.mv_y_prior_fusion_adaptor_2(mv_params)
        else:
            mv_params = torch.cat((mv_params, prior_l, prior_r), dim=1)
            mv_params = self.mv_y_prior_fusion_adaptor_3(mv_params)

        mv_params = self.mv_y_prior_fusion(mv_params)
        return mv_params

    def forward(self, y, prior_l, prior_r):
        y_pad, slice_shape = self.pad_for_y(y)
        mv_z = self.mv_hyper_prior_encoder(y_pad)
        mv_z_hat = self.quantize(mv_z)
        mv_params = self.mv_hyper_prior_decoder(mv_z_hat)
        mv_params = self.slice_to_y(mv_params, slice_shape)

        mv_params = self._fusion_prior(mv_params, prior_l, prior_r)
        mv_y_res, _, mv_y_hat, mv_scales_hat = self.forward_four_part_prior(
            y,
            mv_params,
            self.mv_y_spatial_prior_adaptor_1,
            self.mv_y_spatial_prior_adaptor_2,
            self.mv_y_spatial_prior_adaptor_3,
            self.mv_y_spatial_prior,
        )

        mv_y_for_bit = self.quantize(mv_y_res)
        mv_z_for_bit = self.quantize(mv_z)
        mv_bits_y = self.get_y_gaussian_bits(mv_y_for_bit, mv_scales_hat)
        mv_bits_z = self.get_z_bits(mv_z_for_bit, self.mv_bit_estimator_z)

        mv_bits_y = torch.sum(mv_bits_y, dim=(1, 2, 3))
        mv_bits_z = torch.sum(mv_bits_z, dim=(1, 2, 3))
        mv_bits_res = torch.sum(mv_bits_y + mv_bits_z)

        return mv_bits_res, mv_y_hat

    def compress(self, y, prior_l, prior_r):
        y_pad, slice_shape = self.pad_for_y(y)
        mv_z = self.mv_hyper_prior_encoder(y_pad)
        mv_z_hat = self.quantize(mv_z)
        mv_params = self.mv_hyper_prior_decoder(mv_z_hat)
        mv_params = self.slice_to_y(mv_params, slice_shape)

        mv_params = self._fusion_prior(mv_params, prior_l, prior_r)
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
            mv_params,
            self.mv_y_spatial_prior_adaptor_1,
            self.mv_y_spatial_prior_adaptor_2,
            self.mv_y_spatial_prior_adaptor_3,
            self.mv_y_spatial_prior,
            write=True,
        )

        self.entropy_coder.reset()
        self.mv_bit_estimator_z.encode(mv_z_hat)
        self.gaussian_encoder.encode(y_q_w_0, scales_w_0)
        self.gaussian_encoder.encode(y_q_w_1, scales_w_1)
        self.gaussian_encoder.encode(y_q_w_2, scales_w_2)
        self.gaussian_encoder.encode(y_q_w_3, scales_w_3)
        stream = self.get_encoded_stream()
        return stream, y_hat

    def decompress(self, y_h, y_w, prior_l, prior_r, stream):
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        self.entropy_coder.set_stream(stream)
        padding_l, padding_r, padding_t, padding_b = self.get_padding_size(y_h, y_w, 4)
        z_h = (y_h + padding_t + padding_b) // 4
        z_w = (y_w + padding_l + padding_r) // 4
        slice_shape = (-padding_l, -padding_r, -padding_t, -padding_b)

        mv_z_hat = self.mv_bit_estimator_z.decode_stream((z_h, z_w), dtype, device)
        mv_params = self.mv_hyper_prior_decoder(mv_z_hat)
        mv_params = self.slice_to_y(mv_params, slice_shape)
        mv_params = self._fusion_prior(mv_params, prior_l, prior_r)
        y_hat = self.decompress_four_part_prior(
            mv_params,
            self.mv_y_spatial_prior_adaptor_1,
            self.mv_y_spatial_prior_adaptor_2,
            self.mv_y_spatial_prior_adaptor_3,
            self.mv_y_spatial_prior,
        )
        return y_hat


class ResConditionHyperPriorEntropy(EntropyModel):
    def __init__(self, c_in=128, c_prior=128):
        super(ResConditionHyperPriorEntropy, self).__init__()
        channel_3 = 96
        self.contextual_hyper_prior_encoder = nn.Sequential(
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in, stride=2),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in, stride=2),
        )
        self.contextual_hyper_prior_decoder = nn.Sequential(
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            subpel_conv1x1(c_in, c_in, 2),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in),
            nn.LeakyReLU(),
            subpel_conv1x1(c_in, c_in, 2),
            nn.LeakyReLU(),
            conv3x3(c_in, c_in),
        )
        self.temporal_prior_encoder = nn.Sequential(
            nn.Conv2d(channel_3, channel_3, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(channel_3, c_in, 3, stride=2, padding=1),
        )
        self.y_prior_fusion_adaptor_0 = DepthConvBlock(c_in * 2, c_in * 3)
        self.y_prior_fusion_adaptor_1 = DepthConvBlock(c_in * 3, c_in * 3)
        self.y_prior_fusion_adaptor_2 = DepthConvBlock(c_in * 3, c_in * 3)
        self.y_prior_fusion_adaptor_3 = DepthConvBlock(c_in * 4, c_in * 3)
        self.y_prior_fusion = nn.Sequential(
            DepthConvBlock(c_in * 3, c_in * 3),
            DepthConvBlock(c_in * 3, c_in * 3),
        )
        self.y_spatial_prior_adaptor_1 = nn.Conv2d(c_in * 4, c_in * 3, 1)
        self.y_spatial_prior_adaptor_2 = nn.Conv2d(c_in * 4, c_in * 3, 1)
        self.y_spatial_prior_adaptor_3 = nn.Conv2d(c_in * 4, c_in * 3, 1)
        self.y_spatial_prior = nn.Sequential(
            DepthConvBlock(c_in * 3, c_in * 3),
            DepthConvBlock(c_in * 3, c_in * 3),
            DepthConvBlock(c_in * 3, c_in * 2),
        )
        self.bit_estimator_z = BitEstimator(c_in)
        self.masks = {}

    def _fusion_prior(
        self, hierarchical_params, temporal_params, res_tprior_l, res_tprior_r
    ):
        if res_tprior_l is None and res_tprior_r is None:
            params = torch.cat((temporal_params, hierarchical_params), dim=1)
            params = self.y_prior_fusion_adaptor_0(params)
        elif res_tprior_l is not None and res_tprior_r is None:
            params = torch.cat(
                (temporal_params, hierarchical_params, res_tprior_l), dim=1
            )
            params = self.y_prior_fusion_adaptor_1(params)
        elif res_tprior_l is None and res_tprior_r is not None:
            params = torch.cat(
                (temporal_params, hierarchical_params, res_tprior_r), dim=1
            )
            params = self.y_prior_fusion_adaptor_2(params)
        else:
            params = torch.cat(
                (temporal_params, hierarchical_params, res_tprior_l, res_tprior_r),
                dim=1,
            )
            params = self.y_prior_fusion_adaptor_3(params)
        params = self.y_prior_fusion(params)
        return params

    def forward(self, y, res_tprior_l, res_tprior_r, context3):
        y_pad, slice_shape = self.pad_for_y(y)
        z = self.contextual_hyper_prior_encoder(y_pad)
        z_hat = self.quantize(z)
        hierarchical_params = self.contextual_hyper_prior_decoder(z_hat)
        hierarchical_params = self.slice_to_y(hierarchical_params, slice_shape)
        temporal_params = self.temporal_prior_encoder(context3)

        params = self._fusion_prior(
            hierarchical_params, temporal_params, res_tprior_l, res_tprior_r
        )

        y_res, _, y_hat, scales_hat = self.forward_four_part_prior(
            y,
            params,
            self.y_spatial_prior_adaptor_1,
            self.y_spatial_prior_adaptor_2,
            self.y_spatial_prior_adaptor_3,
            self.y_spatial_prior,
        )

        y_for_bit = self.quantize(y_res)
        z_for_bit = self.quantize(z)
        bits_y = self.get_y_gaussian_bits(y_for_bit, scales_hat)
        bits_z = self.get_z_bits(z_for_bit, self.bit_estimator_z)

        bits_y = torch.sum(bits_y, dim=(1, 2, 3))
        bits_z = torch.sum(bits_z, dim=(1, 2, 3))
        bits_res = torch.sum(bits_y + bits_z)
        return bits_res, y_hat

    def compress(self, y, res_tprior_l, res_tprior_r, context3):
        y_pad, slice_shape = self.pad_for_y(y)
        z = self.contextual_hyper_prior_encoder(y_pad)
        z_hat = self.quantize(z)
        hierarchical_params = self.contextual_hyper_prior_decoder(z_hat)
        hierarchical_params = self.slice_to_y(hierarchical_params, slice_shape)
        temporal_params = self.temporal_prior_encoder(context3)

        params = self._fusion_prior(
            hierarchical_params, temporal_params, res_tprior_l, res_tprior_r
        )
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
        stream = self.get_encoded_stream()
        return stream, y_hat

    def decompress(self, y_h, y_w, res_tprior_l, res_tprior_r, context3, stream):
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        self.entropy_coder.set_stream(stream)
        padding_l, padding_r, padding_t, padding_b = self.get_padding_size(y_h, y_w, 4)
        z_h = (y_h + padding_t + padding_b) // 4
        z_w = (y_w + padding_l + padding_r) // 4
        slice_shape = (-padding_l, -padding_r, -padding_t, -padding_b)

        z_hat = self.bit_estimator_z.decode_stream((z_h, z_w), dtype, device)
        hierarchical_params = self.contextual_hyper_prior_decoder(z_hat)
        hierarchical_params = self.slice_to_y(hierarchical_params, slice_shape)
        temporal_params = self.temporal_prior_encoder(context3)

        params = self._fusion_prior(
            hierarchical_params, temporal_params, res_tprior_l, res_tprior_r
        )
        y_hat = self.decompress_four_part_prior(
            params,
            self.y_spatial_prior_adaptor_1,
            self.y_spatial_prior_adaptor_2,
            self.y_spatial_prior_adaptor_3,
            self.y_spatial_prior,
        )
        return y_hat
