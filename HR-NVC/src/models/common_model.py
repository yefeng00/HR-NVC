import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def normalize_img(x):
    return x / 255


def denormalize_img(x):
    return clip_image(x * 255)


def clip_image(x):
    return torch.clamp(x, 0, 255)


def padding_tensor(data, length):
    h, w = data.shape[-2:]
    w_diff = int(math.ceil(w / length) * length) - w
    h_diff = int(math.ceil(h / length) * length) - h
    if data.dim() == 5:
        bs, t, c, h, w = data.shape
        data = data.view(-1, c, h, w)
        data_inflate = F.pad(data, (0, w_diff, 0, h_diff), mode="replicate")
        data_inflate = data_inflate.view(bs, t, c, h + h_diff, w + w_diff)
    else:
        data_inflate = F.pad(data, (0, w_diff, 0, h_diff), mode="replicate")
    return data_inflate


def get_code_seq(gop):
    if gop <= 1:
        print("Wrong Gop")
    if np.log2(gop) % 1 != 0:
        print("Wrong Gop")
    sum_layer = int(np.log2(gop))
    layers = [0]
    refs = [0]
    for i in range(1, gop):
        layer = sum_layer - 1
        j = 2
        while i % j == 0:
            j = j * 2
            layer -= 1
        refs.append(int(j / 2))
        layers.append(layer)
    coded = [1] + [0] * (gop - 1) + [1]
    seq = [gop]
    for i in range(1, gop):
        get_seq(i, coded, seq, refs)
    return seq, refs, layers


def get_seq(idx, coded, seq, refs):
    if coded[idx] == 1:
        return
    get_seq(idx - refs[idx], coded, seq, refs)
    get_seq(idx + refs[idx], coded, seq, refs)
    coded[idx] = 1
    seq.append(idx)


class BaseFrame(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = None

    def resume(self, ckpt):
        for name in self.sub_model_names:
            self.sub_models[name].load_state_dict(ckpt[name], strict=True)
