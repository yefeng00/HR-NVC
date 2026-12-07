import os

import torch

from .common_model import normalize_img, denormalize_img, padding_tensor, get_code_seq
from .image_model import IFrame
from .video_net import PVrFrame
from ..utils.stream_helper import write_uints, write_bytes, read_uints, read_bytes


def load_intra_ckpt(ckpt, i_frame):
    if "i" in ckpt:
        return ckpt["i"]
    if (
        torch.is_tensor(next(iter(ckpt.values())))
        and next(iter(ckpt)).split(".")[0] in i_frame.sub_models
    ):
        converted = {}
        for name, module in i_frame.sub_models.items():
            expected = set(module.state_dict().keys())
            sd = {}
            for k, v in ckpt.items():
                if k == name and k in expected:
                    sd[k] = v
                elif k.startswith(name + "."):
                    if k in expected:
                        sd[k] = v
                    elif k[len(name) + 1 :] in expected:
                        sd[k[len(name) + 1 :]] = v
            assert set(sd) == expected, (
                f"intra checkpoint does not match submodule {name}: "
                f"{len(sd)}/{len(expected)} tensors found"
            )
            converted[name] = sd
        return converted
    return ckpt


class IPPHierarchicalVideoCodec:
    I_QUALITY = (3, 2, 1, 0)
    FEATURE_LAYERS = (0, 0, 1, 2, 2)

    def __init__(self, device=None, intra_period=32):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.intra_period = intra_period
        self.seq_idx, self.ref_idx, self.layers_idx = get_code_seq(intra_period)
        self.ref_idx[0] = 0
        self.ref_idx.append(0)
        self.frames = {"i": IFrame(), "p": PVrFrame()}
        self.frames_name = list(self.frames)
        self.val_iter = 0
        self.infos = {}
        self.infos_idx = []
        self.x_rec = None
        self.mv_rate = 0
        self.img_rate = 0
        self.res_rate = 0
        self.gm_rate = 0
        self.rate = 0
        self.bit_stream_path = None

    def resume(self, ckpt_i, ckpt_p=None):
        if ckpt_p is None:
            if isinstance(ckpt_i, str):
                ckpt_i = torch.load(ckpt_i, map_location="cpu", weights_only=True)
            ckpt_i, ckpt_p = ckpt_i["i"], ckpt_i["p"]
        if isinstance(ckpt_i, str):
            ckpt_i = torch.load(ckpt_i, map_location="cpu", weights_only=True)
        ckpt_i = load_intra_ckpt(ckpt_i, self.frames["i"])
        if isinstance(ckpt_p, str):
            ckpt_p = torch.load(ckpt_p, map_location="cpu", weights_only=True)["p"]
        self.frames["i"].resume(ckpt_i)
        self.frames["p"].resume(ckpt_p)

    def move_to_device(self):
        for name in self.frames_name:
            self.frames[name].to(self.device)
            self.frames[name].device = self.device

    def set_eval(self, bit_stream_path=None):
        self.bit_stream_path = bit_stream_path
        self.val_iter = 0
        for frame in self.frames.values():
            frame.eval()

    def reset_for_decode(self):
        self.val_iter = 0

    def update(self):
        for frame in self.frames.values():
            frame.update(force=True)

    def feed_validate_data(self, data):
        self.data = data.to(self.device)
        self.h, self.w = self.data.shape[-2:]
        self.data_inflate = padding_tensor(self.data, 16)

    def validate_init(self):
        self.x = normalize_img(self.data_inflate)
        self.numel = self.w * self.h
        self.mv_rate = 0
        self.img_rate = 0
        self.res_rate = 0
        self.gm_rate = 0

    def _frame_rule(self):
        test_iter = (self.val_iter - 1) % self.intra_period
        if self.val_iter == 0:
            return {"frame_type": "i", "info_idx": 0, "first_gop": True}
        if test_iter == 0:
            return {
                "frame_type": "i",
                "info_idx": self.intra_period,
                "first_gop": False,
            }
        info_idx = self.seq_idx[test_iter]
        if info_idx in (8, 16, 24):
            lambda_val = 1.3
        elif info_idx % 4 == 0:
            lambda_val = 0.6
        else:
            lambda_val = 0.2
        return {
            "frame_type": "p",
            "info_idx": info_idx,
            "ref_l": info_idx - self.ref_idx[info_idx],
            "ref_r": info_idx + self.ref_idx[info_idx],
            "layer": self.FEATURE_LAYERS[self.layers_idx[info_idx]],
            "lambda": lambda_val,
            "max_layers": self.layers_idx[info_idx],
        }

    def _reset_infos(self, first_gop, release_memory=False):
        if first_gop:
            self.infos = {self.intra_period: {}}
        else:
            previous_i = self.infos[self.intra_period]
            self.infos = {0: previous_i, self.intra_period: {}}
        self.infos_idx = []
        if release_memory and self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _prepare_p_infos(self, rule):
        info_idx = rule["info_idx"]
        self.infos[info_idx] = {"lambda": rule["lambda"]}
        while len(self.infos_idx) > rule["max_layers"]:
            self.infos.pop(self.infos_idx[-1])
            self.infos_idx.pop()
        return info_idx

    def _store_i_info(self):
        self.infos[self.intra_period].update(
            {"x_ref_rec": self.x_rec, "x_ref_ori": self.x}
        )

    def _store_p_info(self, info_idx):
        self.infos[info_idx].update(
            {"idx": info_idx, "x_ref_rec": self.x_rec, "x_ref_ori": self.x}
        )
        self.infos_idx.append(info_idx)

    @staticmethod
    def _rate_component(value, numel):
        if torch.is_tensor(value):
            return (value / numel).item()
        return value / numel

    def _update_rates(self, bit, gm_stream=None):
        self.mv_rate = self._rate_component(bit.get("mv", 0), self.numel)
        self.res_rate = self._rate_component(bit.get("res", 0), self.numel)
        self.img_rate = self._rate_component(bit.get("img", 0), self.numel)
        if gm_stream is None:
            self.gm_rate = self._rate_component(bit.get("gm", 0), self.numel)
        else:
            self.gm_rate = (1 + len(gm_stream)) * 8.0 / self.numel
        self.rate = self.mv_rate + self.res_rate + self.img_rate + self.gm_rate

    def _finish_frame(self):
        self.x_rec = denormalize_img(self.x_rec)
        self.x_rec = self.x_rec[:, :, : self.h, : self.w]
        self.val_iter += 1

    def validate_forward(self, q_index):
        with torch.no_grad():
            self.validate_init()
            qp = self.I_QUALITY[q_index]
            rule = self._frame_rule()
            self.frame_type = rule["frame_type"]
            if self.frame_type == "i":
                self._reset_infos(rule["first_gop"])
                result = self.frames["i"](self.x, True, qp)
                self.x_rec = result["x_hat"]
                self._store_i_info()
                self._update_rates({"img": result["bit"]})
            else:
                info_idx = self._prepare_p_infos(rule)
                self.x_rec, bit, self.infos = self.frames["p"](
                    self.x,
                    self.infos,
                    idx=info_idx,
                    ref_l=rule["ref_l"],
                    ref_r=rule["ref_r"],
                    layer=rule["layer"],
                    qp=qp,
                )
                self._store_p_info(info_idx)
                self._update_rates(bit)
            self._finish_frame()

    def validate_main_process(self, q_index):
        self.validate_forward(q_index)

    def encode_init(self):
        self.validate_init()
        if self.val_iter == 0:
            self.frame_records = []

    def encode(self, q_index):
        with torch.no_grad():
            self.encode_init()
            qp = self.I_QUALITY[q_index]
            rule = self._frame_rule()
            self.frame_type = rule["frame_type"]
            if self.frame_type == "i":
                self._reset_infos(rule["first_gop"], release_memory=True)
                result = self.frames["i"].compress(self.x, True, qp)
                self.x_rec = result["x_hat"].detach()
                stream = result["stream"]
                y_h, y_w = result["y_shape"]
                self._store_i_info()
                self._update_rates({"img": len(stream) * 8.0})
                self.frame_records.append(
                    {
                        "frame_type": 0,
                        "q_index": qp,
                        "y_h": y_h,
                        "y_w": y_w,
                        "stream": stream,
                    }
                )
            else:
                info_idx = self._prepare_p_infos(rule)
                self.x_rec, bit, self.infos = self.frames["p"].compress(
                    self.x,
                    self.infos,
                    idx=info_idx,
                    ref_l=rule["ref_l"],
                    ref_r=rule["ref_r"],
                    layer=rule["layer"],
                    qp=qp,
                    ec_mode="encode",
                )
                cur_info = self.infos[info_idx]
                gm_stream = cur_info.get("gm_stream", b"")
                self._store_p_info(info_idx)
                self._update_rates(bit, gm_stream)
                self.frame_records.append(
                    {
                        "frame_type": 1,
                        "q_index": qp,
                        "y_h": cur_info["mv_y_shape"][0],
                        "y_w": cur_info["mv_y_shape"][1],
                        "res_h": cur_info["res_y_shape"][0],
                        "res_w": cur_info["res_y_shape"][1],
                        "gm_stream": gm_stream,
                        "mv_stream": cur_info["stream"],
                        "res_stream": cur_info["res_stream"],
                    }
                )
            self._finish_frame()

    def _write_stream(self, fd, stream):
        write_uints(fd, (len(stream),))
        write_bytes(fd, stream)

    def encode_end(self):
        os.makedirs(os.path.dirname(self.bit_stream_path), exist_ok=True)
        with open(self.bit_stream_path, "wb") as f:
            header = [self.h, self.w, self.intra_period]
            write_uints(f, (len(header),))
            write_uints(f, header)
            for rec in self.frame_records:
                write_uints(
                    f, (rec["frame_type"], rec["q_index"], rec["y_h"], rec["y_w"])
                )
                if rec["frame_type"] == 1:
                    write_uints(f, (rec["res_h"], rec["res_w"]))
                    assert len(rec["gm_stream"]) <= 255
                    f.write(bytes([len(rec["gm_stream"])]))
                    f.write(rec["gm_stream"])
                    self._write_stream(f, rec["mv_stream"])
                    self._write_stream(f, rec["res_stream"])
                else:
                    self._write_stream(f, rec["stream"])

    def decode_init(self):
        if self.val_iter == 0:
            self.bit_stream_file = open(self.bit_stream_path, "rb")
            header_size = read_uints(self.bit_stream_file, 1)[0]
            headers = list(read_uints(self.bit_stream_file, header_size))
            self.h, self.w, self.intra_period = headers[:3]
        if not hasattr(self, "numel") or self.numel is None:
            self.numel = self.w * self.h
        self.mv_rate = 0
        self.img_rate = 0
        self.res_rate = 0
        self.gm_rate = 0
        torch.set_grad_enabled(False)

    def _read_stream(self):
        stream_length = read_uints(self.bit_stream_file, 1)[0]
        return read_bytes(self.bit_stream_file, stream_length)

    def decode(self):
        with torch.no_grad():
            self.decode_init()
            frame_type_u, qp, y_h, y_w = read_uints(self.bit_stream_file, 4)
            rule = self._frame_rule()
            self.frame_type = "i" if frame_type_u == 0 else "p"
            assert (
                self.frame_type == rule["frame_type"]
            ), f'frame type mismatch: stream {self.frame_type} vs rule {rule["frame_type"]}'
            if self.frame_type == "i":
                stream = self._read_stream()
                self._reset_infos(rule["first_gop"], release_memory=True)
                result = self.frames["i"].decompress(stream, y_h, y_w, True, qp)
                self.x_rec = result["x_hat"].detach()
                self._store_i_info()
                self._update_rates({"img": len(stream) * 8.0})
            else:
                res_h, res_w = read_uints(self.bit_stream_file, 2)
                gm_length = self.bit_stream_file.read(1)[0]
                gm_stream = (
                    read_bytes(self.bit_stream_file, gm_length) if gm_length else b""
                )
                mv_stream = self._read_stream()
                res_stream = self._read_stream()
                info_idx = self._prepare_p_infos(rule)
                self.infos[info_idx].update(
                    {
                        "stream": mv_stream,
                        "res_stream": res_stream,
                        "gm_stream": gm_stream,
                        "mv_y_shape": (y_h, y_w),
                        "res_y_shape": (res_h, res_w),
                    }
                )
                self.x_rec, _, self.infos = self.frames["p"].decompress(
                    self.infos,
                    idx=info_idx,
                    ref_l=rule["ref_l"],
                    ref_r=rule["ref_r"],
                    layer=rule["layer"],
                    qp=qp,
                )
                self._store_p_info(info_idx)
                self._update_rates(
                    {
                        "mv": len(mv_stream) * 8.0,
                        "res": len(res_stream) * 8.0,
                    },
                    gm_stream,
                )
            self._finish_frame()

    def decode_end(self):
        self.bit_stream_file.close()
