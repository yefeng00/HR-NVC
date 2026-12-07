import torch


class FixedLengthParamQuantizer:
    def __init__(self, motion_model, param_scale, bits=10):
        if motion_model != "affine":
            raise ValueError(f"unknown motion_model: {motion_model}")
        if bits != 10:
            raise ValueError("fixed-length global motion quantization requires bits=10")
        self.motion_model = motion_model
        self.bits = bits
        self.levels = (1 << bits) - 1
        self.half = 1 << (bits - 1)
        self.param_scale = torch.as_tensor(param_scale, dtype=torch.float32)
        self.num_params = self.param_scale.numel()
        if self.num_params != 6:
            raise ValueError("affine global motion requires six parameters")

    @property
    def step(self):
        return self.param_scale / self.half

    def quantize(self, params):
        step = self.step.to(params.device)
        q = torch.round(params / step).clamp(-self.half, self.half - 1)
        return (q + self.half).to(torch.int64)

    def dequantize(self, idx):
        step = self.step.to(idx.device)
        return (idx.to(torch.float32) - self.half) * step

    def frame_bits_gated(self, gates):
        payload_bits = 8 + sum(int(g) for g in gates) * self.num_params * self.bits
        return 8 + ((payload_bits + 7) // 8) * 8

    def pack_frame_gated(self, idx, gates):
        flags = 0
        for i, g in enumerate(gates):
            flags |= (int(g) & 1) << i
        buf = bytearray([flags])
        acc, nbits = 0, 0
        for i, g in enumerate(gates):
            if not g:
                continue
            for v in idx[i].cpu().tolist():
                acc = (acc << self.bits) | int(v)
                nbits += self.bits
                while nbits >= 8:
                    nbits -= 8
                    buf.append((acc >> nbits) & 0xFF)
        if nbits > 0:
            buf.append((acc << (8 - nbits)) & 0xFF)
        return bytes(buf)

    def unpack_frame_gated(self, data, num_refs=2):
        flags = data[0]
        gates = [(flags >> i) & 1 for i in range(num_refs)]
        idx = torch.zeros(num_refs, self.num_params, dtype=torch.int64)
        vals = []
        acc, nbits = 0, 0
        n_on = sum(gates)
        for byte in data[1:]:
            acc = (acc << 8) | byte
            nbits += 8
            while nbits >= self.bits and len(vals) < n_on * self.num_params:
                nbits -= self.bits
                vals.append((acc >> nbits) & self.levels)
        assert len(vals) == n_on * self.num_params
        pos = 0
        for i, g in enumerate(gates):
            if g:
                idx[i] = torch.tensor(
                    vals[pos : pos + self.num_params], dtype=torch.int64
                )
                pos += self.num_params
        return idx, gates
