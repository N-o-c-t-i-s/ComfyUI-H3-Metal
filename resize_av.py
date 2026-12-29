"""Resize an H3 clean AV latent. Apply the additional training transform only inside LBH.

LBH-123-AI 2D Conv V1 inference adapted from the upstream MIT implementation
f34cadb19f10fee7e36091b690cac39b4eb40573. See upscaler/LICENSE-LBH.txt.
"""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "upscaler/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
MODEL_SHA = "6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909"


class AV(C.Structure):
    _fields_ = [
        ("frames", C.c_uint64),
        ("height", C.c_uint64),
        ("width", C.c_uint64),
        ("audio_frames", C.c_uint64),
        ("video_count", C.c_size_t),
        ("audio_count", C.c_size_t),
        ("video", C.POINTER(C.c_float)),
        ("audio", C.POINTER(C.c_float)),
        ("source_frames", C.c_uint64),
        ("temporal_mapping", C.c_uint32),
    ]


def codec():
    lib = C.CDLL(str(ROOT / "engine/libh3latent.dylib"))
    lib.h3_latent_free.argtypes = [C.POINTER(AV)]
    lib.h3_latent_free.restype = None
    for op in (lib.h3_latent_save, lib.h3_latent_load):
        op.argtypes = [C.c_char_p, C.POINTER(AV), C.c_char_p, C.c_size_t]
        op.restype = C.c_int
    return lib


class Upscaler:
    def __init__(self, device):
        from safetensors.torch import load_file

        with MODEL.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA:
                raise ValueError("Unexpected LBH 2D Conv V1 weights.")
        self.device = device
        self.dtype = torch.float16 if device == "mps" else torch.float32
        self.weights = {name: value.to(device, self.dtype) for name, value in load_file(MODEL).items()}
        self.used = set()

    def params(self, stem):
        keys = [stem + ".weight", stem + ".bias"]
        self.used.update(keys)
        return [self.weights[k] for k in keys]

    def condition(self, factors):
        freq = 2.0 ** torch.arange(16, dtype=torch.float32)
        phase = torch.tensor(factors, dtype=torch.float32)[:, None] * freq
        emb = torch.cat([phase.sin(), phase.cos()], dim=1).reshape(1, 96).to(self.device, self.dtype)
        emb = F.linear(emb, *self.params("resizer.embed.linear.0"))
        return F.linear(F.silu(emb), *self.params("resizer.embed.linear.2"))

    def temporal(self, x, block):
        # Express the channel-wise 5x1x1 filter as five temporal shifts. This
        # avoids a large grouped 3D convolution on the MPS backend.
        stem = f"temporal_blocks.{block}"
        z = F.silu(F.group_norm(x, 32, *self.params(stem + ".norm")))
        weight, bias = self.params(stem + ".dwconv")
        ends = z.new_zeros((2, *z.shape[1:]))
        z = torch.cat((ends, z, ends), dim=0)
        y = bias.reshape(1, -1, 1, 1)
        for i in range(5):
            y = y + z[i : i + len(x)] * weight[:, :, i].transpose(0, 1)
        weight, bias = self.params(stem + ".pwconv")
        return x + F.conv2d(y, weight[:, :, 0].contiguous(), bias)

    def resize(self, x, target, tier):
        condition = self.condition((target[0] / x.shape[-2], target[1] / x.shape[-1], tier - 1))
        h = F.conv2d(x, *self.params("resizer.conv_in"), padding=1)
        for group, label in enumerate(("in", "out")):
            if group:
                h = F.interpolate(h, size=target, mode="bilinear", align_corners=False)
            for i in range(12):
                base = f"resizer.{label}_blocks.{i}"
                f = F.group_norm(h, 32, *self.params(base + ".in_layers.0"))
                f = F.conv2d(F.silu(f), *self.params(base + ".in_layers.2"), padding=1)
                gain, shift = F.linear(F.silu(condition), *self.params(base + ".emb_layers.1")).chunk(
                    2, 1
                )
                f = F.group_norm(f, 32, *self.params(base + ".out_norm"))
                f = f * (1 + gain[:, :, None, None]) + shift[:, :, None, None]
                h = h + F.conv2d(F.silu(f), *self.params(base + ".out_layers.2"), padding=1)
                if i % 2 == 0:
                    h = self.temporal(h, group)
        h = F.silu(F.group_norm(h, 32, *self.params("resizer.norm_out")))
        result = F.conv2d(h, *self.params("resizer.conv_out"), padding=1)
        if self.used != set(self.weights):
            raise ValueError("Unmatched upscaler tensors")
        return result

    def __call__(self, x, target, tier):
        # Twelve temporal convolutions of radius two. Keep real context on
        # each side so seams never depend on artificial zero-padded frames.
        size, overlap = 32, 24
        blocks = []
        for i in range(0, len(x), size):
            start, end = max(i - overlap, 0), min(i + size + overlap, len(x))
            z = self.resize(x[start:end].to(self.device, self.dtype), target, tier)
            blocks.append(z[i - start : i - start + size].cpu().float())
            del z
            print(f"@phase {time.monotonic()} {min(i + size, len(x))} {len(x)} upscale", flush=True)
        return torch.cat(blocks, dim=0)


@torch.inference_mode()
def resize(source, out, width, height, method, tier, device="mps"):
    if (
        min(height, width) < 32
        or width % 32
        or height % 32
        or width * height > 1344 * 768
        or not 1 <= tier <= 6
        or method not in ("lbh", "bicubic", "bilinear")
    ):
        raise ValueError("Invalid target, method or sharpness tier.")
    if out.exists():
        raise FileExistsError(out)
    lib = codec()
    av = AV()
    error = C.create_string_buffer(512)
    if not lib.h3_latent_load(bytes(source), av, error, len(error)):
        raise ValueError(error.value.decode())
    try:
        target = height // 16, width // 16
        if not av.video_count or not av.audio_count or av.temporal_mapping or not av.source_frames:
            raise ValueError("The source must be a native joint H3 generation.")
        if not av.height <= target[0] <= av.height * 4 or not av.width <= target[1] <= av.width * 4:
            raise ValueError("Only 1x to 4x spatial upscaling is supported.")
        f = np.ctypeslib.as_array(av.video, shape=(24, av.frames, av.height, av.width))
        x = torch.from_numpy(f).permute(1, 0, 2, 3).contiguous()
        if target == (av.height, av.width):
            y = x
        elif method == "lbh":
            # LBH was trained on Comfy AV latents with an additional channel
            # transform. Undo only that transform before native H3 re-noising.
            vae = json.loads((ROOT / "engine/models/Ref2VA/video_vae/config.json").read_text())
            mean = torch.tensor(vae["latents_mean"]).view(1, 24, 1, 1)
            std = torch.tensor(vae["latents_std"]).view(1, 24, 1, 1)
            y = Upscaler(device)((x - mean) / std, target, tier) * std + mean
            if not 0.4 < y.square().mean().sqrt() / x.square().mean().sqrt() < 2.0:
                raise ValueError("Upscaled latent statistics are inconsistent with the source.")
        else:
            y = F.interpolate(x, size=target, mode=method, align_corners=False)
        if not torch.isfinite(y).all() or y.shape != (av.frames, 24, *target):
            raise ValueError("Invalid upscaled latent")
        y = y.permute(1, 0, 2, 3).contiguous().numpy()
        new = AV(
            av.frames,
            *target,
            av.audio_frames,
            y.size,
            av.audio_count,
            y.ctypes.data_as(C.POINTER(C.c_float)),
            av.audio,
            av.source_frames,
            0,
        )
        if not lib.h3_latent_save(bytes(out), new, error, len(error)):
            raise ValueError(error.value.decode())
        print(
            f"Upscale: {method}, {av.width}x{av.height} -> {new.width}x{new.height}, "
            f"tier={tier} video_rms={np.sqrt(np.mean(y * y)):.5f} audio_preserved=true"
        )
    finally:
        lib.h3_latent_free(av)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("--method", choices=["lbh", "bicubic", "bilinear"], default="lbh")
    parser.add_argument("--tier", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args()
    begin = time.monotonic()
    resize(args.source, args.output, args.width, args.height, args.method, args.tier, args.device)
    print(f"Upscale processing: {time.monotonic() - begin:.2f}s")
