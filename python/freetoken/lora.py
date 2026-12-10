"""Runtime LoRA for the Qwen4 experimental model (HF adapter names, rank-r A/B pairs).

Enabled with FT_LORA=/path/a.safetensors[:scale],/path/b.safetensors[:scale] (FT_LORA_SCALE is the default scale; each pair is multiplied by alpha/r). Each pair adds
scale * (x @ A.T) @ B.T to a row slice of the fused projection's output; the base weights stay as loaded.
"""

from __future__ import annotations

import json
import struct

import torch

from freetoken.utils.logger import init_logger

logger = init_logger(__name__)


def _read_safetensors(path: str, device: torch.device) -> tuple[dict[str, torch.Tensor], dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        meta = header.pop("__metadata__", {})
        out = {}
        for name, info in header.items():
            if info["dtype"] != "BF16":
                raise ValueError(f"{name}: expected BF16, got {info['dtype']}")
            lo, hi = info["data_offsets"]
            f.seek(base + lo)
            raw = bytearray(f.read(hi - lo))
            out[name] = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(info["shape"]).to(device)
    return out, meta


def _add(linear, start: int, end: int, a: torch.Tensor, b: torch.Tensor, scale: float) -> None:
    if b.shape[0] != end - start or a.shape[1] != linear.in_features:
        raise ValueError(f"{linear.prefix}: LoRA {tuple(a.shape)} x {tuple(b.shape)} does not fit rows {start}:{end} of {linear.in_features} inputs")
    if getattr(linear, "_lora", None) is None:
        linear._lora = []
    linear._lora.append((start, end, a, b, scale))


def attach_lora(model, path: str, device: torch.device, scale: float = 1.0) -> int:
    """Attach the adapter to ``model`` (a Qwen4ExpForCausalLM); returns the number of pairs attached."""
    tensors, meta = _read_safetensors(path, device)
    alpha, rank = float(meta.get("alpha", 1)), float(meta.get("rank", 1))
    s = scale * alpha / rank
    count = 0

    def pair(layer: int, mod: str):
        a = tensors.get(f"model.layers.{layer}.{mod}.lora_A")
        b = tensors.get(f"model.layers.{layer}.{mod}.lora_B")
        return (a, b) if a is not None and b is not None else (None, None)

    for i, layer in enumerate(model.model.layers.op_list):
        if layer._is_linear:
            g = layer.linear_attn
            proj = g.in_proj_qkvz if g._split_in_proj else g.in_proj
            for mod, start in (("linear_attn.in_proj_qkv", 0), ("linear_attn.in_proj_z", g.conv_dim)):
                a, b = pair(i, mod)
                if a is not None:
                    _add(proj, start, start + b.shape[0], a, b, s)
                    count += 1
            a, b = pair(i, "linear_attn.out_proj")
            if a is not None:
                if g._out_heads_tiled:
                    # the layer feeds out_proj value heads k-head minor; the adapter's columns are k-head major
                    r = g.num_v_heads // g.num_k_heads
                    grouped = torch.arange(g.num_v_heads, device=device).view(g.num_k_heads, r).t().reshape(-1)
                    cols = (grouped.unsqueeze(1) * g.head_v_dim + torch.arange(g.head_v_dim, device=device)).reshape(-1)
                    a = a[:, cols].contiguous()
                _add(g.out_proj, 0, b.shape[0], a, b, s)
                count += 1
        else:
            sa = layer.self_attn
            off = 0
            for mod, rows in (("q_proj", sa._qkv_split[0]), ("k_proj", sa._qkv_split[1]), ("v_proj", sa._qkv_split[2])):
                a, b = pair(i, f"self_attn.{mod}")
                if a is not None:
                    _add(sa.qkv_proj, off, off + rows, a, b, s)
                    count += 1
                off += rows
            a, b = pair(i, "self_attn.o_proj")
            if a is not None:
                _add(sa.o_proj, 0, b.shape[0], a, b, s)
                count += 1
        se = layer.mlp.shared_expert
        for mod, start in (("gate_proj", 0), ("up_proj", None)):
            a, b = pair(i, f"mlp.shared_expert.{mod}")
            if a is not None:
                if start is None:
                    start = b.shape[0]
                _add(se.gate_up_proj, start, start + b.shape[0], a, b, s)
                count += 1
        a, b = pair(i, "mlp.shared_expert.down_proj")
        if a is not None:
            _add(se.down_proj, 0, b.shape[0], a, b, s)
            count += 1
    logger.info("LoRA attached: %d pairs from %s (scale %.3f)", count, path, s)
    return count
