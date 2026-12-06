"""Routed-expert banks straight from a GGUF's ``blk.N.ffn_{gate,up,down}_exps`` tensors, in their packed ggml rows: pinned host banks for the offload cache, or device banks for resident experts.

Each layer keeps its own ggml types, so each layer gets its own bank shapes: ``gate_up`` [E, 2I, row_bytes] (expert e's gate rows, then its up rows) and ``down`` [E, H, row_bytes]; a layer whose gate_up and down are both float (BF16 / F16 / F32) loads and runs bf16 ([E, 2I, H] and [E, H, I], the fused MoE's dtype), while a mixed float/quant layer keeps the float half in the file's own dtype, as main does.
A GGUF that stores ``ffn_gate_up_exps`` (gemma4) already holds the gate_up rows in that order.
When NVFP4 experts carry per-expert ``.scale`` tensors, every layer also gets ``global`` [E, 4] fp32: the (gate, up, down, 1) weight_scale_2, 1 where a tensor has none.
gpt-oss files carry per-expert gate / up / down biases; every layer then also gets ``gate_up_bias`` [E, 2I] and ``down_bias`` [E, H] bf16 rows, so the bias follows the expert through the slot cache like its weights do."""

from __future__ import annotations

import contextlib
import os

import torch

from freetoken.layers.quantization import QuantKind
from freetoken.layers.quantization.ggml_types import float_dtype, has_expert_scales, mmq_tail_bytes, pad_rows, type_name
from freetoken.utils import init_logger

from .reader import GgufTensorInfo, gguf_tensor_index
from .tensors import float_tensor, weight_scale

logger = init_logger(__name__)


def _expert_rows(info: GgufTensorInfo) -> torch.Tensor:
    """[E, rows, row_bytes] packed ggml rows, or an [E, rows, K] view in the file's float dtype; the
    bank allocation that copies decides bf16 (a whole-layer float layer) or the file's dtype (a mixed one)."""
    k, rows, experts = info.ne
    raw = torch.from_numpy(info.data()).view(experts, rows, info.nbytes // (experts * rows))
    dtype = float_dtype(info.ggml_type)
    return raw if dtype is None else raw.view(dtype)


def _drop_page_cache(info: GgufTensorInfo) -> None:
    try:
        fd = os.open(info.path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, info.offset, info.nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _device_bank(shape: tuple[int, ...], ggml_type: int, k: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """An [E, rows, row] device bank; a zero row follows the last one when ggml's MMQ tiles read past it."""
    experts, rows, row = shape
    flat = torch.empty(experts * rows + pad_rows(ggml_type, k), row, dtype=dtype, device=device)
    flat[experts * rows :].zero_()
    return flat[: experts * rows].view(shape)


def resident_expert_bank(info: GgufTensorInfo, device: torch.device) -> torch.Tensor:
    """One stacked ``[E, rows, K]`` expert tensor as a resident device bank, in its packed ggml rows."""
    rows = _expert_rows(info)
    bank = _device_bank(tuple(rows.shape), info.ggml_type, info.ne[0], rows.dtype, device)
    bank.copy_(rows)
    return bank


def _expert_scales(gate_up: list[GgufTensorInfo], down: GgufTensorInfo, experts: int) -> torch.Tensor:
    """[E, 4] fp32 (gate, up, down, 1) weight_scale_2 of one layer's experts."""
    gate, up = gate_up if len(gate_up) == 2 else (gate_up[0], gate_up[0])
    out = torch.ones(experts, 4, dtype=torch.float32)
    for col, info in enumerate((gate, up, down)):
        s = weight_scale(info)
        if s is None:
            continue
        if s.numel() != experts:
            raise NotImplementedError(f"{info.name}: {s.numel()} scales for {experts} experts")
        out[:, col] = s
    return out


def _claim_shm_bank(*names: str) -> bool:
    """True when this process just claimed these banks (and must fill them); False = attach them.

    ``open(..., O_CREAT | O_EXCL)`` is the atomic claim: exactly one process wins per bank, and
    the claim file survives, so no later process truncates (and thereby wipes) a bank another
    process has mapped."""
    import errno

    from freetoken.moe.host_banks import _shm_ready_path

    won = False
    for name in names:
        try:
            fd = os.open(_shm_ready_path(name), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except OSError as exc:
            if exc.errno != errno.EEXIST:
                raise
            continue
        os.close(fd)
        won = True
    return won


def _bank_bytes(index, first_layer: int, layer: int) -> tuple[int, int, int]:
    """(gate_up_bytes, down_bytes, experts) of one MoE layer's expert banks, read straight from the
    GGUF index -- no tensors materialized.

    Mirrors the shape math of :func:`load_gguf_expert_banks` exactly: ``gate_up`` stacks the
    [rows, row_bytes] blocks of all ``experts`` experts (gate|up as one tensor or as two of identical
    ggml type) and ``down`` its own, so a bank sized from these numbers is byte-identical to one
    allocated during the fill. Bytes, not element counts: a float layer's bf16 bank holds exactly the
    file's float bytes."""
    blk = f"blk.{first_layer + layer}"
    down = index[f"{blk}.ffn_down_exps.weight"]
    if f"{blk}.ffn_gate_up_exps.weight" in index:
        gate = index[f"{blk}.ffn_gate_up_exps.weight"]
        gate_up_bytes = gate.nbytes
    else:
        gate, up = index[f"{blk}.ffn_gate_exps.weight"], index[f"{blk}.ffn_up_exps.weight"]
        if gate.ggml_type != up.ggml_type:
            raise NotImplementedError(f"{blk}: gate and up experts have different ggml types")
        gate_up_bytes = gate.nbytes + up.nbytes
    return gate_up_bytes, down.nbytes, gate.ne[2]


def _shm_bank_ready(index, shared_key: str, first_layer: int, layer: int, scaled: bool) -> bool:
    """True when a previous process already filled *and* sized this layer's banks.

    Beyond the ``.ready`` marker this checks that every bank file's size matches this
    model's own bank sizes: a marker left behind by a crashed load (banks created but
    never filled) or by a different model would otherwise be trusted and the process would
    decode uninitialized pages."""
    gate_up_bytes, down_bytes, experts = _bank_bytes(index, first_layer, layer)
    from freetoken.moe.host_banks import _BLK, _shm_path, is_shm_ready

    want = {
        f"{shared_key}_l{layer}_gate_up": gate_up_bytes,
        f"{shared_key}_l{layer}_down": down_bytes,
    }
    if scaled:
        want[f"{shared_key}_l{layer}_global"] = experts * 4 * 4
    for name, nbytes in want.items():
        if not is_shm_ready(name):
            return False
        try:
            asize = ((nbytes + _BLK - 1) // _BLK) * _BLK
            if os.path.getsize(_shm_path(name)) != asize:
                return False
        except OSError:
            return False
    return True


def load_gguf_expert_banks(model_path: str, num_layers: int, *, first_layer: int = 0, dummy: bool = False, device: torch.device | None = None, shared_key: str | None = None):
    """``ExpertBanks`` with one bank per (layer, role): pinned host banks for the offload cache, filled from the file and pinned while later layers load, or resident banks on ``device``.

    ``shared_key``: when set, back each host bank with a named file in ``/dev/shm`` so
    multiple processes (one per GPU) share the same physical pages.  The first process to
    start is the owner and fills the banks from disk; subsequent ones attach the existing
    mapping and skip the fill entirely.  Each process still calls cudaHostRegister on its
    own VA (CUDA allows this).  ``shared_key`` is ignored when ``device`` is not None
    (resident banks live on-device and cannot be shared this way).

    Attaching is all-or-nothing: the layers are pre-scanned, and if any layer's banks are
    not filled to this model's exact shapes every process re-fills from disk."""
    from freetoken.moe.expert_banks import ExpertBanks
    from freetoken.moe.host_banks import HostBank, PinPipeline

    use_shm = shared_key is not None and device is None
    index = gguf_tensor_index(model_path)
    scaled = has_expert_scales({name: info.ggml_type for name, info in index.items()})
    # gpt-oss: a bias tensor per expert and role; other families ship none
    biased = f"blk.{first_layer}.ffn_gate_exps.bias" in index
    if use_shm and not biased and not dummy:
        # gpt-oss bias banks are anonymous (not shm-backed), so a partial attach would mix
        # shared and private per layer; treat them as always-owned below instead.
        attach = all(_shm_bank_ready(index, shared_key, first_layer, l, scaled) for l in range(num_layers))
    else:
        attach = False
    roles = ("gate_up", "down", "global") if scaled else ("gate_up", "down")
    roles += ("gate_up_bias", "down_bias") if biased else ()
    sources: dict[str, list[torch.Tensor]] = {role: [] for role in roles}
    tails: dict[str, list[int]] = {role: [] for role in roles}
    tags = []
    # track (shm_name, bank) pairs for marking ready after the PinPipeline drains
    _owned_banks: list[tuple[str, HostBank]] = []
    _attached = 0
    with PinPipeline() if device is None else contextlib.nullcontext() as pins:
        for layer in range(num_layers):
            blk = f"blk.{first_layer + layer}"
            down = index[f"{blk}.ffn_down_exps.weight"]
            if f"{blk}.ffn_gate_up_exps.weight" in index:
                gate = index[f"{blk}.ffn_gate_up_exps.weight"]
                parts = [gate]
            else:
                gate, up = index[f"{blk}.ffn_gate_exps.weight"], index[f"{blk}.ffn_up_exps.weight"]
                if gate.ggml_type != up.ggml_type:
                    raise NotImplementedError(f"{blk}: gate and up experts have different ggml types")
                parts = [gate, up]
            tags.append(("ggml", type_name(gate.ggml_type), type_name(down.ggml_type)))
            tails["gate_up"].append(mmq_tail_bytes(gate.ggml_type, gate.ne[0]))
            tails["down"].append(mmq_tail_bytes(down.ggml_type, down.ne[0]))
            if scaled:
                tails["global"].append(0)
            if biased:
                tails["gate_up_bias"].append(0)
                tails["down_bias"].append(0)
            # a whole-layer float layer runs the bf16 fused MoE; a mixed float/quant layer keeps the float half's own dtype
            pure_float = float_dtype(gate.ggml_type) is not None and float_dtype(down.ggml_type) is not None
            # claim-or-attach per layer: the first process to create a bank's ``.claim`` owns and
            # fills it; every later one attaches what is already in RAM. Never ``ftruncate`` an
            # existing bank -- that zeroes pages another worker already mapped.
            fill_layer = not (attach and _claim_shm_bank(f"{shared_key}_l{layer}_gate_up", f"{shared_key}_l{layer}_down"))
            gate_up_shape = (gate.ne[2], sum(info.ne[1] for info in parts), gate.nbytes // (gate.ne[2] * gate.ne[1]))
            experts = gate.ne[2]
            gu_dtype, down_dtype = (torch.bfloat16, torch.bfloat16) if pure_float else (
                float_dtype(gate.ggml_type) or torch.uint8, float_dtype(down.ggml_type) or torch.uint8,
            )
            if device is None:
                shm_gu = f"{shared_key}_l{layer}_gate_up" if use_shm else None
                shm_dn = f"{shared_key}_l{layer}_down" if use_shm else None
                host = {
                    "gate_up": HostBank(gate_up_shape, gu_dtype, shm_name=shm_gu, create=fill_layer),
                    "down": HostBank((down.ne[2], down.ne[1], down.nbytes // (down.ne[2] * down.ne[1])), down_dtype, shm_name=shm_dn, create=fill_layer),
                }
                if scaled:
                    shm_gl = f"{shared_key}_l{layer}_global" if use_shm else None
                    host["global"] = HostBank((experts, 4), torch.float32, shm_name=shm_gl, create=fill_layer)
                banks = {role: bank.tensor for role, bank in host.items()}
                if use_shm:
                    # on attach every bank is already filled and marked ready: nothing to mark again
                    if fill_layer:
                        _owned_banks.extend((bank.shm_name, bank) for bank in host.values())
                    else:
                        _attached += 1
            else:
                host = None
                banks = {
                    "gate_up": _device_bank(gate_up_shape, gate.ggml_type, gate.ne[0], gu_dtype, device),
                    "down": _device_bank((down.ne[2], down.ne[1], down.nbytes // (down.ne[2] * down.ne[1])), down.ggml_type, down.ne[0], down_dtype, device),
                }
                if scaled:
                    banks["global"] = torch.empty(experts, 4, dtype=torch.float32, device=device)
            # determine which banks need filling (owner banks, or all non-shm banks)
            def _needs_fill(role: str) -> bool:
                return fill_layer
            # an attached layer never reads the GGUF tensors -- mmap alone gives it the pages
            rows = [_expert_rows(info) for info in parts] if fill_layer else None
            d = _expert_rows(down) if fill_layer else None
            if scaled and _needs_fill("global"):
                banks["global"].copy_(_expert_scales(parts, down, experts))
            if biased:
                missing = [f"{blk}.ffn_{p}_exps.bias" for p in ("gate", "up", "down") if f"{blk}.ffn_{p}_exps.bias" not in index]
                if missing:
                    raise NotImplementedError(f"{model_path}: {', '.join(missing)}: the per-expert biases ship on every layer of a gpt-oss file")
                # gpt-oss per-expert biases: gate|up as one [E, 2I] row block, down as [E, H]
                gate_b, up_b, down_b = (
                    float_tensor(index[f"{blk}.ffn_{p}_exps.bias"]).to(torch.bfloat16) for p in ("gate", "up", "down")
                )
                gate_up_bias, down_bias = torch.cat([gate_b, up_b], dim=1), down_b
                for role, rows_bias in (("gate_up_bias", gate_up_bias), ("down_bias", down_bias)):
                    if rows_bias.shape[0] != experts:
                        raise NotImplementedError(f"{blk}.{role}: {tuple(rows_bias.shape)} for {experts} experts")
                    if device is None:
                        host[role] = HostBank(tuple(rows_bias.shape), torch.bfloat16)
                        banks[role] = host[role].tensor
                    else:
                        banks[role] = torch.empty_like(rows_bias, device=device)
                    banks[role].copy_(rows_bias)
            if dummy:
                if _needs_fill("gate_up"):
                    banks["gate_up"].zero_()
                if _needs_fill("down"):
                    banks["down"].zero_()
                if biased:
                    banks["gate_up_bias"].zero_()
                    banks["down_bias"].zero_()
            else:
                if _needs_fill("gate_up"):
                    assert rows is not None
                    start = 0
                    for r in rows:
                        banks["gate_up"][:, start : start + r.shape[1]].copy_(r)
                        start += r.shape[1]
                if _needs_fill("down"):
                    banks["down"].copy_(d)
                if _needs_fill("gate_up") or _needs_fill("down"):
                    for info in (*parts, down):
                        _drop_page_cache(info)
            if device is None:
                pins(layer, host)
            for role, bank in banks.items():
                sources[role].append(bank)
    # a bank's claim marker was created before its fill, so it needs no post-fill marking;
    # a load that died mid-fill leaves claims whose bank sizes below won't match this model's,
    # which the attach scan rejects.
    del _owned_banks
    total = sum(t.numel() * t.element_size() for ts in sources.values() for t in ts)
    shm_note = "" if not use_shm else (
        f" (shared /dev/shm: attached {_attached}/{num_layers} layers, filled {num_layers - _attached})"
        if attach else " (shared /dev/shm: filled by this process)"
    )
    logger.info_rank0(f"GGUF expert banks: {num_layers} layers, {total / 2**30:.1f} GiB {'on ' + str(device) if device is not None else 'in host RAM'}{shm_note}")
    # the _bias formats are the gguf layouts plus the per-expert bias bank rows (_BANK_SCHEMAS)
    return ExpertBanks(("gguf_scaled" if scaled else "gguf") + ("_bias" if biased else ""), sources, kind=QuantKind.GGUF, kernel="ggml", layout=None, layer_tags=tags, row_tail_bytes=tails)


__all__ = ["load_gguf_expert_banks", "resident_expert_bank"]
