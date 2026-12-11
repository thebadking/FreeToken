"""Adaptive-Looped-Qwen4 runtime for the FreeToken qwen4_exp model (rapid-mlx sidecar, Apache-2.0).

Enabled with FT_LOOP_CKPT=/path/loop_sidecar.safetensors. FT_LOOP_T=1|2|3 (default 3), FT_LOOP_ADAPTIVE=1|0 (default 1,
only with T=3), FT_LOOP_TAU1 / FT_LOOP_TAU2 (reference defaults). Layers CORE_START..CORE_END-1 run T times; passes >1 start from the
cross-pass entry (anchor + previous pass exit) and apply the cross-pass mixers before layers 15/19/23/27. Every pass is computed
(graph-safe, no host sync); in adaptive mode each token takes the exit of the first pass whose 4-stream HC syndrome is below tau.

1x cache ('commit_p1'): only pass 1's state is kept. GDN conv/recurrent rows are snapshotted before pass 1 (restored before every
extra pass) and after pass 1 (restored at the end). QSA writes (KV slot, pending index ring, compressed index slab) are recorded
during pass 1 by wrapping the backend's writers, and replayed after the extra passes. Math mirrors the HF port in GPU-box/training/loop.
"""
from __future__ import annotations

import os
from typing import List

import torch
from safetensors.torch import load_file

CORE_START, CORE_END = 12, 28
MIXER_LAYERS = (15, 19, 23, 27)
HC, HD = 4, 2048
EPS = 1e-6


def _rms_match(src, ref, eps=EPS):
    return src * (torch.sqrt(torch.mean(ref * ref, -1, keepdim=True) + eps) / torch.sqrt(torch.mean(src * src, -1, keepdim=True) + eps))


def _one_plus_rms(x, w):
    return x * torch.rsqrt(torch.mean(x * x, -1, keepdim=True) + EPS) * w


def _slot(n, idx, max_slot=1):
    return max(0, min(int(idx), min(n - 1, max_slot)))


def syndrome(h):
    x = h.reshape(-1, HC, HD).float()
    u = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
    s = u.sum(1)
    return float(HC) - (s * s).sum(-1) / float(HC)


class _Sidecar:
    """Pre-folded entry/mixer weights for one T (slots follow the reference: p_idx=p-1, rem_idx=T-1-p)."""

    def __init__(self, tensors, T, device):
        t = {k: v.to(device) for k, v in tensors.items()}
        self.entries, self.mixers = {}, {}
        for p in range(1, T):
            pi, ri = p - 1, T - 1 - p
            ns = t["workspace_entry.g_state_pass"].shape[0]
            a, b = _slot(ns, pi), _slot(ns, ri)
            gs = t["workspace_entry.g_state_base"].float() + t["workspace_entry.g_state_pass"][a].float() + t["workspace_entry.g_state_rem"][b].float()
            gm = t["workspace_entry.g_mix_base"].float() + t["workspace_entry.g_mix_pass"][a].float() + t["workspace_entry.g_mix_rem"][b].float()
            self.entries[p] = dict(
                ws=1.0 + t["workspace_entry.norm_s.weight"].float(), wa=1.0 + t["workspace_entry.norm_a.weight"].float(),
                A=t["workspace_entry.entry_a"].float().t().contiguous(), B=t["workspace_entry.entry_b"].float().t().contiguous(),
                gs=torch.tanh(gs), gm=torch.tanh(gm),
            )
            for lid in MIXER_LAYERS:
                pf = f"cross_pass_mixers.{lid}."
                n2 = t[pf + "gamma_pass"].shape[0]
                a2, b2 = _slot(n2, pi), _slot(n2, ri)
                g = t[pf + "gamma"].float() + t[pf + "gamma_pass"][a2].float() + t[pf + "gamma_rem"][b2].float()
                dk = t[pf + "delta_kappa"].float() + t[pf + "dkappa_pass"][a2].float() + t[pf + "dkappa_rem"][b2].float()
                self.mixers[(p, lid)] = dict(
                    w=1.0 + t[pf + "norm.weight"].float(), A=t[pf + "mix_a"].float().t().contiguous(), B=t[pf + "mix_b"].float().t().contiguous(),
                    g=torch.tanh(g), dk=torch.tanh(dk),
                )

    def entry(self, p, anchor, s_prev):
        e = self.entries[p]
        af = anchor.reshape(-1, HC, HD).float()
        sf = s_prev.reshape(-1, HC, HD).float()
        ns, na = _one_plus_rms(sf, e["ws"]), _one_plus_rms(af, e["wa"])
        s_hat = _rms_match(ns, af)
        d4 = ((torch.cat([ns.flatten(-2), na.flatten(-2)], -1) @ e["A"]) @ e["B"]).reshape_as(af)
        d4 = _rms_match(d4, af)  # delta_rms_match=True in the released sidecar
        return (af + e["gs"] * (s_hat - af) + e["gm"] * d4).flatten(-2).to(anchor.dtype)

    def mix(self, p, lid, x, m_prev):
        m = self.mixers[(p, lid)]
        m4 = m_prev.reshape(-1, HC, HD).float()
        d4 = ((_one_plus_rms(m4, m["w"]).flatten(-2) @ m["A"]) @ m["B"]).reshape_as(m4)
        x4 = x.reshape(-1, HC, HD).float()
        d4 = _rms_match(d4, x4)
        return (x4 + m["dk"] * x4 + m["g"] * d4).flatten(-2).to(x.dtype)


class _Recorder:
    """Wraps the QSA backend writers so pass 1's writes can be replayed after the extra passes."""

    def __init__(self, backend):
        self.b = backend
        self.active = False
        self.kv, self.ring, self.slab = [], [], []
        kvc = backend.kvcache
        orig_store, orig_upd = kvc.store_kv, backend._update_index_cache

        def store(k, v, out_loc, layer_id, *a, **kw):
            if self.active:
                self.kv.append((k.clone(), v.clone(), out_loc.clone(), layer_id))
            return orig_store(k, v, out_loc, layer_id, *a, **kw)

        def upd(index, md, slot):
            r = orig_upd(index, md, slot)
            if self.active:
                ring = kvc.pending_ring(slot)  # [req_slots, ring_capacity, D], a strided view: index (slot, pos), never flatten
                cap = ring.shape[1]
                rr = md.ring_rows.to(torch.int64)
                if not torch.cuda.is_current_stream_capturing():
                    rr = rr[rr >= 0]  # eager prefill masks rows outside the surviving window; a decode graph keeps every row
                req, pos = rr // cap, rr % cap
                cr = md.cmp_rows.to(torch.int64)
                self.ring.append((slot, req, pos, ring[req, pos].clone()))
                self.slab.append((slot, cr, kvc.cmp_k_cache(slot)[cr].clone()))
            return r

        kvc.store_kv, backend._update_index_cache = store, upd
        self._store = orig_store

    def reset(self):
        self.kv, self.ring, self.slab = [], [], []

    def replay(self):
        kvc = self.b.kvcache
        for k, v, out_loc, lid in self.kv:
            self._store(k, v, out_loc, lid)
        for slot, req, pos, data in self.ring:
            kvc.pending_ring(slot)[req, pos] = data
        for slot, rows, data in self.slab:
            kvc.cmp_k_cache(slot)[rows] = data


class LoopRuntime:
    def __init__(self, ckpt: str, T: int = 3, adaptive: bool = True, tau1: float = 2.536153, tau2: float = 2.607781):
        self.ckpt, self.T, self.adaptive, self.tau1, self.tau2 = ckpt, (3 if adaptive else T), adaptive, tau1, tau2
        self._tensors = None
        self._sc = None
        self._rec = None
        self.stats = torch.zeros(4, dtype=torch.long)  # tokens, p1, p2, p3 (host-side, eager steps only)

    @classmethod
    def from_env(cls):
        ck = os.environ.get("FT_LOOP_CKPT")
        if not ck:
            return None
        T = int(os.environ.get("FT_LOOP_T", "3"))
        ad = os.environ.get("FT_LOOP_ADAPTIVE", "1").lower() not in ("0", "false", "no", "off") and T == 3
        return cls(ck, T, ad, float(os.environ.get("FT_LOOP_TAU1", "2.536153")), float(os.environ.get("FT_LOOP_TAU2", "2.607781")))

    def _prepare(self, device, ctx):
        if self._sc is None:
            self._sc = _Sidecar(load_file(self.ckpt, device="cpu"), self.T, device)
        if self._rec is None and ctx.attn_backend is not None and hasattr(ctx.attn_backend, "_update_index_cache"):
            self._rec = _Recorder(ctx.attn_backend)

    # ---- GDN state rows -------------------------------------------------------------------
    @staticmethod
    def _gdn_snap(layers, pool, idx):
        out = {}
        for lid in range(CORE_START, CORE_END):
            if layers[lid]._is_linear:
                li = pool.local_index(lid)
                out[lid] = (pool.conv_states[li].index_select(0, idx).clone(), pool.recurrent_states[li].index_select(0, idx).clone())
        return out

    @staticmethod
    def _gdn_restore(snap, pool, idx):
        for lid, (c, r) in snap.items():
            li = pool.local_index(lid)
            pool.conv_states[li].index_copy_(0, idx, c)
            pool.recurrent_states[li].index_copy_(0, idx, r)

    def run_core(self, layers, hidden: torch.Tensor, batch, ctx) -> torch.Tensor:
        T = self.T
        if batch.phase == "verify":
            raise RuntimeError("FT_LOOP does not support speculative verify batches: start the worker without --speculative-algorithm")
        self._prepare(hidden.device, ctx)
        anchor = hidden
        if T == 1:
            for lid in range(CORE_START, CORE_END):
                hidden = layers[lid].forward(hidden, batch)
            return hidden
        pool = ctx.linear_state_pool
        fla = batch.fla_metadata
        if fla is None:
            from freetoken.attention.linear import build_fla_metadata

            fla = build_fla_metadata(batch, hidden.device, pool)
            batch.fla_metadata = fla
        idx = fla.cache_indices.to(torch.int64)
        pre = self._gdn_snap(layers, pool, idx)
        rec = self._rec
        if rec is not None:
            rec.reset()
            rec.active = True
        s0 = hidden
        for lid in range(CORE_START, CORE_END):
            s0 = layers[lid].forward(s0, batch)
        if rec is not None:
            rec.active = False
        p1 = self._gdn_snap(layers, pool, idx)
        s_prev, outs = s0, []
        for p in range(1, T):
            self._gdn_restore(pre, pool, idx)
            h = self._sc.entry(p, anchor, s_prev)
            for lid in range(CORE_START, CORE_END):
                if lid in MIXER_LAYERS:
                    h = self._sc.mix(p, lid, h, s_prev)
                h = layers[lid].forward(h, batch)
            s_prev = h
            outs.append(h)
        self._gdn_restore(p1, pool, idx)  # commit_p1: keep only pass-1 recurrent / conv state
        if rec is not None:
            rec.replay()  # ... and pass-1 KV / index ring / index slab
        if not self.adaptive:
            return s_prev
        done1 = (syndrome(s0) <= self.tau1).unsqueeze(-1)
        done2 = ((~done1.squeeze(-1)) & (syndrome(outs[0]) <= self.tau2)).unsqueeze(-1)
        return torch.where(done1, s0, torch.where(done2, outs[0], outs[1]))
