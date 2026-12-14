from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

import os
import torch
from freetoken.utils import is_sm90_supported, nvtx_annotate

if TYPE_CHECKING:
    from freetoken.core import Batch


@dataclass
class BatchSamplingArgs:
    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    min_p: torch.Tensor | None = None
    greedy_mask: torch.Tensor | None = None
    penalties: list[tuple[int, torch.Tensor, float, float]] = field(default_factory=list)
    # (row, req.think_state, budget) for rows whose reasoning is capped
    budgets: list[tuple[int, torch.Tensor, int]] = field(default_factory=list)
    # (row, req.think_state, start, max_bias) for rows with the soft </think> ramp
    spirals: list[tuple[int, torch.Tensor, int, float]] = field(default_factory=list)
    # every row whose reasoning is tracked, so each counter advances once per committed token
    think_rows: dict[int, torch.Tensor] = field(default_factory=dict)
    # (row, req.think_state) for rows under the thinking gag (FT_GAG_BAN / FT_GAG_REPEAT)
    gags: list[tuple[int, torch.Tensor]] = field(default_factory=list)
    # row -> req.pend_state [sum, max, count] of the model's own p(</think>) at that row's first position (FT_PEND_LOG diagnostics only)
    pend_rows: dict[int, torch.Tensor] = field(default_factory=dict)
    # largest requested logprobs top-k in the batch; -1 when no row asks
    lp_k: int = -1


PEND_ON = bool(os.environ.get("FT_PEND_LOG"))
PEN_CAP = int(os.environ.get("FT_PEN_CAP", "0") or 0)  # >0: a token counts at most this many times toward the frequency penalty


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def sampling_module():
    """flashinfer.sampling when installed, else the triton kernels with the same API."""
    from freetoken.kernel.backend import is_flashinfer_installed

    if is_flashinfer_installed():
        import flashinfer.sampling as sampling
    else:
        import freetoken.kernel.triton.sampling as sampling
    return sampling


def apply_min_p(probs: torch.Tensor, min_p: torch.Tensor) -> torch.Tensor:
    """Zero tokens below min_p * the row's top probability and renormalize; rows with min_p 0 are unchanged."""
    keep = probs >= (min_p.unsqueeze(1) * probs.amax(dim=-1, keepdim=True))
    probs = probs * keep
    return probs / probs.sum(dim=-1, keepdim=True)


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    min_p: torch.Tensor | None = None,
) -> torch.Tensor:
    sampling = sampling_module()
    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if min_p is not None:
        probs = apply_min_p(probs, min_p)
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)

    if top_p is None:
        assert top_k is not None
        return sampling.top_k_sampling_from_probs(probs, top_k)

    if top_k is None:
        assert top_p is not None
        return sampling.top_p_sampling_from_probs(probs, top_p)

    assert top_k is not None and top_p is not None
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int
    think_ids: tuple[int, int] | None = None  # (<think>, </think>) token ids
    gag_ban: torch.Tensor | None = None   # token ids never sampled while thinking (FT_GAG_BAN)
    gag_hmm: torch.Tensor | None = None   # token ids that may not recur within gag_gap tokens while thinking (FT_GAG_REPEAT=words:gap)
    gag_gap: int = 0
    gag_pairs: list = field(default_factory=list)   # (prev-token ids, banned next id): a word split in two pieces is cut at its second piece
    ban_ids: torch.Tensor | None = None  # token ids that can never be sampled (FT_BAN_CJK)

    def _ban(self, logits: torch.Tensor) -> torch.Tensor:
        if self.ban_ids is None: return logits
        logits = logits.float().clone(); logits.index_fill_(1, self.ban_ids, float("-inf")); return logits

    def _think_state(self, req) -> torch.Tensor | None:
        """Per-request reasoning counter, created on first use. Closed from the start when the prompt does not end inside an open <think> (thinking off, or a template that closes it)."""
        if req.think_state is None:
            start, end = self.think_ids
            ids = req.input_ids[: req.prompt_len]
            last_start = int(((ids == start).nonzero().max()) if (ids == start).any() else -1)
            last_end = int(((ids == end).nonzero().max()) if (ids == end).any() else -1)
            closed = 0 if last_start > last_end else 1
            req.think_state = torch.tensor([0, closed, 99, -1], dtype=torch.int32, device=self.device)
        return req.think_state

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        args = self._prepare0(batch)
        ks = [r.sampling_params.logprobs for r in batch.reqs]
        args.lp_k = min(max(ks), 20) if ks and max(ks) >= 0 else -1
        return args

    def lp_begin(self, logits: torch.Tensor, k: int):
        """Log-softmax of the raw logits and its top-k, taken before any penalty or bias touches the rows."""
        lsm = torch.log_softmax(logits.float(), dim=-1)
        vals, ids = lsm.topk(k, dim=-1) if k > 0 else (lsm[:, :0], lsm[:, :0].to(torch.int64))
        return lsm, vals, ids

    def lp_end(self, st, tokens: torch.Tensor) -> torch.Tensor:
        """[rows, 1 + 2k] pinned host rows: chosen logprob, top-k ids, top-k logprobs; ready once the step's copy event fires."""
        lsm, vals, ids = st
        chosen = lsm.gather(1, tokens.reshape(-1, 1).to(torch.int64))
        packed = torch.cat([chosen, ids.float(), vals], dim=1)
        host = torch.empty(packed.shape, dtype=torch.float32, pin_memory=True)
        host.copy_(packed, non_blocking=True)
        return host

    def _prepare0(self, batch: Batch) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        is_greedy = [p.is_greedy for p in params]
        penalties = []
        budgets = []
        spirals = []
        think_rows = {}
        gags = []
        pend_rows = {}
        for row, req in enumerate(batch.reqs):
            p = req.sampling_params
            if PEND_ON and self.think_ids is not None and req.can_decode:
                if getattr(req, "pend_state", None) is None: req.pend_state = torch.zeros(5, dtype=torch.float32, device=self.device)
                pend_rows[row] = req.pend_state
            if self.think_ids is not None and req.can_decode:
                if p.thinking_budget is not None and p.thinking_budget >= 0:
                    budgets.append((row, self._think_state(req), p.thinking_budget))
                    think_rows[row] = req.think_state
                if p.spiral_start and p.spiral_max > 0:
                    spirals.append((row, self._think_state(req), p.spiral_start, p.spiral_max))
                    think_rows[row] = req.think_state
            if (self.gag_ban is not None or self.gag_hmm is not None or self.gag_pairs) and self.think_ids is not None and req.can_decode:
                gags.append((row, self._think_state(req))); think_rows[row] = req.think_state
            if not (p.presence_penalty or p.frequency_penalty) or not req.can_decode:
                continue
            if req.output_token_counts is None:
                req.output_token_counts = torch.zeros(
                    self.vocab_size, dtype=torch.int32, device=self.device
                )
            penalties.append(
                (row, req.output_token_counts, p.presence_penalty, p.frequency_penalty)
            )
        if all(is_greedy):
            return BatchSamplingArgs(temperatures=None, penalties=penalties, budgets=budgets, spirals=spirals, think_rows=think_rows, pend_rows=pend_rows, gags=gags)

        MIN_P = MIN_T = 1e-6
        # Greedy outputs are selected explicitly in sample(); use neutral sampling
        # parameters for those rows instead of approximating argmax at low temperature.
        ts = [1.0 if g else max(p.temperature, MIN_T) for p, g in zip(params, is_greedy)]
        top_ks = [
            min(p.top_k, self.vocab_size) if not g and p.top_k >= 1 else self.vocab_size
            for p, g in zip(params, is_greedy)
        ]
        top_ps = [
            1.0 if g else min(max(p.top_p, MIN_P), 1.0)
            for p, g in zip(params, is_greedy)
        ]
        temperatures = make_device_tensor(ts, torch.float32, self.device)
        min_ps = [0.0 if g else min(max(p.min_p, 0.0), 1.0) for p, g in zip(params, is_greedy)]
        min_p = make_device_tensor(min_ps, torch.float32, self.device) if any(min_ps) else None
        top_k, top_p = None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(top_ks, torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(top_ps, torch.float32, self.device)
        greedy_mask = (
            make_device_tensor(is_greedy, torch.bool, self.device) if any(is_greedy) else None
        )
        return BatchSamplingArgs(
            temperatures, top_k=top_k, top_p=top_p, min_p=min_p, greedy_mask=greedy_mask, penalties=penalties, budgets=budgets, spirals=spirals, think_rows=think_rows, pend_rows=pend_rows, gags=gags
        )

    @nvtx_annotate("Sampler")
    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        with torch.cuda.nvtx.range("Sampler"):
            logits = self._ban(logits)
            if args.pend_rows: self._pend_accum(logits, args.pend_rows, 1)
            if args.penalties or args.budgets or args.spirals or args.gags:
                logits = logits.float().clone()
            for row, counts, presence, frequency in args.penalties:
                logits[row] -= frequency * (counts.clamp(max=PEN_CAP) if PEN_CAP else counts) + presence * (counts > 0)
            if args.budgets or args.spirals or args.gags:
                self._force_think_end(logits, args, None)
            if args.temperatures is None:  # greedy sampling
                tokens = torch.argmax(logits, dim=-1)
            else:
                tokens = sample_impl(logits.float(), args.temperatures, args.top_k, args.top_p, args.min_p)
                if args.greedy_mask is not None:
                    # Mixed batches still run probability sampling for all rows, but
                    # greedy rows must follow argmax's deterministic tie-breaking.
                    greedy_tokens = torch.argmax(logits, dim=-1).to(tokens.dtype)
                    tokens = torch.where(args.greedy_mask, greedy_tokens, tokens)
            # Update on the sampling stream: overlapped scheduling can prepare the next
            # batch before the previous token reaches Req.input_ids on the CPU.
            for row, counts, _, _ in args.penalties:
                counts.scatter_add_(
                    0, tokens[row : row + 1].long(), counts.new_ones(1)
                )
            for row, state in args.think_rows.items():
                self.advance_think(state, tokens[row : row + 1])
            return tokens

    def sample_verify(self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor) -> torch.Tensor:
        """One token per verify row as decode would sample it, ``drafts`` [bs, k] giving k+1 rows per request.

        Row j of a request is penalized as if its drafts d1..dj were already committed; the penalty counts are not updated.
        """
        bs, k = drafts.shape
        width = k + 1
        logits = self._ban(logits)
        if args.pend_rows: self._pend_accum(logits, args.pend_rows, width)
        if args.penalties:
            logits = self._penalize_rows(logits, args, drafts)
        if args.budgets or args.spirals or args.gags:
            logits = self._force_think_end(logits.float().clone() if not args.penalties else logits, args, drafts)
        if args.temperatures is None:
            return torch.argmax(logits, dim=-1)

        def rows(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.repeat_interleave(width)

        tokens = sample_impl(logits.float(), rows(args.temperatures), rows(args.top_k), rows(args.top_p), rows(args.min_p))
        if args.greedy_mask is not None:
            greedy_tokens = torch.argmax(logits, dim=-1).to(tokens.dtype)
            tokens = torch.where(rows(args.greedy_mask), greedy_tokens, tokens)
        return tokens

    def probs(self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor) -> torch.Tensor | None:
        """[bs*(k+1), V] fp32 distribution each verify row samples from (softmax(T), then top-k, then top-p, as the fused samplers apply them), penalized like sample_verify and one-hot at the argmax on greedy rows; None when every request is greedy."""
        if args.temperatures is None:
            return None
        sampling = sampling_module()
        width = drafts.shape[1] + 1
        logits = self._ban(logits)
        if args.penalties:
            logits = self._penalize_rows(logits, args, drafts)
        if args.budgets or args.spirals or args.gags:
            logits = self._force_think_end(logits.float().clone() if not args.penalties else logits, args, drafts)
        top = None if args.greedy_mask is None else torch.argmax(logits, dim=-1, keepdim=True)
        probs = sampling.softmax(logits.float(), args.temperatures.repeat_interleave(width), enable_pdl=is_sm90_supported())
        # frees the penalized copy before the renorms allocate theirs
        del logits
        if args.min_p is not None:
            probs = apply_min_p(probs, args.min_p.repeat_interleave(width))
        if args.top_k is not None:
            probs = sampling.top_k_renorm_probs(probs, args.top_k.repeat_interleave(width))
        if args.top_p is not None:
            probs = sampling.top_p_renorm_probs(probs, args.top_p.repeat_interleave(width))
        if top is not None:
            greedy = args.greedy_mask.repeat_interleave(width).unsqueeze(1)
            hot = torch.where(greedy, 1.0, probs.gather(1, top))
            probs.masked_fill_(greedy, 0.0).scatter_(1, top, hot)
        return probs

    def _pend_accum(self, logits: torch.Tensor, rows: dict, width: int) -> None:
        """Diagnostics: the model's own probability of closing its thought, read before any bias or penalty touches the logits."""
        end = self.think_ids[1]
        for row, t in rows.items():
            l = logits[row * width].float(); lse = torch.logsumexp(l, -1); pe = torch.exp(l[end] - lse)
            p = torch.exp(l - lse); ent = lse - (p * l).sum()
            t[0] += pe; t[1] = torch.maximum(t[1], pe); t[2] += 1; t[3] += ent; t[4] += p.max()

    def advance_think(self, state: torch.Tensor, tokens: torch.Tensor) -> None:
        """Count ``tokens`` just committed to a request's reasoning and note a closing </think>."""
        state[0] += tokens.numel()
        state[1] = torch.maximum(state[1], (tokens == self.think_ids[1]).any().to(state.dtype))
        if state.numel() > 3 and tokens.numel(): state[3] = tokens[-1].to(state.dtype)
        if self.gag_hmm is not None and state.numel() > 2:
            n = tokens.numel(); pos = torch.isin(tokens.long(), self.gag_hmm).long() * torch.arange(1, n + 1, device=tokens.device); p = pos.max()
            state[2] = torch.where(p > 0, n - p, (state[2] + n).clamp(max=99)).to(state.dtype)   # tokens since the last gagged repeat word

    def _force_think_end(self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor | None) -> torch.Tensor:
        """Once a request has spent its reasoning budget without closing, leave </think> as the only token its row can sample. Verify rows see the drafts before them as committed, so a draft that missed the forced token is rejected."""
        end = self.think_ids[1]
        width = 1 if drafts is None else drafts.shape[1] + 1
        offs = torch.arange(width, device=logits.device)
        for row, state, budget in args.budgets:
            used = state[0] + offs
            closed = state[1] > 0
            if drafts is not None and width > 1:
                seen = torch.cat([offs.new_zeros(1), (drafts[row] == end).cumsum(0)]) > 0
                closed = closed | seen
            force = (used >= budget) & ~closed
            block = logits[row * width : (row + 1) * width]
            block.masked_fill_(force.unsqueeze(1), float("-inf"))
            block[:, end] = torch.where(force, 0.0, block[:, end])
        for row, state, start, max_bias in args.spirals:
            used = (state[0] + offs).float()
            closed = state[1] > 0
            if drafts is not None and width > 1:
                seen = torch.cat([offs.new_zeros(1), (drafts[row] == end).cumsum(0)]) > 0
                closed = closed | seen
            span = max(256.0, 0.45 * start)
            over = (used - start).clamp(min=0)
            gentle = min(6.0, max_bias)
            frac2 = ((over - span) / span).clamp(0, 1)
            bias = torch.where(over <= span, gentle * over / span, gentle + (max_bias - gentle) * frac2 * frac2)
            bias = torch.where(closed, torch.zeros_like(bias), bias)
            logits[row * width : (row + 1) * width, end] += bias
        for row, state in args.gags:
            closed = state[1] > 0
            if drafts is not None and width > 1:
                seen = torch.cat([offs.new_zeros(1), (drafts[row] == end).cumsum(0)]) > 0
                closed = closed | seen
            block = logits[row * width : (row + 1) * width]
            if self.gag_ban is not None:
                block[:, self.gag_ban] = torch.where(closed.unsqueeze(1), block[:, self.gag_ban], torch.full_like(block[:, self.gag_ban], float("-inf")))
            for prev_ids, nxt in self.gag_pairs:
                prev = torch.stack([state[3].long() if j == 0 else drafts[row][j - 1].long() for j in range(width)]) if drafts is not None and width > 1 else state[3].long().reshape(1)
                hit = torch.isin(prev, prev_ids) & ~closed
                block[:, nxt] = torch.where(hit, torch.full_like(block[:, nxt], float("-inf")), block[:, nxt])
            if self.gag_hmm is not None:
                since = []
                for j in range(width):
                    d = (state[2] + j).long()
                    if drafts is not None and j > 0:
                        p = (torch.isin(drafts[row][:j].long(), self.gag_hmm).long() * torch.arange(1, j + 1, device=logits.device)).max()
                        d = torch.where(p > 0, j - p, d)
                    since.append(d)
                gate = (torch.stack(since) < self.gag_gap) & ~closed
                block[:, self.gag_hmm] = torch.where(gate.unsqueeze(1), torch.full_like(block[:, self.gag_hmm], float("-inf")), block[:, self.gag_hmm])
        return logits

    def _penalize_rows(self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor) -> torch.Tensor:
        k = drafts.shape[1]
        width = k + 1
        logits = logits.float().clone()
        # (row j, draft i) pairs with i < j: row j has seen drafts 0..j-1
        pair_rows, pair_drafts = torch.tril_indices(width, k, offset=-1, device=logits.device)
        earlier = torch.ones(k, k, dtype=torch.bool, device=logits.device).tril(-1)
        for req_row, counts, presence, frequency in args.penalties:
            block = logits[req_row * width : (req_row + 1) * width]
            block -= frequency * (counts.clamp(max=PEN_CAP) if PEN_CAP else counts) + presence * (counts > 0)
            if k == 0:
                continue
            d = drafts[req_row].long()
            # presence applies once per token: only to a draft that is new to both the counts and the earlier drafts
            first = ~((d.unsqueeze(1) == d.unsqueeze(0)) & earlier).any(dim=1)
            extra = frequency + presence * ((counts[d] == 0) & first).float()
            block.index_put_((pair_rows, d[pair_drafts]), -extra[pair_drafts], accumulate=True)
        return logits
