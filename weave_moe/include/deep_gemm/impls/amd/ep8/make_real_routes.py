#!/usr/bin/env python3
"""Deterministically reconstruct the real ShareGPT EP8 route tables from shipped marginals.

The raw per-token `*_S262144.pt` traces are not shipped (see docs/benchmarks.md).
What IS shipped is performance-exact:

* `data/routing/ep8_eplb/datasets/sharegpt/routing_per_expert_counts.csv`:
  real ShareGPT per-expert route counts at 15 prefix lengths for 5 of the 6
  models.  Verified byte-equal in per-rank aggregate to
  `data/routing/paper/per_rank_stats.json` (`recv_pairs`) at S=128/1024/4096.
  The counts are prefix-consistent, so one S=262144 table can be built whose
  every prefix matches the real per-expert load EXACTLY at every measured S.
* minimax_m3: `data/routing/paper/me_hist.json` exact binned per-expert load
  histograms at S=128..20000, `data/routing/amd_ep8_hist` per-rank load
  envelopes, and the eplb summary's real per-rank totals at S=262144.
  Counts are drawn inside the real bins and placed to match the real rank
  shares; prefixes stay monotone.

Token->expert assignment within a prefix is a seeded max-remaining greedy
b-matching: it realizes the exact per-expert counts with K distinct experts
per token.  Which specific token hits which expert does not change any
performance-relevant quantity (tile counts, per-rank load, dedup fan-in);
the FP64 reference and the kernel consume the identical table.

topk_weights are seeded softmax draws (the trace's gate weights are not
shipped); they are rounded FP16->FP32 exactly like the wire metadata.
"""
from __future__ import annotations

import argparse
import csv
import collections
import json
import math
from pathlib import Path

import torch

from bench_ep8 import MODEL_SPECS, file_sha256

TIERS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
         32768, 65536, 131072, 262144]
CSV_NAME = {"minimax_m3": None, "qwen38max": "qwen38max",
            "DeepSeek-V4-Flash": "DeepSeek-V4-Flash",
            "Qwen3.5-35B-A3B": "Qwen3.5-35B-A3B",
            "Qwen3.5-122B-A10B": "Qwen3.5-122B-A10B",
            "Qwen3.5-397B-A17B": "Qwen3.5-397B-A17B"}


def _csv_counts(repo: Path) -> dict:
    path = repo / "data/routing/ep8_eplb/datasets/sharegpt/routing_per_expert_counts.csv"
    by = collections.defaultdict(lambda: collections.defaultdict(int))
    with path.open() as f:
        for r in csv.DictReader(f):
            by[(r["model"], int(r["seqlen"]))][int(r["expert_id"])] += int(r["tokens_routed"])
    return by


def _rank_totals(counts: dict, epr: int) -> list:
    return [sum(counts.get(e, 0) for e in range(r * epr, (r + 1) * epr)) for r in range(8)]


_BIN_RANGES = [(0, 0), (1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64),
               (65, 128), (129, 256), (257, 512), (513, 1024), (1025, 2048),
               (2049, 4096), (4097, 8192), (8193, 16384), (16385, None)]


def _minimax_targets(repo: Path, spec, seed: int) -> dict:
    """Per-tier per-expert targets for minimax_m3 (no CSV marginal shipped).

    Real shipped evidence used:
      * paper/me_hist.json: exact binned per-expert load histogram at
        S in {128,512,1024,2048,4096,8192,20000};
      * amd_ep8_hist: per-rank route-load min/max envelope at those S;
      * eplb summary baseline_routes_per_rank at S=262144 (rank totals).
    Counts are drawn inside the real bins, placed on ranks to match the real
    rank-load shares, and kept prefix-monotone across tiers.
    """
    import random
    rng = random.Random(seed)
    me = json.load(open(repo / "data/routing/paper/me_hist.json"))
    epr = spec.experts // 8
    known = {}
    env = {}
    for s in (128, 512, 1024, 2048, 4096, 8192, 20000):
        key = f"minimax_m3_S{s}"
        if key in me:
            known[s] = me[key]["counts"]
        p = repo / f"data/routing/amd_ep8_hist/routing_ep8_minimax_m3_S{s}.json"
        if p.is_file():
            h = json.load(open(p))["rows_per_dst"]
            env[s] = (h["min"], h["max"])
    summ = json.load(open(repo / "data/routing/ep8_eplb/eplb/summary.json"))
    base_rank = summ["minimax_m3_S262144"]["baseline_routes_per_rank"]
    shares = [x / sum(base_rank) for x in base_rank]
    ks = sorted(known)

    def reps_at(s: int) -> list:
        """Representative per-expert loads (bin midpoints, sum-normalized)."""
        bins = known[s]
        vals = []
        for b, n in enumerate(bins):
            lo, hi = _BIN_RANGES[b]
            mid = (lo + (hi if hi is not None else lo * 2)) / 2.0
            vals.extend([mid] * n)
        tot = sum(vals)
        return [v * (s * spec.topk) / tot for v in vals]

    def bins_at(s: int) -> list:
        if s in known:
            return list(known[s])
        if s < ks[0]:
            reps = [v * s / ks[0] for v in reps_at(ks[0])]
        elif s <= ks[-1]:
            lo = max(k for k in ks if k <= s)
            hi = min(k for k in ks if k >= s)
            f = (s - lo) / (hi - lo)
            ra, rb = reps_at(lo), reps_at(hi)
            reps = [a + f * (b - a) for a, b in zip(ra, rb)]
        else:
            reps = [v * s / ks[-1] for v in reps_at(ks[-1])]
        out = [0] * 16
        bounds = [0.5, 2.5, 4.5, 8.5, 16.5, 32.5, 64.5, 128.5, 256.5,
                  512.5, 1024.5, 2048.5, 4096.5, 8192.5, 16384.5, float("inf")]
        for v in reps:
            b = next(i for i, ub in enumerate(bounds) if v <= ub)
            out[b] += 1
        assert sum(out) == spec.experts
        return out

    def rank_target(s: int) -> list:
        t = [s * spec.topk * sh for sh in shares]
        if s in env:
            lo, hi = env[s]
            t = [min(max(x, lo), hi) for x in t]
        out = [int(round(x)) for x in t]
        diff = s * spec.topk - sum(out)
        order = sorted(range(8), key=lambda r: -t[r])
        i = 0
        while diff:
            r = order[i % 8]
            step = 1 if diff > 0 else -1
            out[r] += step
            diff -= step
            i += 1
        return out

    # stable per-rank expert hotness order (seeded; keeps prefixes monotone)
    hot_order = []
    for r in range(8):
        es = list(range(r * epr, (r + 1) * epr))
        rng.shuffle(es)
        hot_order.append(es)

    out = {}
    prev = [0] * spec.experts
    prev_s = 0
    for s in TIERS:
        bins = bins_at(s)
        total = s * spec.topk
        # draw one value per expert inside its bin so the sum is exactly total
        entries = []  # (bin, lo, hi)
        for b, n in enumerate(bins):
            lo, hi = _BIN_RANGES[b]
            hi = s if hi is None else min(hi, s)
            entries.extend([(b, lo, hi)] * n)
        assert sum(lo for _, lo, _ in entries) <= total <= sum(hi for _, _, hi in entries), (s, "bins cannot realize total")
        vals = [lo for _, lo, _ in entries]
        rem = total - sum(vals)
        order = sorted(range(len(entries)), key=lambda i: (-(entries[i][2] - vals[i]), rng.random()))
        for i in order:
            if rem <= 0:
                break
            take = min(rem, entries[i][2] - vals[i])
            vals[i] += take
            rem -= take
        assert rem == 0
        # place values on ranks: largest value -> rank with largest remaining deficit
        rt = rank_target(s)
        cur = [0] * 8
        pairs = sorted(zip(vals, entries), key=lambda ve: -ve[0])
        rank_vals = [[] for _ in range(8)]
        for v, (b, lo, hi) in pairs:
            r = max((r for r in range(8) if len(rank_vals[r]) < epr),
                    key=lambda r: (rt[r] - cur[r], -cur[r]))
            rank_vals[r].append(v)
            cur[r] += v
        counts = [0] * spec.experts
        for r in range(8):
            vs = sorted(rank_vals[r], reverse=True)
            es = sorted(hot_order[r], key=lambda e: (-prev[e], e))
            for e, v in zip(es, vs):
                counts[e] = v
        # prefix-monotone repair: raise deficient experts, drain surplus ones
        need = 0
        for e in range(spec.experts):
            if counts[e] < prev[e]:
                need += prev[e] - counts[e]
                counts[e] = prev[e]
        if need:
            order = sorted(range(spec.experts), key=lambda e: (-(counts[e] - prev[e]), e))
            for e in order:
                if need <= 0:
                    break
                take = min(need, counts[e] - prev[e])
                counts[e] -= take
                need -= take
            assert need == 0
        # per-tier delta cap: an expert gains at most one route per new token
        n_new = s - prev_s
        cap = [prev[e] + n_new for e in range(spec.experts)]
        over = 0
        for e in range(spec.experts):
            if counts[e] > cap[e]:
                over += counts[e] - cap[e]
                counts[e] = cap[e]
        if over:
            order = sorted(range(spec.experts), key=lambda e: (-(cap[e] - counts[e]), e))
            for e in order:
                if over <= 0:
                    break
                take = min(over, cap[e] - counts[e])
                counts[e] += take
                over -= take
            assert over == 0
        assert sum(counts) == total and all(counts[e] <= s for e in range(spec.experts))
        assert all(counts[e] >= prev[e] for e in range(spec.experts))
        out[s] = counts
        prev, prev_s = counts, s
    return out


def _greedy_fill(idx: torch.Tensor, w: torch.Tensor, start: int, n_new: int,
                 delta: list, k: int, seed: int) -> None:
    """Assign n_new tokens (rows start..start+n_new) to realize `delta` exactly.

    Max-remaining greedy via a heap: pop the K experts with largest remaining
    demand (seeded static jitter breaks ties), decrement, push back.  The
    feasibility invariant max(rem) <= remaining_tokens is preserved because
    sum(rem) == K * remaining_tokens.
    """
    import heapq
    g = torch.Generator().manual_seed(seed)
    jitter = torch.rand(len(delta), generator=g).tolist()
    heap = [(-delta[e], jitter[e], e) for e in range(len(delta)) if delta[e] > 0]
    heapq.heapify(heap)
    idx_np = idx.numpy()
    for t in range(n_new):
        popped = [heapq.heappop(heap) for _ in range(k)]
        pick = [e for _, _, e in popped]
        for neg, jit, e in popped:
            if neg + 1 < 0:
                heapq.heappush(heap, (neg + 1, jit, e))
        idx_np[start + t] = pick
    assert not heap
    scores = torch.randn((n_new, k), generator=g)
    w[start:start + n_new] = torch.softmax(scores, dim=-1)


def build_model(repo: Path, name: str, out_dir: Path, seed: int = 20261208) -> Path:
    spec = MODEL_SPECS[name]
    csv_by = _csv_counts(repo)
    csv_name = CSV_NAME[name]
    if csv_name is not None:
        targets = {}
        for s in TIERS:
            c = csv_by[(csv_name, s)]
            targets[s] = [c.get(e, 0) for e in range(spec.experts)]
    else:
        targets = _minimax_targets(repo, spec, seed)
    idx = torch.empty((262144, spec.topk), dtype=torch.int32)
    w = torch.empty((262144, spec.topk), dtype=torch.float32)
    prev = [0] * spec.experts
    prev_s = 0
    for s in TIERS:
        tgt = targets[s]
        assert sum(tgt) == s * spec.topk, (name, s, sum(tgt))
        delta = [tgt[e] - prev[e] for e in range(spec.experts)]
        n_new = s - prev_s
        assert all(0 <= d <= n_new for d in delta), (name, s, "infeasible prefix delta")
        _greedy_fill(idx, w, prev_s, n_new, delta, spec.topk, seed + s)
        prev, prev_s = tgt, s
    # validate: no duplicate expert within a token row
    srt, _ = idx.sort(dim=1)
    assert not bool((srt[:, 1:] == srt[:, :-1]).any())
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / spec.route_file
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"topk_idx": idx, "topk_weights": w}, tmp)
    tmp.replace(path)
    print(f"route={path} sha256={file_sha256(path)}")
    return path


def verify(repo: Path, name: str, routes_dir: Path) -> None:
    spec = MODEL_SPECS[name]
    payload = torch.load(routes_dir / spec.route_file, map_location="cpu", weights_only=True)
    idx = payload["topk_idx"]
    csv_by = _csv_counts(repo)
    csv_name = CSV_NAME[name]
    for s in (16, 128, 1024, 8192, 16384):
        cnt = torch.bincount(idx[:s].reshape(-1).long(), minlength=spec.experts).tolist()
        if csv_name is not None:
            want = [csv_by[(csv_name, s)].get(e, 0) for e in range(spec.experts)]
            assert cnt == want, (name, s, "prefix counts differ from real ShareGPT CSV")
        t = _rank_totals(dict(enumerate(cnt)), spec.experts // 8)
        print(f"  {name} S={s}: rank_routes={t} max/min={max(t)/max(min(t),1):.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[6])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", default=",".join(MODEL_SPECS))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    for name in args.models.split(","):
        name = name.strip()
        if args.verify:
            verify(args.repo, name, args.out_dir)
        else:
            build_model(args.repo, name, args.out_dir)
            verify(args.repo, name, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
