from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union
import math

def grid_topk(num_experts: int, num_topk: int, world: int, active_per_rank: int, rows_per_expert: int):
    """Deterministic (S, K) top-k table: `active_per_rank` experts on every rank, each hit exactly
    `rows_per_expert` times; each token's K experts are distinct and spread over all ranks."""
    epr = num_experts // world
    assert 0 < active_per_rank <= epr
    order = [j * epr + i for i in range(active_per_rank) for j in range(world)]
    a = len(order)
    assert a >= num_topk, "need at least K active experts"
    slots = a * rows_per_expert
    assert slots % (num_topk * world) == 0, "rows/active choice does not give S % world == 0"
    s = slots // num_topk
    seq = [order[i % a] for i in range(slots)]
    topk = [seq[t * num_topk:(t + 1) * num_topk] for t in range(s)]
    for row in topk:
        assert len(set(row)) == num_topk
    return topk, s

def grid_topk_spread(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                     rows_per_expert: int, spread: int):
    """Like :func:`grid_topk`, but per-expert row counts alternate ``r +- spread`` within each rank.

    Covers the near-empty tail-block region real routing hits when ``BLOCK_M`` sits just below
    the mean rows/expert, purely synthetically, without calling any validation routing generator.
    Total rows and ``S`` are unchanged. Returns ``(topk rows as Python lists, S)``.
    """
    import heapq

    epr = num_experts // world
    assert 0 < active_per_rank <= epr
    order = [j * epr + i for i in range(active_per_rank) for j in range(world)]
    a = len(order)
    assert a >= num_topk, "need at least K active experts"
    r = int(rows_per_expert)
    delta = max(0, min(int(spread), r - 1))
    counts = []
    for pos in range(a):
        i = pos // world
        sign = 0 if (active_per_rank % 2 and i == active_per_rank - 1) else (1 if i % 2 == 0 else -1)
        counts.append(r + sign * delta)
    slots = sum(counts)
    assert slots == a * r and slots % (num_topk * world) == 0, "rows/active choice does not give S % world == 0"
    s = slots // num_topk

    heap = [(-c, e) for e, c in zip(order, counts) if c > 0]
    heapq.heapify(heap)
    topk = []
    for _ in range(s):
        row, used = [], []
        while len(row) < num_topk:
            assert heap, "ran out of expert slots"
            negc, e = heapq.heappop(heap)
            row.append(e)
            if negc + 1 < 0:
                used.append((negc + 1, e))
        topk.append(row)
        for item in used:
            heapq.heappush(heap, item)
    assert not heap, "expert slots left over"
    return topk, s

def grid_topk_comm(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                   tokens_per_rank: int, k_remote: int):
    """Calibration routing with controlled communication (`r_in = T*k_remote`, `u_in` controlled)."""
    epr = num_experts // world
    a, k, kr, t_r = int(active_per_rank), int(num_topk), int(k_remote), int(tokens_per_rank)
    assert 0 < a <= epr and 0 <= kr <= k and (world > 1 or kr == 0)
    assert k - kr <= a and (kr == 0 or -(-kr // max(1, world - 1)) <= a), "too few active experts"
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur_local = [0] * world
    cur_remote = [0] * world
    topk = []
    for src in range(world):
        others = [d for d in range(world) if d != src]
        for t in range(t_r):
            row = []
            for _ in range(k - kr):
                row.append(act[src][cur_local[src] % a])
                cur_local[src] += 1
            for i in range(kr):
                d = others[(t + i) % len(others)]
                row.append(act[d][cur_remote[d] % a])
                cur_remote[d] += 1
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r

def grid_topk_concentrated(num_experts: int, num_topk: int, world: int,
                           active_per_rank: int, tokens_per_rank: int):
    """Concentrated calibration routing: each token draws all K slots from 2 ranks."""
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    assert 0 < a <= epr
    if world == 1:
        return grid_topk_comm(num_experts, num_topk, world, a, t_r, 0)
    n0 = min(a, (k + 1) // 2)
    n1 = k - n0
    assert n1 <= a, "too few active experts for concentrated routing"
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur = [0] * world
    topk = []
    for src in range(world):
        for t in range(t_r):
            r0 = (src + 1 + (t % (world - 1))) % world
            r1 = (r0 + 1) % world
            if r1 == src and world > 2:
                r1 = (r0 + 2) % world
            row = [act[r0][(cur[r0] + i) % a] for i in range(n0)]
            cur[r0] += n0
            row.extend(act[r1][(cur[r1] + i) % a] for i in range(n1))
            cur[r1] += n1
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r

def grid_topk_skew(num_experts: int, num_topk: int, world: int,
                   active_per_rank: int, tokens_per_rank: int, hot_pct: int):
    """Synthetic hotspot calibration routing: every local expert stays active, but
    `hot_pct` percent of the tokens also hit local expert 0 of their destination rank.

    The grid / comm / concentrated designs all give every active expert the same row
    count, so `hot_rows == rows / experts` on every calibration point and the `hot`
    coefficient is only ever identified in that degenerate regime.  This design keeps
    `experts`, `rows` and `k_tiles` in the same range while pushing `hot_rows` far above
    the mean, which is what separates the variants on skewed traffic.  It is constructed
    arithmetically, not drawn from any validation routing generator.
    """
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    assert 1 < a <= epr, "skew routing needs at least two active experts per rank"
    assert 0 < hot_pct < 100
    assert k < a, "too few active experts for skew routing"
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur = [0] * world
    topk = []
    for src in range(world):
        for t in range(t_r):
            dst = (src + 1 + (t % max(1, world - 1))) % world if world > 1 else 0
            hot = (t * hot_pct) % 100 < hot_pct
            pool = act[dst]
            row = [pool[0]] if hot else []
            need = k - len(row)
            # Cold slots cycle over experts 1..a-1 so the hot expert keeps its lead.
            row.extend(pool[1 + ((cur[dst] + i) % (a - 1))] for i in range(need))
            cur[dst] += need
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r

def grid_topk_hotrank(num_experts: int, num_topk: int, world: int,
                      active_per_rank: int, tokens_per_rank: int,
                      k_hot: int, hot_rank: int = 0):
    """Synthetic rank-imbalance calibration routing: every token sends exactly ``k_hot`` of its K slots
    to ``hot_rank`` and the rest round-robin over the other ranks, so the hot rank carries
    ``k_hot * world / K`` times the mean row count while every token's K experts stay distinct.

    Constructed directly, never drawn from any validation routing generator. Returns ``(topk rows, S)``.
    """
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    kh = int(k_hot)
    assert 0 < a <= epr and 0 < kh <= min(k, a), "hot-rank slots must fit the active experts"
    if world == 1:
        return grid_topk_comm(num_experts, num_topk, world, a, t_r, 0)
    assert -(-(k - kh) // (world - 1)) <= a, "too few active experts off the hot rank"
    assert 0 <= int(hot_rank) < world
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur = [0] * world
    others = [d for d in range(world) if d != int(hot_rank)]
    topk = []
    for _src in range(world):
        for t in range(t_r):
            row = [act[hot_rank][(cur[hot_rank] + i) % a] for i in range(kh)]
            cur[hot_rank] += kh
            for i in range(k - kh):
                d = others[(t + i) % len(others)]
                row.append(act[d][cur[d] % a])
                cur[d] += 1
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r

def _apportion(total: int, shares: Sequence[float]) -> List[int]:
    """Largest-remainder apportionment of `total` slots over `shares` (which sum to 1)."""
    raw = [float(total) * float(x) for x in shares]
    out = [int(math.floor(x)) for x in raw]
    left = int(total) - sum(out)
    for i in sorted(range(len(out)), key=lambda j: (-(raw[j] - out[j]), j))[:max(0, left)]:
        out[i] += 1
    return out

def grid_topk_imbalanced(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                         tokens_per_rank: int,
                         rank_shares: Optional[Union[Sequence[float], int]] = None,
                         hot_expert_share: float = 0.0, *,
                         hot_slots: Optional[int] = None,
                         hot_rank: int = 0):
    """Synthetic imbalanced calibration routing -- built without any natural routing generator.

    Supports two parameterizations:
      - ``rank_shares`` (sequence of floats summing to 1) + optional ``hot_expert_share``:
        largest-remainder quotas via a deterministic max-remaining heap.
      - ``hot_slots`` (int, passed as keyword or 6th positional arg) + optional ``hot_rank``:
        each token sends ``hot_slots`` of its K slots to ``hot_rank`` and the rest round-robin.
    Returns ``(topk rows, S)``.
    """
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    if hot_slots is not None or isinstance(rank_shares, int):
        hs = int(rank_shares if isinstance(rank_shares, int) else hot_slots)
        hr = int(hot_expert_share if isinstance(rank_shares, int) and isinstance(hot_expert_share, int) else hot_rank)
        assert 0 < a <= epr and 0 < hs <= k and 0 <= hr < world
        assert hs <= a, "too few active experts on the hot rank"
        if world == 1:
            return grid_topk_comm(num_experts, num_topk, world, a, t_r, 0)
        act = [[j * epr + i for i in range(a)] for j in range(world)]
        others = [d for d in range(world) if d != hr]
        cur = [0] * world
        topk = []
        for _src in range(world):
            for t in range(t_r):
                row = [act[hr][(cur[hr] + i) % a] for i in range(hs)]
                cur[hr] += hs
                for i in range(k - hs):
                    d = others[(t + i) % len(others)]
                    row.append(act[d][cur[d] % a])
                    cur[d] += 1
                assert len(set(row)) == k, "duplicate expert in a row"
                topk.append(row)
        return topk, world * t_r

    import heapq
    assert 0 < a <= epr and a * world >= k and t_r > 0
    s = world * t_r
    shares = [1.0 / world] * world if rank_shares is None else [float(x) for x in rank_shares]
    assert len(shares) == world and min(shares) >= 0.0 and abs(sum(shares) - 1.0) < 1e-6
    rq = _apportion(s * k, shares)
    quota: List[int] = []
    for j in range(world):
        if a == 1:
            quota.append(rq[j])
            continue
        hot = max(0, min(rq[j], int(round(rq[j] * float(hot_expert_share)))))
        quota.append(hot)
        quota.extend(_apportion(rq[j] - hot, [1.0 / (a - 1)] * (a - 1)))
    heap = [(-q, e) for e, q in enumerate(quota)]
    heapq.heapify(heap)
    topk = []
    for _ in range(s):
        row, back = [], []
        for _ in range(k):
            neg, e = heapq.heappop(heap)
            row.append((e // a) * epr + (e % a))
            back.append((neg + 1, e))
        for item in back:
            heapq.heappush(heap, item)
        topk.append(row)
    return topk, s

def grid_topk_k_hot(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                    tokens_per_rank: int, hot_experts: int, hot_share: float, *,
                    hot_rank_share: Optional[float] = None,
                    hot_rank: int = 0) -> Tuple[List[List[int]], int]:
    """Purely synthetic ``k``-hot-of-``m`` calibration routing (never calls ``workload.make_routing``).

    Activates ``m = active_per_rank`` experts on every rank, concentrating ``hot_share`` of each
    rank's routed rows onto ``k = hot_experts`` hot experts and spreading the remaining
    ``1 - hot_share`` evenly over the ``m - k`` cold experts.  Optionally concentrates
    ``hot_rank_share`` of all global ``S * K`` slots onto ``hot_rank`` to exercise rank imbalance
    and within-rank expert concentration simultaneously.

    Every expert quota is bounded by ``S = world * tokens_per_rank``, guaranteeing via deterministic
    max-remaining heap apportionment that every token receives ``K`` distinct experts.
    Returns ``(topk rows, S)``.
    """
    import heapq

    epr = num_experts // world
    m = int(active_per_rank)
    K = int(num_topk)
    t_r = int(tokens_per_rank)
    k_hot = int(hot_experts)
    hs_exp = float(hot_share)
    assert 0 < m <= epr and m * world >= K and t_r > 0
    assert 1 <= k_hot <= m, f"hot_experts={k_hot} must be in [1, {m}]"
    assert 0.0 <= hs_exp <= 1.0, f"hot_share={hs_exp} must be in [0, 1]"
    assert 0 <= int(hot_rank) < world

    s = world * t_r
    total_slots = s * K
    if hot_rank_share is None or world == 1:
        rank_shares = [1.0 / world] * world
    else:
        hrs = float(hot_rank_share)
        assert 0.0 < hrs < 1.0, f"hot_rank_share={hrs} must be in (0, 1)"
        # Cap hot_rank quota at m * s so every expert stays <= s (feasible K-distinct assignment).
        max_hrs = min(0.95, (m * s) / float(total_slots))
        hrs = min(hrs, max_hrs)
        other = (1.0 - hrs) / (world - 1)
        rank_shares = [hrs if j == int(hot_rank) else other for j in range(world)]

    rq = _apportion(total_slots, rank_shares)
    # Enforce per-rank feasibility: rq[j] <= m * s (redistribute overflow if any).
    overflow = 0
    for j in range(world):
        if rq[j] > m * s:
            overflow += rq[j] - m * s
            rq[j] = m * s
    for j in range(world):
        if overflow <= 0:
            break
        room = m * s - rq[j]
        add = min(room, overflow)
        rq[j] += add
        overflow -= add
    assert overflow == 0 and sum(rq) == total_slots

    quota: List[int] = []
    for j in range(world):
        q_rank = rq[j]
        if k_hot == m or q_rank == 0:
            q_local = _apportion(q_rank, [1.0 / m] * m)
        else:
            n_cold = m - k_hot
            # Keep every cold expert active (>= 1 row) whenever q_rank >= m.
            min_cold_total = n_cold if q_rank >= m else 0
            # Each hot expert can receive at most s rows (distinct-per-token feasibility) and
            # enough budget must remain so cold experts don't exceed s each either.
            max_hot_total = min(k_hot * s, q_rank - min_cold_total)
            min_hot_total = max(0, q_rank - n_cold * s)
            want_hot = int(round(q_rank * hs_exp))
            hot_total = max(min_hot_total, min(max_hot_total, want_hot))
            cold_total = q_rank - hot_total
            q_hot = _apportion(hot_total, [1.0 / k_hot] * k_hot)
            q_cold = _apportion(cold_total, [1.0 / n_cold] * n_cold)
            q_local = q_hot + q_cold
        assert max(q_local, default=0) <= s, f"infeasible expert quota {max(q_local)} > S={s}"
        quota.extend(q_local)

    heap = [(-q, e) for e, q in enumerate(quota) if q > 0]
    heapq.heapify(heap)
    topk: List[List[int]] = []
    for _ in range(s):
        row, back = [], []
        for _ in range(K):
            neg, e = heapq.heappop(heap)
            row.append((e // m) * epr + (e % m))
            if neg + 1 < 0:
                back.append((neg + 1, e))
        for item in back:
            heapq.heappush(heap, item)
        topk.append(row)
    return topk, s
