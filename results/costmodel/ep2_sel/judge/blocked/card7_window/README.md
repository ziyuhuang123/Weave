# card-7 window attempt (BOARD 2026-12-08 02:20Z plan, stopped 02:40Z)

The 02:20Z plan proposed rank0=physical card 7 (the only card whose free memory
might clear the judge finite gate as rank0, which carries the peer keepalive 682 MiB).
Before burning any lease, the constants were pinned from a LIVE nvidia-smi snapshot of
another worker's running kimi EP2 job (worker 38960 MiB + orchestrator 718 + peer 682):
  C0 (rank0 card) = 40360 MiB = 39.414 GiB ; C1 (rank1 card) = 39678 MiB = 38.748 GiB.
  finite needs 1792 MiB -> rank0 threshold 42152 MiB, rank1 threshold 41470 MiB.
Cross-check vs measured OOM: card3(41474) pred 1.088 vs 1.07 ; card0(41602) pred 1.213 vs 1.19-1.20.
Card7 as rank0: 42106-40360 = 1746 MiB = 1.705 GiB < 1.75 -> SHORT 46 MiB, predicted FAIL.
No card pair passes without a judge-side one-liner. Per rule 1 (do not burn a lease on a
predicted failure), the read-only poller ran ~17 min (window=True count 0) and stopped.
gpu2.sh was NEVER invoked this round; no GPU lease taken. Scripts archived for reuse.
