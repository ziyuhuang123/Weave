"""CPU contracts for the acceptance harness's shared-card memory discipline.

On a card shared with a resident service only ~42 GB is free, and five co-resident arms each
holding a symmetric buffer (a driver allocation, outside the caching allocator) do not fit for
the largest shape.  Two rules keep the peak inside that budget:

  * setup releases every bf16 source and pre-transform quantized tensor BEFORE asking the driver
    for the symmetric buffer;
  * ``--park-arms`` keeps exactly one arm's buffer resident, switching by park/unpark rather than
    by re-running setup (weights stay, so the cross-arm checksum and the timing are unchanged).

Pure Python: the pool's wire protocol is replaced by a recorder, no GPU / torch needed.
"""
import importlib.util
import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location(
    "rt_accept_harness", REPO / "tests" / "bench_rt_accept_200step.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)


def _pools(names, park):
    state = {"resident": None} if park else None
    pools = {}
    for n in names:
        p = object.__new__(H.ArmPool)
        p.arm = n
        p.park_state = state
        p.park_peers = []
        p.sent = []
        p._raw_call = lambda payload, _p=p: (_p.sent.append(dict(payload)), {"ok": True})[1]
        pools[n] = p
    for n, p in pools.items():
        p.park_peers = [q for m, q in pools.items() if m != n]
    return pools, state


def test_park_keeps_one_buffer_resident():
    pools, state = _pools(["official", "compiled_default", "runtime_auto"], park=True)
    for n, p in pools.items():
        p.call({"op": "setup", "model": "m"})
        assert state["resident"] == n
        # every peer was parked before this arm allocated its own buffer
        for q in pools.values():
            if q is not p:
                assert {"op": "park"} in q.sent
    assert state["resident"] == "runtime_auto"

    pools["official"].call({"op": "run_sequence", "fresh_buf": True})
    assert state["resident"] == "official"
    assert {"op": "unpark"} in pools["official"].sent
    assert {"op": "park"} in pools["runtime_auto"].sent

    # a second call on the already-resident arm must not re-allocate the buffer
    n_unpark = sum(1 for s in pools["official"].sent if s["op"] == "unpark")
    pools["official"].call({"op": "run_sequence", "fresh_buf": True})
    assert sum(1 for s in pools["official"].sent if s["op"] == "unpark") == n_unpark

    pools["official"].call({"op": "clear"})
    assert state["resident"] is None
    pools["compiled_default"].call({"op": "run_sequence"})
    assert state["resident"] == "compiled_default"


def test_no_park_group_sends_nothing_extra():
    pools, state = _pools(["official", "explicit"], park=False)
    assert state is None
    pools["official"].call({"op": "run_sequence"})
    assert pools["official"].sent == [{"op": "run_sequence"}]
    assert pools["explicit"].sent == []


def test_setup_frees_temporaries_before_the_driver_allocation():
    src = inspect.getsource(H._worker_rank_main)
    setup = src[src.index('if op == "setup":'):src.index('if op == "run_sequence":')]
    alloc = setup.index("_alloc_fresh_buf()")
    for name in ("del x_bf16", "del w1_q, w2_q, w1_sf_raw, w2_sf_raw"):
        assert name in setup, name
        assert setup.index(name) < alloc, f"{name} must precede the buffer allocation"
    # the expert tables are drawn and quantized one expert at a time, so the full bf16 source
    # never resides on the GPU; x is drawn, quantized and released before the tables.
    assert setup.count("_gen_quant_w_mxfp4(") == 2
    assert setup.index("x_bf16 = torch.randn") < setup.index("del x_bf16") < setup.index("_gen_quant_w_mxfp4(")
    gen = inspect.getsource(H._gen_quant_w_mxfp4)
    assert "del wb" in gen and "torch.randn((n, k)" in gen
    # the pre-transform quantized copies are released before the driver buffer allocation
    assert setup.index("del w1_q, w2_q, w1_sf_raw, w2_sf_raw") < alloc


def test_park_ops_exist_in_the_worker():
    src = inspect.getsource(H._worker_rank_main)
    assert 'if op == "park":' in src
    assert 'if op == "unpark":' in src
    assert 'state["buf"] = None' in src


if __name__ == "__main__":
    for fn in [test_park_keeps_one_buffer_resident, test_no_park_group_sends_nothing_extra,
               test_setup_frees_temporaries_before_the_driver_allocation,
               test_park_ops_exist_in_the_worker]:
        fn()
        print("PASS", fn.__name__)
