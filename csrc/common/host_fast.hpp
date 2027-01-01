#pragma once

// Quiet-step host bookkeeping for the MegaMoE runtime selector.
//
// The Python selector (weave_moe/mega/periodic.py) spends most of its per-call
// time on bookkeeping that is identical on every "quiet" step: advancing the
// forward-step counter, detecting the forward boundary (a repeated call site),
// and re-serving the previously selected variant for the current token bin.
// This module mirrors that scalar bookkeeping in C++ so a quiet step costs one
// pybind call instead of the full Python path.
//
// Contract (decision equivalence):
//   * weave_hostfast_step returns a cached result id (>= 0) ONLY when the full
//     Python path would provably return the same Selection with no side effect
//     (no extract, no recompute, no collective, no side-stream wait, no warning,
//     no slot-purity change). Otherwise it returns -1 and the caller runs the
//     unchanged Python path.
//   * The mirror advances its own counters only on a returned (>= 0) fast step.
//     Before running the Python path after any fast steps, the caller pulls the
//     committed counters back (weave_hostfast_pull) so the two never diverge.
//   * After every Python-path call the caller pushes the authoritative state
//     (weave_hostfast_sync). The mirror is therefore a cache, never a source of
//     truth: a stale or missing entry only ever forces the slow path.
//
// Pure C++17 + pybind11 + STL: no CUDA, no torch, no internal names or paths.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace deep_gemm::host_fast {

namespace py = pybind11;

// Mirror of periodic._Site (only the scalars a quiet step reads).
struct SiteState {
    int64_t slot_idx = -1;
    bool vec_present = false;
    double vec_tokens = 0.0;
    int64_t vec_bin = -999999;
    int64_t sampled = -1;
    int64_t used = -1;
    int64_t sampled_local_tokens = -1;
    double last_tokens = -1.0;
    int64_t last_rid = -1;
    std::unordered_map<int64_t, int64_t> by_bin;  // token bin -> result id
    std::unordered_map<int64_t, int64_t> decode;  // decode bucket -> result id
};

// Mirror of periodic._Buf (only the scalars a quiet step reads).
struct BufState {
    bool enabled = false;
    int64_t lag = 1;
    int64_t E = 0, K = 0, cap = 0, W = 0;
    int64_t forwards = 0, calls = 0, step = -1;
    bool step_pending = false;
    int64_t known_sites = 0;
    int64_t extracted_step = -1, pending_step = -1;
    int64_t extracted_in_step = 0, flushed_for_step = -1;
    bool pipeline = false;
    bool side_inflight = false;
    int64_t pipe_gen = -1, slot_gen = -1;
    bool slots_pure = true;
    int64_t default_rid = -1;
    std::unordered_set<int64_t> seen;
    std::unordered_map<int64_t, SiteState> sites;
};

static std::unordered_map<int64_t, BufState> g_bufs;
static bool g_hint_warned = false;

// periodic._token_bin: quarter-octave bin, round-half-to-even like Python round().
static inline int64_t token_bin(double t) {
    const double v = 4.0 * std::log2(std::max(1.0, t));
    // nearbyint follows the caller's rounding mode. Python always rounds ties to even.
    // v >= 0, so truncation is floor irrespective of the rounding mode.
    const int64_t n = static_cast<int64_t>(v);
    const double f = v - static_cast<double>(n);
    const bool increment = f > 0.5 || (f == 0.5 && (n & 1) != 0);
    return n + static_cast<int64_t>(increment);
}

// periodic._token_bucket: fixed decode edges, same float order as Python.
static inline int64_t token_bucket(double g, int64_t E, int64_t K) {
    double expected = g * static_cast<double>(K) / static_cast<double>(std::max<int64_t>(1, E));
    const double edges[5] = {8.5, 16.5, 32.5, 64.5, 96.5};
    for (int i = 0; i < 5; ++i) {
        if (expected <= edges[i]) return i;
    }
    return 5;
}

static inline int64_t as_int(const py::handle& h) { return h.cast<int64_t>(); }
static inline bool as_bool(const py::handle& h) { return h.cast<bool>(); }
static inline double as_double(const py::handle& h) { return h.cast<double>(); }

// Push the authoritative Python state after a full-path call.
// buf tuple layout (23 fields):
//   0 lag, 1 E, 2 K, 3 cap, 4 W, 5 forwards, 6 calls, 7 step, 8 step_pending,
//   9 known_sites, 10 extracted_step, 11 pending_step, 12 extracted_in_step,
//   13 flushed_for_step, 14 pipeline, 15 side_inflight, 16 pipe_gen, 17 slot_gen,
//   18 slots_pure, 19 hint_warned, 20 default_rid, 21 enabled, 22 seen_ids(seq)
// site tuple layout (11 fields):
//   0 slot_idx, 1 vec_present, 2 vec_tokens, 3 vec_bin, 4 sampled, 5 used,
//   6 sampled_local_tokens, 7 last_tokens, 8 last_rid, 9 by_bin(seq of pairs),
//   10 decode(seq of pairs)
static void sync(int64_t buf_id, int64_t site_id, const py::tuple& buf, const py::tuple& site) {
    BufState& b = g_bufs[buf_id];
    b.lag = as_int(buf[0]);
    b.E = as_int(buf[1]);
    b.K = as_int(buf[2]);
    b.cap = as_int(buf[3]);
    b.W = as_int(buf[4]);
    b.forwards = as_int(buf[5]);
    b.calls = as_int(buf[6]);
    b.step = as_int(buf[7]);
    b.step_pending = as_bool(buf[8]);
    b.known_sites = as_int(buf[9]);
    b.extracted_step = as_int(buf[10]);
    b.pending_step = as_int(buf[11]);
    b.extracted_in_step = as_int(buf[12]);
    b.flushed_for_step = as_int(buf[13]);
    b.pipeline = as_bool(buf[14]);
    b.side_inflight = as_bool(buf[15]);
    b.pipe_gen = as_int(buf[16]);
    b.slot_gen = as_int(buf[17]);
    b.slots_pure = as_bool(buf[18]);
    g_hint_warned = as_bool(buf[19]);
    b.default_rid = as_int(buf[20]);
    b.enabled = as_bool(buf[21]);
    b.seen.clear();
    for (const auto& h : buf[22]) b.seen.insert(as_int(h));

    SiteState& st = b.sites[site_id];
    st.slot_idx = as_int(site[0]);
    st.vec_present = as_bool(site[1]);
    st.vec_tokens = as_double(site[2]);
    st.vec_bin = as_int(site[3]);
    st.sampled = as_int(site[4]);
    st.used = as_int(site[5]);
    st.sampled_local_tokens = as_int(site[6]);
    st.last_tokens = as_double(site[7]);
    st.last_rid = as_int(site[8]);
    st.by_bin.clear();
    for (const auto& pair : site[9]) {
        const py::tuple p = pair.cast<py::tuple>();
        st.by_bin[as_int(p[0])] = as_int(p[1]);
    }
    st.decode.clear();
    for (const auto& pair : site[10]) {
        const py::tuple p = pair.cast<py::tuple>();
        st.decode[as_int(p[0])] = as_int(p[1]);
    }
}

// Return the committed buffer counters so Python can restore its own state
// before running the full path (only the fields fast steps mutate).
static py::tuple pull(int64_t buf_id) {
    auto it = g_bufs.find(buf_id);
    if (it == g_bufs.end()) return py::tuple();
    const BufState& b = it->second;
    py::list seen;
    for (int64_t s : b.seen) seen.append(s);
    return py::make_tuple(b.forwards, b.calls, b.step, b.step_pending, b.known_sites, seen);
}

static void drop(int64_t buf_id) { g_bufs.erase(buf_id); }
static void reset() { g_bufs.clear(); g_hint_warned = false; }

// Mark an async post-kernel side-stream flush as waited-on so the post-extract
// quiet step stays on the C++ fast path instead of forcing a Python sync round-trip.
static void clear_side(int64_t buf_id) {
    auto bit = g_bufs.find(buf_id);
    if (bit != g_bufs.end()) bit->second.side_inflight = false;
}

// Lightweight post-record_sample state update: publishes ONLY the scalar
// sampling/pipeline fields mutated by PeriodicEngine.record_sample() without
// rebuilding seen_ids / by_bin / decode tuples from Python.
static void sync_record(int64_t buf_id, int64_t site_id,
                        int64_t extracted_step, int64_t pending_step,
                        int64_t extracted_in_step, int64_t flushed_for_step,
                        bool pipeline, bool side_inflight, int64_t pipe_gen,
                        int64_t sampled, int64_t sampled_local_tokens) {
    auto bit = g_bufs.find(buf_id);
    if (bit == g_bufs.end()) return;
    BufState& b = bit->second;
    b.extracted_step = extracted_step;
    b.pending_step = pending_step;
    b.extracted_in_step = extracted_in_step;
    b.flushed_for_step = flushed_for_step;
    b.pipeline = pipeline;
    b.side_inflight = side_inflight;
    b.pipe_gen = pipe_gen;
    auto sit = b.sites.find(site_id);
    if (sit != b.sites.end()) {
        sit->second.sampled = sampled;
        sit->second.sampled_local_tokens = sampled_local_tokens;
    }
}

// Lightweight post-select mirror update for extract and single-bin H3 recompute
// steps where st.decode is unchanged: avoids rebuilding full by_bin / decode
// tuples and unordered_maps in Python/C++ on every periodic cycle.
static void sync_scalars(int64_t buf_id, int64_t site_id,
                         int64_t forwards, int64_t calls, int64_t step,
                         bool step_pending, int64_t known_sites,
                         int64_t extracted_step, int64_t pending_step,
                         int64_t extracted_in_step, int64_t flushed_for_step,
                         bool pipeline, bool side_inflight,
                         int64_t pipe_gen, int64_t slot_gen, bool slots_pure,
                         bool hint_warned, const py::tuple& seen_ids,
                         bool vec_present, double vec_tokens, int64_t vec_bin,
                         int64_t sampled, int64_t used, int64_t sampled_local_tokens,
                         double last_tokens, int64_t last_rid,
                         bool clear_by_bin, bool set_bin,
                         int64_t bin_key, int64_t bin_rid) {
    auto bit = g_bufs.find(buf_id);
    if (bit == g_bufs.end()) return;
    BufState& b = bit->second;
    b.forwards = forwards;
    b.calls = calls;
    b.step = step;
    b.step_pending = step_pending;
    b.known_sites = known_sites;
    b.extracted_step = extracted_step;
    b.pending_step = pending_step;
    b.extracted_in_step = extracted_in_step;
    b.flushed_for_step = flushed_for_step;
    b.pipeline = pipeline;
    b.side_inflight = side_inflight;
    b.pipe_gen = pipe_gen;
    b.slot_gen = slot_gen;
    b.slots_pure = slots_pure;
    g_hint_warned = hint_warned;
    b.seen.clear();
    for (const auto& h : seen_ids) b.seen.insert(as_int(h));
    auto sit = b.sites.find(site_id);
    if (sit == b.sites.end()) return;
    SiteState& st = sit->second;
    st.vec_present = vec_present;
    st.vec_tokens = vec_tokens;
    st.vec_bin = vec_bin;
    st.sampled = sampled;
    st.used = used;
    st.sampled_local_tokens = sampled_local_tokens;
    st.last_tokens = last_tokens;
    st.last_rid = last_rid;
    if (clear_by_bin) st.by_bin.clear();
    if (set_bin) st.by_bin[bin_key] = bin_rid;
}

// One quiet-step decision. Returns a cached result id (>= 0) or -1 (full path).
static int64_t step(int64_t buf_id, int64_t site_id, int64_t num_tokens,
                    int64_t num_global_tokens, int64_t recompute_n, int64_t consume_lag) {
    auto bit = g_bufs.find(buf_id);
    if (bit == g_bufs.end()) return -1;
    BufState& b = bit->second;
    if (!b.enabled) return -1;
    auto sit = b.sites.find(site_id);
    if (sit == b.sites.end()) return -1;
    SiteState& st = sit->second;

    const bool is_decode = (num_global_tokens >= 0 && num_global_tokens <= 128);

    // Tentative forward-boundary bookkeeping (mirror of periodic.select).
    const bool boundary = (b.forwards == 0 || b.seen.count(site_id) > 0);
    int64_t forwards = b.forwards, calls = b.calls, step = b.step, known = b.known_sites;
    bool step_pending = b.step_pending;
    if (boundary) {
        // Mirror periodic.py: count active sites seen in the completed forward,
        // not cumulative lifetime sites, so one-off/warmup sites never stall flush_async.
        if (b.calls > 0) known = static_cast<int64_t>(b.seen.size());
        calls = 0;
        forwards += 1;
        step_pending = true;
    }
    if (step_pending && !is_decode) {
        step += 1;
        step_pending = false;
    }
    calls += 1;

    int64_t rid = -1;
    bool update_last = false;
    double req_tokens = 0.0;

    if (is_decode) {
        if (b.pipeline && b.side_inflight) return -1;
        const int64_t bucket = token_bucket(static_cast<double>(num_global_tokens), b.E, b.K);
        // hwmodel splits decode cache by (bucket, token_bin) packed into
        // 1000 + bucket*1024 + token_bin (disjoint from coarse bucket 0..5).
        const int64_t split_key =
            1000 + bucket * 1024 + token_bin(static_cast<double>(num_global_tokens));
        auto dit = st.decode.find(split_key);
        if (dit == st.decode.end()) dit = st.decode.find(bucket);
        if (dit == st.decode.end()) return -1;
        rid = dit->second;
    } else {
        if (b.lag <= 0 || recompute_n <= 0) return -1;  // lag=0 extracts every call
        const bool is_extract = (step == 0 || step % recompute_n == 0
                                 || b.extracted_step < 0 || b.pending_step == step);
        if (is_extract) return -1;
        const bool is_recompute = (st.used != st.sampled
                                   && (st.used < 0 || step - st.sampled >= consume_lag));
        if (is_recompute) return -1;
        if (b.pipeline && b.side_inflight) return -1;
        if (st.vec_present && b.pipeline) {
            // Mirror periodic.py (_slots_pure(b, ready=False)): quiet steps read
            // the cached buffer-wide purity flag without recomputing slot_gen
            // (recomputation happens only at the consume step where is_recompute
            // already returned -1 above). Checking slot_gen != pipe_gen here
            // falsely missed all CONSUME_LAG-1 quiet steps after every flush.
            if (!b.slots_pure) return -1;             // sample would be dropped
        }
        if (!g_hint_warned && num_global_tokens < 0 && b.W > 1 && st.vec_present
                && st.sampled_local_tokens > 0
                && std::abs(static_cast<double>(num_tokens - st.sampled_local_tokens))
                       > 0.2 * static_cast<double>(st.sampled_local_tokens)) {
            return -1;  // the one-time missing-hint warning would fire
        }
        if (!st.vec_present) {
            rid = b.default_rid;
        } else {
            req_tokens = (num_global_tokens < 0) ? st.vec_tokens
                                                 : static_cast<double>(num_global_tokens);
            if (req_tokens == st.last_tokens && st.last_rid >= 0) {
                rid = st.last_rid;
            } else {
                const int64_t key = token_bin(req_tokens);
                auto kit = st.by_bin.find(key);
                if (kit == st.by_bin.end()) return -1;
                rid = kit->second;
            }
            update_last = true;
        }
    }

    if (rid < 0) return -1;
    // Commit the tentative advance (a fast step is provably side-effect free).
    b.forwards = forwards;
    b.calls = calls;
    b.step = step;
    b.step_pending = step_pending;
    b.known_sites = known;
    if (boundary) {
        b.seen.clear();
    }
    b.seen.insert(site_id);
    if (update_last) {
        st.last_tokens = req_tokens;
        st.last_rid = rid;
    }
    return rid;
}

static void register_apis(py::module_& m) {
    m.def("weave_hostfast_sync", &sync, py::arg("buf_id"), py::arg("site_id"),
          py::arg("buf"), py::arg("site"));
    m.def("weave_hostfast_sync_record", &sync_record,
          py::arg("buf_id"), py::arg("site_id"),
          py::arg("extracted_step"), py::arg("pending_step"),
          py::arg("extracted_in_step"), py::arg("flushed_for_step"),
          py::arg("pipeline"), py::arg("side_inflight"), py::arg("pipe_gen"),
          py::arg("sampled"), py::arg("sampled_local_tokens"));
    m.def("weave_hostfast_sync_scalars", &sync_scalars,
          py::arg("buf_id"), py::arg("site_id"),
          py::arg("forwards"), py::arg("calls"), py::arg("step"),
          py::arg("step_pending"), py::arg("known_sites"),
          py::arg("extracted_step"), py::arg("pending_step"),
          py::arg("extracted_in_step"), py::arg("flushed_for_step"),
          py::arg("pipeline"), py::arg("side_inflight"),
          py::arg("pipe_gen"), py::arg("slot_gen"), py::arg("slots_pure"),
          py::arg("hint_warned"), py::arg("seen_ids"),
          py::arg("vec_present"), py::arg("vec_tokens"), py::arg("vec_bin"),
          py::arg("sampled"), py::arg("used"), py::arg("sampled_local_tokens"),
          py::arg("last_tokens"), py::arg("last_rid"),
          py::arg("clear_by_bin"), py::arg("set_bin"),
          py::arg("bin_key"), py::arg("bin_rid"));
    m.def("weave_hostfast_pull", &pull, py::arg("buf_id"));
    m.def("weave_hostfast_clear_side", &clear_side, py::arg("buf_id"));
    m.def("weave_hostfast_step", &step, py::arg("buf_id"), py::arg("site_id"),
          py::arg("num_tokens"), py::arg("num_global_tokens"),
          py::arg("recompute_n"), py::arg("consume_lag"));
    m.def("weave_hostfast_drop", &drop, py::arg("buf_id"));
    m.def("weave_hostfast_reset", &reset);
}

}  // namespace deep_gemm::host_fast
