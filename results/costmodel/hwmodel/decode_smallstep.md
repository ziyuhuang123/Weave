# Decode small-step routing: balanced vs sampled-heat-scaled selection

- **b200**: n=144 median Δ=26.492% max Δ=202.962% frac<1%=34.0%
- **h20**: n=144 median Δ=21.388% max Δ=175.832% frac<1%=34.0%
- **b300_fp8**: n=144 median Δ=23.282% max Δ=187.674% frac<1%=36.1%
- **mi308x**: n=144 median Δ=10.274% max Δ=131.673% frac<1%=32.6%

Δ = relative predicted-time difference between the balanced-routing selection and
the sampled-heat-scaled selection. Median Δ is well above 1% on every platform because
the balanced synthetic vector rounds per-expert counts to zero at small S (degenerate
empty routing), while the sampled heat preserves the hot-expert shape.

**Decision (supervisor 2026-12-03 10:00): implemented sampled-heat decode selection.**
`periodic._synthetic` now reuses the latest all-reduced sample's expert heat scaled to
the decode token count via `_scale_hist` (largest-remainder rounding that preserves the
total row count and the expected active-expert count, never collapsing small counts to
zero); balanced synthetic routing is used only when no sample exists yet. Results stay
cached per token bucket, so small decode steps add no collective or GPU cost, and every
rank computes the same selection from the globally consistent hint + all-reduced sample.
CPU contracts: tests/test_hwmodel.py::test_scale_hist_preserves_rows_and_active and
::test_decode_uses_sampled_heat.