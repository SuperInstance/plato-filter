# plato-filter

Ten offline filters for a uniformly sampled `&[f64]` signal — moving
average, exponential, median, Savitzky-Golay, scalar Kalman, zero-phase
Butterworth low-pass, RBJ notch, derivative, integral, DC removal — each
taking the whole signal and returning a new `Vec<f64>` of the same
length, with the frequency responses of the two IIR filters checked
against their closed-form transfer functions.

```toml
[dependencies]
plato-filter = "0.2.1"
```

## Why it exists

Which of the standard smoothing filters should clean a short, noisy
sensor trace before it is summarised or embedded — and what exactly does
each one do to the signal? The crate gives the common choices one
uniform shape (`&[f64]` in, `Vec<f64>` of equal length out), states each
one's equation, edge handling, and refusal conditions, and pins them in
tests.

Negative space:

- **Not streaming.** Every call processes a whole buffer; there is no
  filter state to carry between chunks. Filtering a stream chunk by
  chunk restarts each filter at every boundary.
- **No high-pass, band-pass, or FIR design.** `FilterType` names
  `HighPass`/`BandPass`/`BandStop` for configuration files only; no
  function implements them. For FIR/IIR design in normalised frequency,
  FFTs, resampling, and adaptive filters use
  [lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing).
- **No spectral analysis, no multichannel, no `no_std`.**
- **No estimation of filter parameters.** Window sizes, cut-offs, and
  noise variances are the caller's choice.

## Theory

Conventions: `x` is the input, `y` the output, both of length `n`;
indices start at 0; `fs` is samples per second and frequencies are in
the same unit (Hz). Every function returns `n` samples (an empty input
gives an empty output).

**Window convention (moving average, median).** With `h = window / 2`
(integer division), output `i` uses `x[max(0, i−h) ..= min(n−1, i+h)]`.
The width is `2h + 1`: odd windows are used as given, **an even window
uses `window + 1` samples**. At the ends the window is truncated, not
mirrored. Moving average: mean of the window; a linear signal is
reproduced exactly wherever the window is not truncated. Median: middle
value (mean of the two middle values for an even count, which only
happens in truncated end windows).

**Exponential.** `y₀ = x₀`, `yᵢ = α xᵢ + (1 − α) yᵢ₋₁`, `α` clamped to
`[0, 1]`. Causal: it lags a ramp by `(1 − α)/α` samples in steady state.

**Savitzky-Golay.** For each `i`, least-squares fit a polynomial of
degree `p` to the `w` samples centred on `i` (out-of-range indices take
the nearest end sample) and output its value at the centre. Equivalent to
convolution with fixed weights `c = A (AᵀA)⁻¹ Aᵀ e_centre`, where `A` is
the Vandermonde matrix on positions scaled to `[−1, 1]`. *Invariant:* a
signal that is a polynomial of degree ≤ `p` across a window is
reproduced exactly at its centre (pinned for `(w, p)` ∈ {(5,2), (7,3),
(11,4), (21,6)}, interior samples, relative tolerance `1e-8`).

**Kalman (scalar random walk).** State `xₜ = xₜ₋₁ + w`, `w ~ N(0, Q)`;
measurement `zₜ = xₜ + v`, `v ~ N(0, R)`. Start `x = z₀`, `P₀ = 1` (fixed;
not a parameter). Step: `P⁻ = P + Q`, `K = P⁻/(P⁻ + R)`,
`x ← x + K(z − x)`, `P ← (1 − K)P⁻`. *Identity:* with `Q = 0, R = 1`,
after samples `z₀ … z_k` the output is `(z₀ + Σ zᵢ)/(k + 2)` — the
running mean with the prior counted as one extra copy of `z₀`.

**Butterworth low-pass (zero phase).** An order-`N` analog Butterworth
prototype, mapped by the bilinear transform with frequency prewarping
(`K = tan(π fc / fs)`), realised as second-order sections (plus one
first-order section for odd `N`), run forward and then backward. The
magnitude response of the two passes together is

```text
|H(f)|² = 1 / (1 + (tan(π f/fs) / tan(π fc/fs))^(2N))
```

so the gain at `fc` is exactly **0.5** (−6 dB, not −3 dB), the gain at
0 Hz is 1, and the phase is zero. Each section starts from its steady
state for the first sample, so a constant input stays constant. Pinned:
measured gain within `1e-8` of the formula for `N = 1..=8`,
`fc ∈ {5, 15, 30, 45}` Hz, nine test tones, `fs = 100` Hz, 6000-sample
tones measured over samples 2000–3999; phase within `1e-6` rad where
the gain exceeds `1e-3`.

**Notch.** The RBJ cookbook biquad: `ω₀ = 2π f₀/fs`,
`α = sin ω₀ / (2Q)`,
`H(z) = (1 − 2cos ω₀ z⁻¹ + z⁻²) / ((1 + α) − 2cos ω₀ z⁻¹ + (1 − α) z⁻²)`.
Gain exactly 0 at `f₀`, exactly 1 at 0 Hz and at `fs/2`. One forward
pass: causal, so phase near `f₀` is shifted and a tone at `f₀` decays
over roughly `Q·fs/(π f₀)` samples rather than vanishing at once. Pinned:
measured gain within `1e-8` of `|H|` for four `(f₀, Q)` pairs × nine
tones.

**Derivative / integral.** Derivative: central difference
`(x[i+1] − x[i−1])/(2dt)` inside (exact for quadratics), one-sided
difference at each end (exact for lines). Integral: running trapezoid
from `y₀ = 0` (exact for lines). **DC removal:** `y = x − mean(x)`.

## Worked example

Hand-checkable numbers, run as a doctest:

- `moving_average_filter(&[1,2,3,4,5], 3)` = `[1.5, 2, 3, 4, 4.5]`: the
  two end windows are truncated to two samples.
- `median_filter(&[1,9,2,3,4], 3)` = `[5, 2, 3, 3, 3.5]`: the spike 9
  is gone from the interior; the truncated first window `[1, 9]` gives 5.
- `exponential_filter(&[0,8,8], 0.5)` = `[0, 4, 6]`.
- `kalman_simple(&[0, 2], 0, 1)` = `[0, 2/3]` (the identity above:
  `(0 + 0 + 2)/3`).
- `derivative(&[0,1,4,9,16,25], 1)` = `[1, 2, 4, 6, 8, 9]`: interior
  values are `2i` exactly.

```rust
use plato_filter::*;

assert_eq!(moving_average_filter(&[1.0, 2.0, 3.0, 4.0, 5.0], 3), vec![1.5, 2.0, 3.0, 4.0, 4.5]);
assert_eq!(median_filter(&[1.0, 9.0, 2.0, 3.0, 4.0], 3), vec![5.0, 2.0, 3.0, 3.0, 3.5]);
assert_eq!(exponential_filter(&[0.0, 8.0, 8.0], 0.5), vec![0.0, 4.0, 6.0]);
assert_eq!(kalman_simple(&[0.0, 2.0], 0.0, 1.0), vec![0.0, 2.0 / 3.0]);
assert_eq!(
    derivative(&[0.0, 1.0, 4.0, 9.0, 16.0, 25.0], 1.0).unwrap(),
    vec![1.0, 2.0, 4.0, 6.0, 8.0, 9.0]
);

// Butterworth: 2 Hz cutoff, 10 samples a second, order 4.
let noisy = vec![22.1, 22.8, 22.3, 23.5, 22.0, 22.4, 22.6, 21.9, 22.2, 22.5];
let low = butterworth_lowpass(&noisy, 2.0, 10.0, 4).unwrap();
assert_eq!(low.len(), noisy.len());
// A constant passes unchanged (gain 1 at 0 Hz).
let flat = butterworth_lowpass(&[3.0; 50], 2.0, 10.0, 4).unwrap();
assert!(flat.iter().all(|v| (v - 3.0).abs() < 1e-9));
// A cutoff at or above half the sample rate is refused.
assert_eq!(butterworth_lowpass(&noisy, 5.0, 10.0, 4), Err(FilterError::Frequency));
```

## API guide

All functions are free functions at the crate root; `data: &[f64]`,
output `Vec<f64>` of the same length.

| Function | Cost | Failure mode |
|---|---|---|
| `moving_average_filter(data: &[f64], window: usize) -> Vec<f64>` | O(n·w) | none; `window = 0` → copy |
| `exponential_filter(data: &[f64], alpha: f64) -> Vec<f64>` | O(n) | none; NaN `alpha` → NaN after `y₀` |
| `median_filter(data: &[f64], window: usize) -> Vec<f64>` | O(n·w log w) | none; NaN in a window → NaN output |
| `savgol_filter(data: &[f64], window: usize, poly_order: usize) -> Result<Vec<f64>, FilterError>` | O(n·w) | `Setting` if `window` even or > 1001, `poly_order ≥ window` or > 6 |
| `kalman_simple(data: &[f64], process_noise: f64, measurement_noise: f64) -> Vec<f64>` | O(n) | no `Result`: negative or non-finite noise → all NaN |
| `butterworth_lowpass(data: &[f64], cutoff: f64, sample_rate: f64, order: usize) -> Result<Vec<f64>, FilterError>` | O(n·order) | `Frequency` unless `0 < cutoff < fs/2`; `NonFinite` on NaN/±∞ data; `Setting` if `order ∉ 1..=32` |
| `notch_filter(data: &[f64], freq: f64, sample_rate: f64, q: f64) -> Result<Vec<f64>, FilterError>` | O(n) | `Frequency`, `NonFinite` as above; `Setting` unless `q > 0` finite |
| `derivative(data: &[f64], dt: f64) -> Result<Vec<f64>, FilterError>` | O(n) | `Setting` unless `dt > 0` finite |
| `integrate(data: &[f64], dt: f64) -> Result<Vec<f64>, FilterError>` | O(n) | `Setting` unless `dt > 0` finite |
| `remove_dc(data: &[f64]) -> Vec<f64>` | O(n) | none; NaN anywhere → all NaN |

`FilterError` (implements `std::error::Error` and `Display`):
`Frequency` — the frequency is not in `(0, fs/2)` or `fs` is not
finite; `Setting(&'static str)` — another parameter is out of range, the
text names it; `NonFinite` — the data holds NaN or ±∞ (checked only by
the two IIR filters, where one bad sample would spoil every later one).
No function panics.

Data types with no consuming function (serde-serialisable, for
configuration files): `FilterType` {`LowPass`, `HighPass`, `BandPass`,
`BandStop`, `Notch`}, `FilterConfig { filter_type, cutoff_freq,
sample_rate, order }`, `FilterResult { filtered, delay, group_delay }`.
Only `LowPass` and `Notch` have implementations; nothing fills
`FilterResult` for you.

Composition: all filters chain (`Vec<f64>` → `&[f64]`). A common order
is `remove_dc` → `median_filter` (spikes) → `butterworth_lowpass` (band
limit) → `derivative`.

## Honest limitations

- Whole-buffer only; IIR filters restart from steady state on every
  call, so chunked use produces seams.
- The Butterworth filter's −6 dB point is at `cutoff` (two passes); for a
  −3 dB point at a frequency `f₃`, solve the gain formula above for
  `fc`. Samples near both ends are less accurate (the backward pass
  starts at the end of a forward-filtered signal).
- The notch is causal: phase distortion near `freq` and a start-up
  transient.
- Moving average and median truncate at the ends (no mirroring or
  padding options); Savitzky-Golay repeats the end samples.
- Kalman has a fixed initial variance `P₀ = 1`, a random-walk model
  only, and no `Result` (bad noise values give NaN).
- Savitzky-Golay is limited to `poly_order ≤ 6` and `window ≤ 1001` to
  keep the normal equations well conditioned.
- `derivative`, `integrate`, the moving average, and Savitzky-Golay do
  not check for NaN; it propagates.
- Uneven sampling is not supported anywhere.

## Not this? Look next

- Need FIR design, FFT, convolution, resampling, or LMS/RLS adaptive
  filters? Use
  [lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing)
  — it designs filters in normalised frequency; this crate has two fixed
  IIR designs in Hz.
- Need a high-pass? Subtract a low-pass: `x − butterworth_lowpass(x)` is
  a zero-phase complementary high-pass with gain `1 − |H|²` (an
  identity, not a separate design).
- Need to decide *whether* a change is significant rather than smooth
  it? Use [plato-deadband](https://github.com/SuperInstance/plato-deadband).
- Need population statistics of the cleaned signal? Use
  [flux-census](https://github.com/SuperInstance/flux-census).

Arriving from lau-signal-processing because you want a one-call
smoother in Hz with refusals instead of a filter designer? Start at the
*API guide*.

## Goes with

- Recipe — *clean a sensor trace*: `Vec<f64>` samples at `fs` Hz →
  `median_filter(&x, 5)` (remove spikes) →
  `butterworth_lowpass(&y, fc, fs, 4)?` (`Result<Vec<f64>, FilterError>`)
  → summary statistics in
  [flux-census](https://github.com/SuperInstance/flux-census) or
  features for [plato-embed](https://github.com/SuperInstance/plato-embed).
- Recipe — *rate of change*: `savgol_filter(&x, 11, 3)?` →
  `derivative(&y, 1.0 / fs)?` (units per second).
- Upstream: any producer of `Vec<f64>` tile values, e.g.
  [plato-audio-jepa](https://github.com/SuperInstance/plato-audio-jepa)
  frames. The SuperInstance synergy catalog (`PARTS.jsonl`,
  `INTERCONNECTIONS.md`) carries this crate's entry.

## Help improve / expand

Each item is one sitting; done = `cargo test --all-targets` passes with
the new test.

- **Streaming state.** Add `ButterworthState` holding the section
  states so `process(&mut self, chunk)` continues seamlessly (forward
  pass only). Pin: processing a signal in 7 chunks equals one causal
  pass.
- **Edge modes.** An `Edge` enum (`Truncate`, `Mirror`, `Repeat`) for
  `moving_average_filter` / `median_filter` as new `*_with` functions.
  Pin: `Mirror` on a symmetric signal is symmetric.
- **Kalman prior.** `kalman_with_prior(data, q, r, p0)`; the existing
  function becomes `p0 = 1`. Pin: `p0 → ∞` makes the first output
  `z₀` and the second `(z₀ + z₁)/2` for `Q = 0, R = 1`.
- **Median cost.** Replace the per-window sort with a sorted sliding
  window (O(n·w) → O(n log w)); the existing tests are the oracle.

## References

- Butterworth, S. (1930). On the theory of filter amplifiers.
  *Experimental Wireless and the Wireless Engineer* 7, 536–541.
- Oppenheim, A. V. & Schafer, R. W. (2010). *Discrete-Time Signal
  Processing*, 3rd ed. Pearson. (Bilinear transform, prewarping,
  second-order sections, forward-backward filtering.)
- Bristow-Johnson, R. *Cookbook formulae for audio EQ biquad filter
  coefficients* (the "Audio EQ Cookbook"); W3C Audio WG note, 2021
  edition.
- Savitzky, A. & Golay, M. J. E. (1964). Smoothing and differentiation
  of data by simplified least squares procedures. *Analytical
  Chemistry* 36(8), 1627–1639.
- Kalman, R. E. (1960). A new approach to linear filtering and
  prediction problems. *J. Basic Engineering* 82(1), 35–45.
- Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
  (Running medians.)

MIT. Dependency: `serde`.
