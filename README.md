# plato-filter

> Digital signal processing filters for PLATO tile streams — moving average, Kalman, Savitzky-Golay, Butterworth, and more

## What This Does

plato-filter provides a comprehensive suite of DSP filters for cleaning noisy sensor data before further processing. It includes basic filters (moving average, exponential, median), advanced filters (Savitzky-Golay, Kalman, Butterworth low-pass), and utility filters (notch, DC removal, derivative, integration). There is no high-pass or band filter.

## The Key Idea

Raw sensor data is noisy. A temperature reading of 22.5°C might actually be 22.3, 22.8, 22.1, 22.6, 22.4 — the noise obscures the signal. Filters extract the signal by trading off time resolution for noise reduction. Moving average is the simplest: average the last N readings. Kalman is the classic choice: a recursive estimator that maintains a belief about the true state and updates it with each noisy measurement.

## Install

```bash
cargo add plato-filter
```

## Quick Start

```rust
use plato_filter::*;

let noisy = vec![22.1, 22.8, 22.3, 23.5, 22.0, 22.4, 22.6, 21.9, 22.2, 22.5];

// Simple moving average (window = 3)
let smoothed = moving_average_filter(&noisy, 3);

// Exponential smoothing (alpha = 0.3)
let exp = exponential_filter(&noisy, 0.3);

// Median filter (robust to outliers)
let med = median_filter(&noisy, 3);

// Butterworth low-pass: 2 Hz cutoff, 10 samples a second, order 4
let low = butterworth_lowpass(&noisy, 2.0, 10.0, 4).unwrap();

// A cutoff at or above half the sample rate is refused
assert!(butterworth_lowpass(&noisy, 5.0, 10.0, 4).is_err());
```

## API Reference

### Basic Filters

| Function | Description |
|---|---|
| `moving_average_filter(data, window)` | Simple unweighted average over sliding window |
| `exponential_filter(data, alpha)` | Weighted: newer values matter more. alpha ∈ (0,1). |
| `median_filter(data, window)` | Median of sliding window — robust to outliers |

### Advanced Filters

| Function | Description |
|---|---|
| `savgol_filter(data, window, poly_order)` | Polynomial fit over window — preserves peaks better than moving average |
| `kalman_simple(data, process_noise, measurement_noise)` | Recursive estimator for a slowly changing level in noise. |
| `butterworth_lowpass(data, cutoff, sample_rate, order)` | Zero-delay low-pass, run forwards and backwards; gain 0.5 at the cutoff |

### Utility Filters

| Function | Description |
|---|---|
| `remove_dc(data)` | Remove DC offset (mean subtraction) |
| `derivative(data, dt)` | First derivative (rate of change) |
| `integrate(data, dt)` | Running trapezoidal integral |

`notch_filter(data, freq, sample_rate, q)` removes one frequency.

`savgol_filter`, `butterworth_lowpass`, `notch_filter`, `derivative` and `integrate` return a `Result`.

| Type | Description |
|---|---|
| `FilterType` | `LowPass` / `HighPass` / `BandPass` / `BandStop` / `Notch` |
| `FilterConfig { filter_type, cutoff_freq, sample_rate, order }` | Filter configuration |
| `FilterResult { filtered, delay, group_delay }` | Filtered output with delay metadata |

## How It Works

**Kalman Filter**: Maintains estimate x and error P. Each step: predict (x = x, P = P + Q), then update with measurement (K = P/(P+R), x = x + K*(z-x), P = (1-K)*P). Q = process noise, R = measurement noise.

**Savitzky-Golay**: Fits a polynomial of degree `poly_order` to each window, then evaluates at the center point. Preserves peak shapes better than moving average.

**Butterworth**: Designs a maximally-flat frequency response filter. Higher order = sharper cutoff.

## Testing

`cargo test`. The Butterworth and notch responses are checked at several frequencies against their transfer functions, and Savitzky-Golay against a direct least-squares fit.

## Version history

- 0.2.0 (see crates.io): the Butterworth low-pass is correct and stable; bad settings return errors instead of panicking; licence is MIT.
- 0.1.0: first release. Its `butterworth_lowpass` was wrong: unstable at some cutoffs and about twice the requested cutoff at others.

## License

MIT
