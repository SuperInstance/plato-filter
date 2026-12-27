//! Offline digital filters for uniformly sampled `&[f64]` signals.
//!
//! Moving average, exponential, median, Savitzky-Golay, scalar Kalman,
//! zero-phase Butterworth low-pass, RBJ notch, finite-difference
//! derivative, trapezoidal integral, and DC removal. Every function takes
//! the whole signal and returns a new `Vec<f64>` of the same length; there
//! is no streaming state, no high-pass, and no band-pass filter.
//!
//! The README below is the crate's textbook chapter; its examples run as
//! doctests.
#![warn(missing_docs)]

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

/// Filter type names for serialised configuration.
///
/// A plain data type: no function in this crate reads it. Only `LowPass`
/// ([`butterworth_lowpass`]) and `Notch` ([`notch_filter`]) correspond to
/// an implementation; the other variants exist so a configuration file
/// can name them, and a caller dispatching on them must refuse them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterType {
    /// Low-pass ([`butterworth_lowpass`]).
    LowPass,
    /// High-pass (no implementation in this crate).
    HighPass,
    /// Band-pass (no implementation in this crate).
    BandPass,
    /// Band-stop over a band (no implementation; see [`notch_filter`] for
    /// a single frequency).
    BandStop,
    /// Single-frequency notch ([`notch_filter`]).
    Notch,
}

/// Serialisable filter settings. A plain data type: no function in this
/// crate takes it; callers unpack it into the function arguments.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterConfig {
    /// Which filter.
    pub filter_type: FilterType,
    /// Cutoff or notch frequency, in the same unit as `sample_rate` (Hz).
    pub cutoff_freq: f64,
    /// Samples per second.
    pub sample_rate: f64,
    /// Filter order (Butterworth: 1 to 32).
    pub order: usize,
}

/// Serialisable filtered output with delay metadata. A plain data type: no
/// function in this crate returns it, and nothing fills `delay` or
/// `group_delay` for you.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterResult {
    /// The filtered samples.
    pub filtered: Vec<f64>,
    /// Delay in whole samples, as recorded by the caller.
    pub delay: usize,
    /// Group delay in samples, as recorded by the caller.
    pub group_delay: f64,
}

/// Why a filter refused its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterError {
    /// The frequency is not above 0 and below half the sample rate.
    Frequency,
    /// Another setting is out of range; the text says which.
    Setting(&'static str),
    /// The data holds NaN or an infinity, which would spoil every later sample.
    NonFinite,
}

impl std::fmt::Display for FilterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Frequency => write!(
                f,
                "frequency must be above 0 and below half the sample rate"
            ),
            Self::Setting(what) => write!(f, "{what}"),
            Self::NonFinite => write!(f, "data must be finite"),
        }
    }
}

impl std::error::Error for FilterError {}

fn check_band(data: &[f64], freq: f64, sample_rate: f64) -> Result<(), FilterError> {
    if !(sample_rate.is_finite() && freq > 0.0 && freq < sample_rate / 2.0) {
        return Err(FilterError::Frequency);
    }
    if data.iter().any(|x| !x.is_finite()) {
        return Err(FilterError::NonFinite);
    }
    Ok(())
}

fn check_dt(dt: f64) -> Result<(), FilterError> {
    if dt > 0.0 && dt.is_finite() {
        Ok(())
    } else {
        Err(FilterError::Setting("dt must be positive and finite"))
    }
}

/// Run one second-order section (transposed direct form II), starting from the
/// steady state for the first sample. Every section used here has a gain of 1
/// at 0 Hz, so a constant input comes out unchanged.
fn run_section(signal: &mut [f64], b: [f64; 3], a: [f64; 2]) {
    let Some(&first) = signal.first() else { return };
    let mut z1 = (1.0 - b[0]) * first;
    let mut z2 = (b[2] - a[1]) * first;
    for v in signal {
        let x = *v;
        let y = b[0] * x + z1;
        z1 = b[1] * x - a[0] * y + z2;
        z2 = b[2] * x - a[1] * y;
        *v = y;
    }
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

/// Compute median of a slice. Caller must ensure non-empty.
fn median_of(slice: &[f64]) -> f64 {
    debug_assert!(!slice.is_empty());
    let mut v = slice.to_vec();
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n & 1 == 0 {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    } else {
        v[n / 2]
    }
}

/// Invert a square matrix via Gauss-Jordan elimination.
#[allow(clippy::needless_range_loop)]
fn invert_matrix(mat: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = mat.len();
    let mut aug = vec![vec![0.0; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = mat[i][j];
        }
        aug[i][n + i] = 1.0;
    }
    for col in 0..n {
        let mut max_row = col;
        let mut max_val = aug[col][col].abs();
        for row in (col + 1)..n {
            if aug[row][col].abs() > max_val {
                max_val = aug[row][col].abs();
                max_row = row;
            }
        }
        aug.swap(col, max_row);
        let pivot = aug[col][col];
        debug_assert!(pivot != 0.0);
        for j in 0..2 * n {
            aug[col][j] /= pivot;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row][col];
            for j in 0..2 * n {
                aug[row][j] -= factor * aug[col][j];
            }
        }
    }
    let mut inv = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            inv[i][j] = aug[i][n + j];
        }
    }
    inv
}

// ---------------------------------------------------------------------------
// Filter functions
// ---------------------------------------------------------------------------

/// Centred moving average.
///
/// Output `i` is the mean of `data[i−h ..= i+h]` with `h = window / 2`
/// (integer division), clipped to the signal. The full width is therefore
/// `2h + 1`: an odd `window` is used as given, an **even `window` averages
/// `window + 1` samples**. Near the ends the window is truncated (not
/// mirrored), so it is shorter and off-centre there.
///
/// `window == 0` or empty `data` returns a copy of `data`. A NaN affects
/// only the outputs whose window contains it. Never panics; cost
/// `O(n · window)`.
pub fn moving_average_filter(data: &[f64], window: usize) -> Vec<f64> {
    if data.is_empty() || window == 0 {
        return data.to_vec();
    }
    let n = data.len();
    let half = window / 2;
    // Each window is summed afresh, so a NaN only affects windows holding it.
    (0..n)
        .map(|i| {
            let lo = i.saturating_sub(half);
            let hi = i.saturating_add(half).saturating_add(1).min(n);
            data[lo..hi].iter().sum::<f64>() / (hi - lo) as f64
        })
        .collect()
}

/// Exponential moving average: `y₀ = x₀`, `yᵢ = α·xᵢ + (1 − α)·yᵢ₋₁`.
///
/// `alpha` is clamped to `[0, 1]`: `1` returns the input, `0` holds `x₀`
/// forever. Higher alpha = less smoothing. A NaN `alpha` survives the
/// clamp and makes every output after the first NaN. Causal (lags the
/// input); never panics; cost `O(n)`.
pub fn exponential_filter(data: &[f64], alpha: f64) -> Vec<f64> {
    if data.is_empty() {
        return data.to_vec();
    }
    let alpha = alpha.clamp(0.0, 1.0);
    let mut out = Vec::with_capacity(data.len());
    let mut prev = data[0];
    out.push(prev);
    for &x in &data[1..] {
        let y = alpha * x + (1.0 - alpha) * prev;
        out.push(y);
        prev = y;
    }
    out
}

/// Centred running median — removes isolated spikes that a moving average
/// smears.
///
/// Same window convention as [`moving_average_filter`]: width
/// `2·(window/2) + 1`, truncated at the ends. An even number of samples in
/// a truncated end window gives the mean of the two middle values. Any NaN
/// in a window makes that output NaN. `window == 0` or empty `data`
/// returns a copy. Never panics; cost `O(n · w log w)`.
pub fn median_filter(data: &[f64], window: usize) -> Vec<f64> {
    if data.is_empty() || window == 0 {
        return data.to_vec();
    }
    let n = data.len();
    let half = window / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = i.saturating_add(half).saturating_add(1).min(n);
        out.push(median_of(&data[lo..hi]));
    }
    out
}

/// Savitzky-Golay filter — smooths while preserving peaks better than MA.
///
/// Fits a polynomial of `poly_order` to `window` points around each sample
/// and evaluates the central value from the polynomial. Past either end the
/// first or last sample is repeated.
///
/// Inside the signal the output equals the input wherever the input is a
/// polynomial of degree ≤ `poly_order` across the window (the defining
/// property; pinned by a test).
///
/// # Errors
///
/// [`FilterError::Setting`] if `window` is even or above 1001, or if
/// `poly_order >= window` or `poly_order > 6`. Empty data returns
/// `Ok(vec![])`. Non-finite data is not refused (it propagates). Cost
/// `O(n · window)` after an `O(window · order²)` design step.
#[allow(clippy::needless_range_loop)]
pub fn savgol_filter(
    data: &[f64],
    window: usize,
    poly_order: usize,
) -> Result<Vec<f64>, FilterError> {
    if window & 1 == 0 || window > 1001 {
        return Err(FilterError::Setting("window must be odd and at most 1001"));
    }
    if poly_order >= window || poly_order > 6 {
        return Err(FilterError::Setting(
            "poly_order must be below window and at most 6",
        ));
    }
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let n = data.len();
    let half = window as i64 / 2;
    let m = poly_order + 1;

    // Build design matrix (Vandermonde) for the central window positions
    let mut design: Vec<Vec<f64>> = Vec::with_capacity(window);
    for k in 0..window {
        // Positions scaled to -1..1 keep the fit well conditioned.
        let t = (k as f64 - half as f64) / half.max(1) as f64;
        let mut row = Vec::with_capacity(m);
        let mut val = 1.0;
        for _ in 0..m {
            row.push(val);
            val *= t;
        }
        design.push(row);
    }

    // Compute least-squares coefficients: c = (A^T A)^-1 A^T
    // A^T A is m×m
    let ata = {
        let mut r = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in 0..m {
                let mut s = 0.0;
                for k in 0..window {
                    s += design[k][i] * design[k][j];
                }
                r[i][j] = s;
            }
        }
        r
    };
    let inv = invert_matrix(&ata);

    // coeffs[row] = sum over j of inv[row][j] * design[half][j]
    // But we want the smoothing (convolution) coefficients:
    // c_i = sum_j ( (A^T A)^-1 A^T )[j, half] * ...
    // Actually: the filter coefficients are c = A (A^T A)^{-1} A^T e_center
    // where e_center is the unit vector at position half
    // So c_i = sum_j design[i][j] * sum_k inv[j][k] * design[half][k]
    let mut coeffs = vec![0.0; window];
    for i in 0..window {
        let mut ci = 0.0;
        for j in 0..m {
            let mut aj_inv = 0.0;
            for k in 0..m {
                aj_inv += inv[j][k] * design[half as usize][k];
            }
            ci += design[i][j] * aj_inv;
        }
        coeffs[i] = ci;
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut y = 0.0;
        for j in 0..window {
            let idx = i as i64 - half + j as i64;
            let val = if idx < 0 {
                data[0]
            } else if idx >= n as i64 {
                data[n - 1]
            } else {
                data[idx as usize]
            };
            y += coeffs[j] * val;
        }
        out.push(y);
    }
    Ok(out)
}

/// Scalar Kalman filter for a random-walk level observed in noise.
///
/// Model: `xₜ = xₜ₋₁ + w`, `w ~ N(0, Q)`; `zₜ = xₜ + v`, `v ~ N(0, R)`.
/// Initial state `x = data[0]` with variance `P₀ = 1` (a fixed prior; the
/// API has no parameter for it). Each step: `P⁻ = P + Q`,
/// `K = P⁻ / (P⁻ + R)` (`K = 0` if `P⁻ + R = 0`), `x += K·(z − x)`,
/// `P = (1 − K)·P⁻`. With `Q = 0, R = 1` the output after `n` samples is
/// `(data[0] + Σ zᵢ) / (n + 1)` — the running mean with `data[0]` counted
/// once more as the prior.
///
/// `process_noise` (Q) and `measurement_noise` (R) must be finite and
/// ≥ 0; otherwise every output is NaN (no `Result`). Never panics.
pub fn kalman_simple(data: &[f64], process_noise: f64, measurement_noise: f64) -> Vec<f64> {
    if data.is_empty() {
        return data.to_vec();
    }
    let q = process_noise;
    let r = measurement_noise;
    if !(q >= 0.0 && r >= 0.0 && q.is_finite() && r.is_finite()) {
        return vec![f64::NAN; data.len()];
    }
    let mut x = data[0];
    let mut p = 1.0;
    let mut out = Vec::with_capacity(data.len());
    for &z in data {
        let p_pred = p + q;
        let k = if p_pred + r > 0.0 {
            p_pred / (p_pred + r)
        } else {
            0.0
        };
        x = x + k * (z - x);
        p = (1.0 - k) * p_pred;
        out.push(x);
    }
    out
}

/// Butterworth low-pass filter: bilinear transform with prewarping, as a
/// cascade of second-order sections.
///
/// The filter is run forwards and then backwards, so there is no delay and the
/// gain is the square of a single pass: `1 / (1 + (tan(pi f/fs) /
/// tan(pi fc/fs))^(2 order))`. The gain at `cutoff` is therefore 0.5. Samples
/// near the two ends are less accurate. `order` is 1 to 32 (the effective
/// order of the two passes together is `2·order`).
///
/// # Errors
///
/// [`FilterError::Frequency`] unless `0 < cutoff < sample_rate / 2` with
/// a finite `sample_rate`; [`FilterError::NonFinite`] if `data` holds NaN
/// or ±∞; [`FilterError::Setting`] if `order` is 0 or above 32. Empty
/// data returns `Ok(vec![])`. Cost `O(n · order)`.
pub fn butterworth_lowpass(
    data: &[f64],
    cutoff: f64,
    sample_rate: f64,
    order: usize,
) -> Result<Vec<f64>, FilterError> {
    check_band(data, cutoff, sample_rate)?;
    if order == 0 || order > 32 {
        return Err(FilterError::Setting("order must be from 1 to 32"));
    }
    let k = (std::f64::consts::PI * cutoff / sample_rate).tan();
    // Analog prototype sections s^2 + 2 sin(theta) s + 1
    let mut sections: Vec<([f64; 3], [f64; 2])> = (1..=order / 2)
        .map(|i| {
            let theta = std::f64::consts::PI * (2 * i - 1) as f64 / (2 * order) as f64;
            let damp = 2.0 * theta.sin() * k;
            let norm = 1.0 + damp + k * k;
            let b0 = k * k / norm;
            (
                [b0, 2.0 * b0, b0],
                [2.0 * (k * k - 1.0) / norm, (1.0 - damp + k * k) / norm],
            )
        })
        .collect();
    if order % 2 == 1 {
        let b0 = k / (1.0 + k);
        sections.push(([b0, b0, 0.0], [(k - 1.0) / (k + 1.0), 0.0]));
    }

    let mut signal = data.to_vec();
    for _pass in 0..2 {
        for &(b, a) in &sections {
            run_section(&mut signal, b, a);
        }
        signal.reverse();
    }
    Ok(signal)
}

/// Numerical first derivative with sample spacing `dt`.
///
/// Central difference `(x[i+1] − x[i−1]) / 2dt` inside (exact for
/// quadratics), one-sided first differences at the two ends (exact for
/// lines). A single sample gives `[0.0]`, empty gives `[]`.
///
/// # Errors
///
/// [`FilterError::Setting`] unless `dt` is positive and finite. The data
/// is not checked for NaN.
pub fn derivative(data: &[f64], dt: f64) -> Result<Vec<f64>, FilterError> {
    check_dt(dt)?;
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let n = data.len();
    if n == 1 {
        return Ok(vec![0.0]);
    }
    let mut out = Vec::with_capacity(n);
    out.push((data[1] - data[0]) / dt);
    for i in 1..n - 1 {
        out.push((data[i + 1] - data[i - 1]) / (2.0 * dt));
    }
    out.push((data[n - 1] - data[n - 2]) / dt);
    Ok(out)
}

/// Running trapezoidal integral with spacing `dt`: output `0` is `0.0`,
/// output `i` is `Σ_{k=1..i} (x[k] + x[k−1])/2 · dt` (exact for lines).
///
/// # Errors
///
/// [`FilterError::Setting`] unless `dt` is positive and finite. The data
/// is not checked for NaN.
pub fn integrate(data: &[f64], dt: f64) -> Result<Vec<f64>, FilterError> {
    check_dt(dt)?;
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(data.len());
    let mut acc = 0.0;
    out.push(0.0);
    for i in 1..data.len() {
        acc += (data[i] + data[i - 1]) / 2.0 * dt;
        out.push(acc);
    }
    Ok(out)
}

/// Subtract the arithmetic mean; the output sums to zero up to rounding.
/// Empty input returns empty. A NaN anywhere makes every output NaN.
pub fn remove_dc(data: &[f64]) -> Vec<f64> {
    if data.is_empty() {
        return data.to_vec();
    }
    let mean: f64 = data.iter().sum::<f64>() / data.len() as f64;
    data.iter().map(|&x| x - mean).collect()
}

/// Notch (band-stop) filter to remove a specific frequency.
///
/// Uses a 2nd-order IIR notch, run forwards only. `q` controls bandwidth
/// (higher = narrower) and must be positive. It is the Q of Robert
/// Bristow-Johnson's cookbook (`alpha = sin(w0) / 2q`), so near half the sample
/// rate the notch is narrower than SciPy's `iirnotch` with the same number.
/// The gain is exactly 0 at `freq` and exactly 1 at 0 Hz and at half the
/// sample rate. Being causal (one forward pass), it shifts the phase of
/// components near `freq`, and a tone at `freq` decays at the start of the
/// signal instead of vanishing at once.
///
/// # Errors
///
/// [`FilterError::Frequency`] unless `0 < freq < sample_rate / 2` with a
/// finite `sample_rate`; [`FilterError::NonFinite`] if `data` holds NaN or
/// ±∞; [`FilterError::Setting`] unless `q` is positive and finite.
pub fn notch_filter(
    data: &[f64],
    freq: f64,
    sample_rate: f64,
    q: f64,
) -> Result<Vec<f64>, FilterError> {
    check_band(data, freq, sample_rate)?;
    if !(q > 0.0 && q.is_finite()) {
        return Err(FilterError::Setting("q must be positive and finite"));
    }
    let w0 = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = w0.sin() / (2.0 * q);
    let a0 = 1.0 + alpha;
    let b1 = -2.0 * w0.cos() / a0;
    let mut out = data.to_vec();
    run_section(&mut out, [1.0 / a0, b1, 1.0 / a0], [b1, (1.0 - alpha) / a0]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Helper: generate a noisy sine wave.
    fn noisy_sine(n: usize, freq: f64, sr: f64, noise_amp: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                let noise = noise_amp * ((i as f64 * 7.3 + 1.1).sin() * 2.0);
                (2.0 * PI * freq * t).sin() + noise
            })
            .collect()
    }

    // -- Moving Average --------------------------------------------------

    #[test]
    fn ma_smooths_noise() {
        let data: Vec<f64> = (0..100)
            .map(|i| (i as f64 / 10.0).sin() + 0.5 * (i as f64 * 0.3).cos())
            .collect();
        let filtered = moving_average_filter(&data, 5);
        assert_eq!(filtered.len(), data.len());
        let var_orig: f64 = {
            let mean = data.iter().sum::<f64>() / data.len() as f64;
            data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / data.len() as f64
        };
        let var_filt: f64 = {
            let mean = filtered.iter().sum::<f64>() / filtered.len() as f64;
            filtered.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / filtered.len() as f64
        };
        assert!(var_filt < var_orig, "MA should reduce variance");
    }

    #[test]
    fn ma_preserves_linear_trend() {
        let data: Vec<f64> = (0..50).map(|i| i as f64 * 2.0).collect();
        let filtered = moving_average_filter(&data, 5);
        // Away from edges, MA should be very close to original
        for i in 5..45 {
            assert!(
                (data[i] - filtered[i]).abs() < 1e-10,
                "MA should preserve linear trend at index {}: got {} expected {}",
                i,
                filtered[i],
                data[i]
            );
        }
    }

    // -- Exponential Filter ----------------------------------------------

    #[test]
    fn ema_alpha_sensitivity() {
        let signal = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let slow = exponential_filter(&signal, 0.1);
        let fast = exponential_filter(&signal, 0.9);
        assert!(
            fast[4].abs() > slow[4].abs(),
            "Higher alpha should react faster"
        );
    }

    #[test]
    fn ema_single_value() {
        assert_eq!(exponential_filter(&[42.0], 0.5), vec![42.0]);
    }

    // -- Median Filter ---------------------------------------------------

    #[test]
    fn median_removes_spikes() {
        let mut data = vec![1.0; 20];
        data[5] = 100.0;
        data[15] = -50.0;
        let ma = moving_average_filter(&data, 3);
        let med = median_filter(&data, 3);
        assert!((ma[5] - 1.0).abs() > (med[5] - 1.0).abs());
        assert!((ma[15] - 1.0).abs() > (med[15] - 1.0).abs());
    }

    // -- Savitzky-Golay ---------------------------------------------------

    #[test]
    fn savgol_preserves_peaks() {
        let data: Vec<f64> = (0..50)
            .map(|i| {
                let x = i as f64 / 10.0 - 2.5;
                (-x * x / 2.0).exp()
            })
            .collect();
        let ma = moving_average_filter(&data, 7);
        let sg = savgol_filter(&data, 7, 3).unwrap();
        let orig_peak = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ma_peak = ma.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sg_peak = sg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ma_err = (ma_peak - orig_peak).abs();
        let sg_err = (sg_peak - orig_peak).abs();
        assert!(
            sg_err <= ma_err + 0.01,
            "SG should preserve peak: orig={}, ma={}, sg={}",
            orig_peak,
            ma_peak,
            sg_peak
        );
    }

    // -- Kalman -----------------------------------------------------------

    #[test]
    fn kalman_tracks_signal() {
        let signal: Vec<f64> = (0..200)
            .map(|i| (2.0 * PI * i as f64 / 50.0).sin())
            .collect();
        let noisy: Vec<f64> = signal
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.3 * ((i * 7 + 3) as f64 * 0.1).sin())
            .collect();
        // Use larger process noise so Kalman can track the oscillation
        let filtered = kalman_simple(&noisy, 0.1, 0.01);
        let error_noisy: f64 = noisy
            .iter()
            .zip(&signal)
            .map(|(n, s)| (n - s).powi(2))
            .sum();
        let error_filt: f64 = filtered
            .iter()
            .zip(&signal)
            .map(|(f, s)| (f - s).powi(2))
            .sum();
        assert!(
            error_filt < error_noisy,
            "Kalman should reduce MSE: filt={}, noisy={}",
            error_filt,
            error_noisy
        );
    }

    // -- Derivative -------------------------------------------------------

    #[test]
    fn derivative_known_function() {
        let dt = 0.01;
        let x: Vec<f64> = (0..100).map(|i| i as f64 * dt).collect();
        let fx: Vec<f64> = x.iter().map(|&xi| xi * xi).collect();
        let dfx = derivative(&fx, dt).unwrap();
        let mid = 50;
        let expected = 2.0 * x[mid];
        assert!(
            (dfx[mid] - expected).abs() < 0.05,
            "Derivative should approximate 2x, got {} expected {}",
            dfx[mid],
            expected
        );
    }

    // -- Integration ------------------------------------------------------

    #[test]
    fn integration_roundtrip_with_derivative() {
        let dt = 0.01;
        let n = 200;
        let fx: Vec<f64> = (0..n).map(|i| (i as f64 * dt * 2.0).sin()).collect();
        let integrated = integrate(&fx, dt).unwrap();
        let recovered = derivative(&integrated, dt).unwrap();
        for i in 20..n - 20 {
            let err = (recovered[i] - fx[i]).abs();
            assert!(err < 0.05, "Roundtrip error too large at {}: {}", i, err);
        }
    }

    // -- DC Removal -------------------------------------------------------

    #[test]
    fn dc_removal_zero_mean() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let nodc = remove_dc(&data);
        let mean: f64 = nodc.iter().sum::<f64>() / nodc.len() as f64;
        assert!(
            mean.abs() < 1e-12,
            "DC removal should produce zero mean, got {}",
            mean
        );
    }

    #[test]
    fn dc_removal_preserves_shape() {
        let data = vec![10.0, 11.0, 12.0, 11.0, 10.0];
        let nodc = remove_dc(&data);
        // Mean = 10.8
        let expected = vec![-0.8, 0.2, 1.2, 0.2, -0.8];
        for (a, b) in nodc.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "got {} expected {}", a, b);
        }
    }

    // -- Notch Filter -----------------------------------------------------

    #[test]
    fn notch_removes_frequency() {
        let sr = 1000.0;
        let freq = 50.0;
        let n = 2000;
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                (2.0 * PI * 10.0 * t).sin() + (2.0 * PI * freq * t).sin()
            })
            .collect();
        let filtered = notch_filter(&signal, freq, sr, 30.0).unwrap();
        let pure: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                (2.0 * PI * 10.0 * t).sin()
            })
            .collect();
        let error_before: f64 = signal
            .iter()
            .zip(&pure)
            .map(|(s, p)| (s - p).powi(2))
            .sum::<f64>()
            / n as f64;
        let error_after: f64 = filtered
            .iter()
            .zip(&pure)
            .map(|(f, p)| (f - p).powi(2))
            .sum::<f64>()
            / n as f64;
        assert!(
            error_after < error_before,
            "Notch should reduce 50Hz: after={}, before={}",
            error_after,
            error_before
        );
    }

    // -- Edge Cases -------------------------------------------------------

    #[test]
    fn empty_input() {
        let empty: Vec<f64> = vec![];
        assert_eq!(moving_average_filter(&empty, 5), empty);
        assert_eq!(exponential_filter(&empty, 0.5), empty);
        assert_eq!(median_filter(&empty, 3), empty);
        assert_eq!(kalman_simple(&empty, 0.01, 0.1), empty);
        assert_eq!(butterworth_lowpass(&empty, 10.0, 100.0, 2).unwrap(), empty);
        assert_eq!(derivative(&empty, 0.01).unwrap(), empty);
        assert_eq!(integrate(&empty, 0.01).unwrap(), empty);
        assert_eq!(remove_dc(&empty), empty);
        assert_eq!(notch_filter(&empty, 50.0, 1000.0, 30.0).unwrap(), empty);
    }

    #[test]
    fn single_point() {
        let single = vec![42.0];
        assert_eq!(moving_average_filter(&single, 5), single);
        assert_eq!(exponential_filter(&single, 0.5), single);
        assert_eq!(median_filter(&single, 3), single);
        assert_eq!(kalman_simple(&single, 0.01, 0.1), single);
        assert_eq!(remove_dc(&single), vec![0.0]);
        assert_eq!(derivative(&single, 0.1).unwrap(), vec![0.0]);
        assert_eq!(integrate(&single, 0.1).unwrap(), vec![0.0]);
    }

    #[test]
    fn constant_signal() {
        let c = vec![5.0; 100];
        let ma = moving_average_filter(&c, 11);
        let med = median_filter(&c, 7);
        let kf = kalman_simple(&c, 0.001, 0.1);
        for (a, b) in ma.iter().zip(&c) {
            assert!((a - b).abs() < 1e-10, "MA should preserve constant");
        }
        for (a, b) in med.iter().zip(&c) {
            assert!((a - b).abs() < 1e-10, "Median should preserve constant");
        }
        // Kalman should converge to constant
        let last_20_avg: f64 = kf[80..].iter().sum::<f64>() / 20.0;
        assert!(
            (last_20_avg - 5.0).abs() < 0.5,
            "Kalman should converge: got {}",
            last_20_avg
        );
    }

    #[test]
    fn step_function() {
        let step: Vec<f64> = (0..100).map(|i| if i < 50 { 0.0 } else { 1.0 }).collect();
        let ma = moving_average_filter(&step, 5);
        assert!(
            ma[40] < 0.1,
            "Before step, MA should be near 0: got {}",
            ma[40]
        );
        assert!(
            ma[60] > 0.9,
            "After step, MA should be near 1: got {}",
            ma[60]
        );
    }

    // -- Filter Comparison ------------------------------------------------

    #[test]
    fn compare_filters_on_noisy_sine() {
        let noisy = noisy_sine(200, 5.0, 100.0, 0.3);
        let ma = moving_average_filter(&noisy, 7);
        let ema = exponential_filter(&noisy, 0.3);
        let med = median_filter(&noisy, 7);
        let kf = kalman_simple(&noisy, 0.01, 0.1);
        assert_eq!(ma.len(), noisy.len());
        assert_eq!(ema.len(), noisy.len());
        assert_eq!(med.len(), noisy.len());
        assert_eq!(kf.len(), noisy.len());
    }

    // -- Butterworth -------------------------------------------------------

    #[test]
    fn butterworth_attenuates_high_freq() {
        let sr = 1000.0;
        let n = 2000;
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                (2.0 * PI * 10.0 * t).sin() + (2.0 * PI * 200.0 * t).sin()
            })
            .collect();
        let filtered = butterworth_lowpass(&signal, 50.0, sr, 4).unwrap();
        let target: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                (2.0 * PI * 10.0 * t).sin()
            })
            .collect();
        // Skip transient (first 200 samples)
        let err_filt: f64 = filtered[200..]
            .iter()
            .zip(&target[200..])
            .map(|(f, t)| (f - t).powi(2))
            .sum::<f64>()
            / (n - 200) as f64;
        let err_orig: f64 = signal[200..]
            .iter()
            .zip(&target[200..])
            .map(|(s, t)| (s - t).powi(2))
            .sum::<f64>()
            / (n - 200) as f64;
        assert!(
            err_filt < err_orig * 0.3,
            "Butterworth should attenuate high freq: err_filt={} err_orig={}",
            err_filt,
            err_orig
        );
    }

    // -- Additional tests ------------------------------------------------

    #[test]
    fn savgol_linear_signal_is_ma() {
        // SG with poly_order=1 on a linear signal should reproduce MA exactly
        let data: Vec<f64> = (0..30).map(|i| i as f64).collect();
        let sg = savgol_filter(&data, 5, 1).unwrap();
        let ma = moving_average_filter(&data, 5);
        // Interior points should match
        for i in 5..25 {
            assert!(
                (sg[i] - ma[i]).abs() < 1e-10,
                "SG(5,1) should match MA(5) at {}: sg={} ma={}",
                i,
                sg[i],
                ma[i]
            );
        }
    }

    #[test]
    fn integration_of_constant() {
        let c = vec![3.0; 10];
        let integ = integrate(&c, 1.0).unwrap();
        for i in 0..10 {
            assert!(
                (integ[i] - 3.0 * i as f64).abs() < 1e-10,
                "integ[{}] = {} expected {}",
                i,
                integ[i],
                3.0 * i as f64
            );
        }
    }

    #[test]
    fn filter_config_serde_roundtrip() {
        let config = FilterConfig {
            filter_type: FilterType::LowPass,
            cutoff_freq: 50.0,
            sample_rate: 1000.0,
            order: 4,
        };
        let json = serde_json::to_string(&config).unwrap();
        let back: FilterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.filter_type, FilterType::LowPass);
        assert!((back.cutoff_freq - 50.0).abs() < 1e-10);
        assert_eq!(back.order, 4);
    }

    #[test]
    fn filter_result_serde_roundtrip() {
        let result = FilterResult {
            filtered: vec![1.0, 2.0, 3.0],
            delay: 2,
            group_delay: 1.5,
        };
        let json = serde_json::to_string(&result).unwrap();
        let back: FilterResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back.filtered, vec![1.0, 2.0, 3.0]);
        assert_eq!(back.delay, 2);
    }

    #[test]
    fn filter_type_variants() {
        let types = vec![
            FilterType::LowPass,
            FilterType::HighPass,
            FilterType::BandPass,
            FilterType::BandStop,
            FilterType::Notch,
        ];
        for ft in types {
            let json = serde_json::to_string(&ft).unwrap();
            let back: FilterType = serde_json::from_str(&json).unwrap();
            assert_eq!(ft, back);
        }
    }

    #[test]
    fn ema_alpha_clamping() {
        let data = vec![1.0, 2.0, 3.0];
        let out_zero = exponential_filter(&data, -1.0);
        let out_one = exponential_filter(&data, 1.0);
        // alpha=1.0 should just pass through
        assert_eq!(out_one, data);
        // alpha clamped to 0 should give constant
        assert_eq!(out_zero, vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn derivative_constant_is_zero() {
        let data = vec![5.0, 5.0, 5.0, 5.0, 5.0];
        let d = derivative(&data, 0.1).unwrap();
        for val in &d {
            assert!(
                val.abs() < 1e-12,
                "Derivative of constant should be zero: got {}",
                val
            );
        }
    }

    #[test]
    fn median_even_window() {
        let data = vec![1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0];
        let result = median_filter(&data, 4);
        assert_eq!(result.len(), data.len());
    }
}

#[cfg(test)]
mod response_tests {
    use super::*;
    use std::f64::consts::PI;

    const FS: f64 = 100.0;
    const N: usize = 6000;

    fn tone(f: f64) -> Vec<f64> {
        (0..N)
            .map(|i| (2.0 * PI * f * i as f64 / FS).sin())
            .collect()
    }

    /// Amplitude and phase of the `f` tone in the middle 2000 samples.
    fn measure(y: &[f64], f: f64) -> (f64, f64) {
        let (mut s, mut c) = (0.0, 0.0);
        for (i, v) in y.iter().enumerate().take(4000).skip(2000) {
            let w = 2.0 * PI * f * i as f64 / FS;
            s += v * w.sin() / 1000.0;
            c += v * w.cos() / 1000.0;
        }
        (s.hypot(c), c.atan2(s))
    }

    const TONES: [f64; 9] = [0.5, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 45.0];

    #[test]
    fn butterworth_matches_textbook_gain() {
        for order in 1..=8 {
            for fc in [5.0, 15.0, 30.0, 45.0] {
                for f in TONES {
                    let ratio = (PI * f / FS).tan() / (PI * fc / FS).tan();
                    let want = 1.0 / (1.0 + ratio.powi(2 * order));
                    let y = butterworth_lowpass(&tone(f), fc, FS, order as usize).unwrap();
                    let (gain, phase) = measure(&y, f);
                    assert!(
                        (gain - want).abs() < 1e-8,
                        "{order} {fc} {f}: {gain} {want}"
                    );
                    assert!(
                        want < 1e-3 || phase.abs() < 1e-6,
                        "{order} {fc} {f}: phase {phase}"
                    );
                }
            }
        }
    }

    #[test]
    fn notch_matches_transfer_function() {
        for (f0, q) in [(5.0, 2.0), (15.0, 5.0), (30.0, 1.0), (45.0, 10.0)] {
            let w0 = 2.0 * PI * f0 / FS;
            let alpha = w0.sin() / (2.0 * q);
            for f in TONES {
                let w = 2.0 * PI * f / FS;
                // value of c0 + c1 z^-1 + c2 z^-2 on the unit circle
                let size = |c: [f64; 3]| {
                    let re = c[0] + c[1] * w.cos() + c[2] * (2.0 * w).cos();
                    let im = -c[1] * w.sin() - c[2] * (2.0 * w).sin();
                    re.hypot(im)
                };
                let k = -2.0 * w0.cos();
                let want = size([1.0, k, 1.0]) / size([1.0 + alpha, k, 1.0 - alpha]);
                let (gain, _) = measure(&notch_filter(&tone(f), f0, FS, q).unwrap(), f);
                assert!((gain - want).abs() < 1e-8, "{f0} {q} {f}: {gain} {want}");
            }
        }
    }

    #[test]
    fn long_constant_input_stays_constant() {
        let x = vec![7.5; 1_000_000];
        for order in [1, 2, 5, 32] {
            for fc in [0.001, 1.0, 30.0, 49.999] {
                let y = butterworth_lowpass(&x, fc, FS, order).unwrap();
                assert!(y.iter().all(|v| (v - 7.5).abs() < 1e-5), "{order} {fc}");
            }
        }
        for f0 in [0.001, 15.0, 49.999] {
            let y = notch_filter(&x, f0, FS, 30.0).unwrap();
            assert!(y.iter().all(|v| (v - 7.5).abs() < 1e-5), "{f0}");
        }
    }

    #[test]
    fn bad_input_is_refused() {
        for f in [0.0, -1.0, 50.0, 80.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                butterworth_lowpass(&[1.0], f, FS, 2),
                Err(FilterError::Frequency)
            );
            assert_eq!(
                notch_filter(&[1.0], f, FS, 2.0),
                Err(FilterError::Frequency)
            );
        }
        assert!(butterworth_lowpass(&[1.0], 1.0, FS, 0).is_err());
        assert!(butterworth_lowpass(&[1.0], 1.0, FS, usize::MAX).is_err());
        assert!(butterworth_lowpass(&[f64::NAN], 1.0, FS, 2).is_err());
        assert!(notch_filter(&[1.0], 1.0, FS, 0.0).is_err());
        assert!(savgol_filter(&[1.0], 4, 2).is_err());
        assert!(savgol_filter(&[1.0], usize::MAX, 2).is_err());
        assert!(savgol_filter(&[1.0], 9, 9).is_err());
        assert!(derivative(&[1.0], 0.0).is_err());
        assert!(integrate(&[1.0], f64::NAN).is_err());
        assert!(kalman_simple(&[1.0, 2.0, 3.0], 0.0, 0.0)
            .iter()
            .all(|v| v.is_finite()));
        let nan = [3.0, f64::NAN, 1.0, 2.0, 2.0, 2.0];
        assert!(median_filter(&nan, 3)[1].is_nan());
        assert_eq!(moving_average_filter(&nan, 3)[4], 2.0);
    }

    /// Against a least-squares fit by Gram-Schmidt, one window at a time.
    #[test]
    fn savgol_matches_direct_fit() {
        let x: Vec<f64> = (0..60).map(|i| ((i * 37 + 11) % 23) as f64).collect();
        for (window, order) in [(5, 2), (11, 4), (31, 6)] {
            let got = savgol_filter(&x, window, order).unwrap();
            let h = (window / 2) as i64;
            for i in 0..x.len() as i64 {
                let mut rest: Vec<f64> =
                    (-h..=h).map(|k| x[(i + k).clamp(0, 59) as usize]).collect();
                let mut basis: Vec<Vec<f64>> = Vec::new();
                let mut centre = 0.0;
                for p in 0..=order as i32 {
                    let mut v: Vec<f64> = (-h..=h).map(|k| (k as f64 / h as f64).powi(p)).collect();
                    for q in &basis {
                        let d: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
                        v.iter_mut().zip(q).for_each(|(a, b)| *a -= d * b);
                    }
                    let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                    v.iter_mut().for_each(|a| *a /= norm);
                    let d: f64 = v.iter().zip(&rest).map(|(a, b)| a * b).sum();
                    rest.iter_mut().zip(&v).for_each(|(a, b)| *a -= d * b);
                    centre += d * v[h as usize];
                    basis.push(v);
                }
                assert!(
                    (got[i as usize] - centre).abs() < 1e-8,
                    "{window} {order} {i}"
                );
            }
        }
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
