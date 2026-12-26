# Changelog

## 0.2.0

Release date: see crates.io.

### Changed (breaking)
- `savgol_filter`, `butterworth_lowpass`, `notch_filter`, `derivative` and `integrate` return a `Result` instead of panicking.
- Licence is MIT, as in LICENSE.

### Fixed
- `butterworth_lowpass`: correct poles and cutoff, stable, constant input stays constant.
- `notch_filter` no longer starts with a jump from zero.
- NaN no longer upsets the median or spreads through the moving average.
- `kalman_simple` with both noises zero no longer gives NaN.
