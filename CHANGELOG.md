# Changelog

## 0.2.1

### Fixed (documentation)
- Even `window` values for `moving_average_filter` / `median_filter` use
  `window + 1` samples; the docs said `window`. Behaviour unchanged, now
  documented and pinned.
- `FilterType`, `FilterConfig`, `FilterResult` are documented as plain data
  types that no function consumes.
- `kalman_simple`'s fixed initial variance `P₀ = 1` is documented.

### Removed
- Unused dependency `uuid` and unused dev-dependency `rand`.

### Added
- `tests/textbook_invariants.rs`; README rewritten as a textbook chapter;
  `#![warn(missing_docs)]`.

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
