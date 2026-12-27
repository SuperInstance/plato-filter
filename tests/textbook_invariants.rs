//! Invariants stated in the README, and regression pins for the
//! corrections made in the textbook pass.

use plato_filter::*;

/// Regression (doc): an even `window` averages `window + 1` samples.
#[test]
fn even_window_width_is_window_plus_one() {
    let x = [0.0, 0.0, 6.0, 0.0, 0.0];
    // window 2 → h = 1 → width 3 (not 2).
    assert_eq!(moving_average_filter(&x, 2), moving_average_filter(&x, 3));
    assert_eq!(moving_average_filter(&x, 2)[2], 2.0);
    assert_eq!(median_filter(&x, 4), median_filter(&x, 5));
}

#[test]
fn moving_average_hand_example() {
    assert_eq!(
        moving_average_filter(&[1.0, 2.0, 3.0, 4.0, 5.0], 3),
        vec![1.5, 2.0, 3.0, 4.0, 4.5]
    );
    assert_eq!(
        median_filter(&[1.0, 9.0, 2.0, 3.0, 4.0], 3),
        vec![5.0, 2.0, 3.0, 3.0, 3.5]
    );
}

#[test]
fn ema_alpha_extremes() {
    let x = [3.0, 1.0, 4.0, 1.0, 5.0];
    assert_eq!(exponential_filter(&x, 1.0), x.to_vec());
    assert_eq!(exponential_filter(&x, 0.0), vec![3.0; 5]);
    assert_eq!(exponential_filter(&x, 7.0), x.to_vec()); // clamped to 1
    assert_eq!(
        exponential_filter(&[0.0, 8.0, 8.0], 0.5),
        vec![0.0, 4.0, 6.0]
    );
}

/// Documented identity: with Q = 0, R = 1, P₀ = 1, the Kalman output after
/// n samples is (data[0] + Σ z) / (n + 1).
#[test]
fn kalman_q0_r1_is_prior_weighted_running_mean() {
    let z = [4.0, 0.0, 2.0, 7.0, -1.0, 3.5];
    let y = kalman_simple(&z, 0.0, 1.0);
    let mut sum = z[0];
    for (n, &zi) in z.iter().enumerate() {
        sum += zi;
        let want = sum / (n as f64 + 2.0);
        assert!((y[n] - want).abs() < 1e-12, "n={n}: {} vs {want}", y[n]);
    }
    assert_eq!(kalman_simple(&[0.0, 2.0], 0.0, 1.0)[1], 2.0 / 3.0);
    // R = 0 trusts every measurement exactly.
    assert_eq!(kalman_simple(&z, 0.5, 0.0), z.to_vec());
    // Negative noise: all NaN, no panic.
    assert!(kalman_simple(&z, -1.0, 1.0).iter().all(|v| v.is_nan()));
}

/// Savitzky-Golay reproduces polynomials of degree ≤ poly_order in the
/// interior, for every (window, order) pair in a sweep.
#[test]
fn savgol_reproduces_low_degree_polynomials() {
    for (window, order) in [(5, 2), (7, 3), (11, 4), (21, 6)] {
        let x: Vec<f64> = (0..80)
            .map(|i| {
                let t = i as f64 * 0.1 - 4.0;
                (0..=order)
                    .map(|p| (p as f64 + 1.0) * t.powi(p as i32))
                    .sum()
            })
            .collect();
        let y = savgol_filter(&x, window, order).unwrap();
        let h = window / 2;
        for i in h..x.len() - h {
            let tol = 1e-8 * (1.0 + x[i].abs());
            assert!((y[i] - x[i]).abs() < tol, "w={window} o={order} i={i}");
        }
    }
}

#[test]
fn finite_differences_are_exact_on_low_degree() {
    let sq: Vec<f64> = (0..6).map(|i| (i * i) as f64).collect();
    // Central difference exact for x²: interior derivative is 2i.
    let d = derivative(&sq, 1.0).unwrap();
    assert_eq!(d, vec![1.0, 2.0, 4.0, 6.0, 8.0, 9.0]);
    // Trapezoid exact for a line: ∫ 2t dt from 0 to t = t².
    let line: Vec<f64> = (0..5).map(|i| 2.0 * i as f64 * 0.5).collect();
    let s = integrate(&line, 0.5).unwrap();
    for (i, v) in s.iter().enumerate() {
        let t = i as f64 * 0.5;
        assert!((v - t * t).abs() < 1e-12);
    }
    assert_eq!(derivative(&[5.0], 1.0).unwrap(), vec![0.0]);
}

#[test]
fn remove_dc_sums_to_zero() {
    let x = [1.0, 2.0, 3.0, 10.0];
    let y = remove_dc(&x);
    assert_eq!(y, vec![-3.0, -2.0, -1.0, 6.0]);
    assert!(y.iter().sum::<f64>().abs() < 1e-12);
}

/// Butterworth DC gain is 1 for every order (the forward-backward pass
/// keeps a constant constant), and lengths are preserved.
#[test]
fn butterworth_preserves_constants_and_length() {
    for order in 1..=8 {
        let y = butterworth_lowpass(&[2.5; 37], 3.0, 10.0, order).unwrap();
        assert_eq!(y.len(), 37);
        assert!(y.iter().all(|v| (v - 2.5).abs() < 1e-9), "order {order}");
    }
    assert_eq!(butterworth_lowpass(&[], 1.0, 10.0, 2), Ok(vec![]));
}

/// Error variants per input condition.
#[test]
fn refusal_variants() {
    assert_eq!(
        butterworth_lowpass(&[1.0], 5.0, 10.0, 4),
        Err(FilterError::Frequency)
    );
    assert_eq!(
        butterworth_lowpass(&[f64::INFINITY], 1.0, 10.0, 4),
        Err(FilterError::NonFinite)
    );
    assert!(matches!(
        butterworth_lowpass(&[1.0], 1.0, 10.0, 33),
        Err(FilterError::Setting(_))
    ));
    assert!(matches!(
        notch_filter(&[1.0], 1.0, 10.0, -1.0),
        Err(FilterError::Setting(_))
    ));
    assert!(matches!(
        savgol_filter(&[1.0], 5, 5),
        Err(FilterError::Setting(_))
    ));
    assert!(matches!(
        integrate(&[1.0], -1.0),
        Err(FilterError::Setting(_))
    ));
}
