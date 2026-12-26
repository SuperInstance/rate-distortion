//! Rate-distortion bounds.
//!
//! Theoretical bounds on the rate-distortion function.

/// Shannon lower bound on distortion for a given rate (Gaussian source).
///
/// D ≥ σ² · 2^(-2R) for a Gaussian source with variance σ².
/// NaN for a negative or NaN variance or rate.
pub fn rate_distortion_lower_bound(variance: f64, rate: f64) -> f64 {
    if !(variance >= 0.0 && rate >= 0.0) {
        return f64::NAN;
    }
    variance * 2.0_f64.powf(-2.0 * rate)
}

/// High-rate estimate of the distortion of uniform scalar quantization with
/// entropy coding (Gaussian source): πe/6 above the lower bound, and never
/// above the variance.
///
/// It is not a bound for a fixed-rate quantizer.
pub fn rate_distortion_upper_bound(variance: f64, rate: f64) -> f64 {
    let lower = rate_distortion_lower_bound(variance, rate);
    if lower.is_nan() {
        return f64::NAN;
    }
    (lower * (std::f64::consts::PI * std::f64::consts::E / 6.0)).min(variance)
}

/// Compute the signal-to-noise ratio in dB. NaN for a negative or NaN power.
pub fn snr_db(signal_power: f64, noise_power: f64) -> f64 {
    if !(signal_power >= 0.0 && noise_power >= 0.0) {
        return f64::NAN;
    }
    if noise_power == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (signal_power / noise_power).log10()
}

/// Compute the rate for a given distortion target (Gaussian source).
///
/// R(D) = (1/2) log₂(σ²/D) for D < σ². NaN for a negative or NaN input.
pub fn gaussian_rate_distortion(variance: f64, distortion: f64) -> f64 {
    if !(variance >= 0.0 && distortion >= 0.0) {
        return f64::NAN;
    }
    if distortion >= variance {
        return 0.0;
    }
    if distortion == 0.0 {
        return f64::INFINITY;
    }
    0.5 * (variance / distortion).log2()
}
