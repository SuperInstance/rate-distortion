//! Distortion measures.
//!
//! Common distortion measures including Hamming distance and squared error.

/// Trait for custom distortion measures.
pub trait DistortionMeasure {
    /// Compute the distortion between two sequences.
    fn measure(&self, x: &[f64], y: &[f64]) -> f64;
}

/// NaN if the sequences are empty or differ in length.
fn mean<T>(x: &[T], y: &[T], cost: impl Fn(&T, &T) -> f64) -> f64 {
    if x.is_empty() || x.len() != y.len() {
        return f64::NAN;
    }
    x.iter().zip(y).map(|(a, b)| cost(a, b)).sum::<f64>() / x.len() as f64
}

/// Compute normalized Hamming distance between two integer sequences.
/// NaN if they are empty or differ in length.
pub fn hamming_distance(x: &[i32], y: &[i32]) -> f64 {
    mean(x, y, |a, b| f64::from(u8::from(a != b)))
}

/// Compute average squared error between two sequences.
/// NaN if they are empty or differ in length.
pub fn squared_error(x: &[f64], y: &[f64]) -> f64 {
    mean(x, y, |a, b| (a - b) * (a - b))
}

/// Compute mean squared error.
pub fn mean_squared_error(x: &[f64], y: &[f64]) -> f64 {
    squared_error(x, y)
}

/// Compute absolute error.
/// NaN if the sequences are empty or differ in length.
pub fn absolute_error(x: &[f64], y: &[f64]) -> f64 {
    mean(x, y, |a, b| (a - b).abs())
}
