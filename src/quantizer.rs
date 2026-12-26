//! Scalar quantizer design.
//!
//! Uniform and custom scalar quantization.

/// Largest number of quantizer levels.
pub const MAX_LEVELS: usize = 65_536;

/// A scalar quantizer with defined boundaries and reconstruction levels.
#[derive(Debug, Clone)]
pub struct ScalarQuantizer {
    /// Decision boundaries (num_levels + 1, including -inf and +inf ends conceptually)
    boundaries: Vec<f64>,
    /// Reconstruction levels
    levels: Vec<f64>,
}

impl ScalarQuantizer {
    /// Create a uniform quantizer with `n` levels over [lo, hi].
    pub fn uniform(n: usize, lo: f64, hi: f64) -> Result<Self, String> {
        let step = (hi - lo) / n as f64;
        if n == 0 || n > MAX_LEVELS || !(step >= 0.0 && step.is_finite() && lo.is_finite()) {
            return Err(format!("need 1 to {MAX_LEVELS} levels and finite lo <= hi"));
        }
        let boundaries: Vec<f64> = (0..=n).map(|i| lo + i as f64 * step).collect();
        let levels: Vec<f64> = (0..n).map(|i| lo + (i as f64 + 0.5) * step).collect();
        Self::new(boundaries, levels)
    }

    /// Create a quantizer from explicit boundaries and levels. Boundaries must
    /// not decrease (the end ones may be infinite) and levels must be finite.
    pub fn new(boundaries: Vec<f64>, levels: Vec<f64>) -> Result<Self, String> {
        if levels.is_empty()
            || boundaries.len() != levels.len() + 1
            || boundaries.iter().any(|b| b.is_nan())
            || boundaries.windows(2).any(|w| w[0] > w[1])
            || levels.iter().any(|l| !l.is_finite())
        {
            return Err("need n finite levels and n + 1 ordered boundaries".to_string());
        }
        Ok(Self { boundaries, levels })
    }

    /// Quantize a value, returning the level index. Values beyond the ends go to
    /// the end levels. `None` for NaN.
    pub fn quantize(&self, x: f64) -> Option<usize> {
        if x.is_nan() {
            return None;
        }
        let inner = &self.boundaries[1..self.levels.len()];
        Some(inner.partition_point(|&b| b <= x))
    }

    /// Dequantize a level index back to the reconstruction value. NaN if there
    /// is no such level.
    pub fn dequantize(&self, idx: usize) -> f64 {
        self.levels.get(idx).copied().unwrap_or(f64::NAN)
    }

    /// Get the number of quantization levels.
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Get the reconstruction levels.
    pub fn levels(&self) -> &[f64] {
        &self.levels
    }

    /// Get the decision boundaries.
    pub fn boundaries(&self) -> &[f64] {
        &self.boundaries
    }

    /// Compute the step size (for uniform quantizers).
    pub fn step_size(&self) -> f64 {
        if self.boundaries.len() < 2 {
            return 0.0;
        }
        self.boundaries[1] - self.boundaries[0]
    }
}

/// Quantize a slice of values, returning indices. `None` if any value is NaN.
pub fn quantize(data: &[f64], q: &ScalarQuantizer) -> Option<Vec<usize>> {
    data.iter().map(|&x| q.quantize(x)).collect()
}

/// Dequantize a slice of indices.
pub fn dequantize(indices: &[usize], q: &ScalarQuantizer) -> Vec<f64> {
    indices.iter().map(|&i| q.dequantize(i)).collect()
}
