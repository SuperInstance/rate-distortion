//! Lloyd-Max algorithm.
//!
//! Quantizer design using the Lloyd-Max iterative algorithm.

use crate::quantizer::{ScalarQuantizer, MAX_LEVELS};

/// Largest number of Lloyd-Max iterations performed.
const MAX_ROUNDS: usize = 10_000;

/// Run the Lloyd-Max algorithm to design a quantizer.
///
/// Given training samples and a target number of levels, iteratively
/// refines boundaries and reconstruction levels to reduce MSE. It stops when
/// nothing changes or after `iterations` (at most 10,000). The result is a
/// local optimum, not necessarily the best one.
pub fn lloyd_max(
    samples: &[f64],
    num_levels: usize,
    iterations: usize,
) -> Result<ScalarQuantizer, String> {
    if !(2..=MAX_LEVELS).contains(&num_levels) {
        return Err(format!("need 2 to {MAX_LEVELS} levels"));
    }
    if samples.is_empty() || !samples.iter().all(|x| x.is_finite()) {
        return Err("need finite training samples".to_string());
    }
    let lo = samples.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    // Initialize uniformly
    let mut q = ScalarQuantizer::uniform(num_levels, lo, hi)?;

    for _ in 0..iterations.min(MAX_ROUNDS) {
        // Assign samples to levels, keeping a running mean for each
        let mut means = vec![0.0f64; num_levels];
        let mut counts = vec![0usize; num_levels];
        for &x in samples {
            if let Some(i) = q.quantize(x) {
                counts[i] += 1;
                means[i] += (x - means[i]) / counts[i] as f64;
            }
        }

        // Update levels (centroids); an empty cell keeps its level
        let levels: Vec<f64> = (0..num_levels)
            .map(|i| {
                if counts[i] > 0 {
                    means[i]
                } else {
                    q.dequantize(i)
                }
            })
            .collect();

        // Update boundaries (midpoints between adjacent levels)
        let mut boundaries = q.boundaries().to_vec();
        for i in 1..num_levels {
            boundaries[i] = levels[i - 1] / 2.0 + levels[i] / 2.0;
        }
        let same = levels == q.levels() && boundaries == q.boundaries();
        q = ScalarQuantizer::new(boundaries, levels)?;
        if same {
            break;
        }
    }
    Ok(q)
}
