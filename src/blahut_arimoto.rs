//! Rate-distortion functions of discrete sources.
//!
//! [`rate_distortion_function`] is the exact formula for Hamming distortion.
//! [`blahut_arimoto`] is the Blahut-Arimoto iteration for any distortion matrix.

/// Largest source or output alphabet.
pub const MAX_ALPHABET: usize = 4096;
/// Largest iteration count.
pub const MAX_ITERATIONS: usize = 1_000_000;

/// A point found by [`blahut_arimoto`].
#[derive(Debug, Clone)]
pub struct RdPoint {
    /// Rate of `channel`, in bits.
    pub rate: f64,
    /// Expected distortion of `channel`.
    pub distortion: f64,
    /// R(`distortion`) lies between `rate - gap` and `rate`.
    pub gap: f64,
    /// True if `gap` reached the tolerance asked for.
    pub converged: bool,
    /// `channel[x][y]` = probability of output `y` given input `x`.
    pub channel: Vec<Vec<f64>>,
}

fn check_source(px: &[f64]) -> Result<(), String> {
    let total: f64 = px.iter().sum();
    if px.is_empty()
        || px.len() > MAX_ALPHABET
        || !px.iter().all(|p| p.is_finite() && *p >= 0.0)
        || (total - 1.0).abs() > 1e-9
    {
        return Err("px must be a probability distribution".to_string());
    }
    Ok(())
}

fn check_matrix(px: &[f64], m: &[Vec<f64>]) -> Result<usize, String> {
    check_source(px)?;
    let width = m.first().map_or(0, Vec::len);
    if m.len() != px.len()
        || width == 0
        || width > MAX_ALPHABET
        || m.iter()
            .any(|r| r.len() != width || r.iter().any(|v| !(v.is_finite() && *v >= 0.0)))
    {
        return Err(
            "need one row per source letter, all the same length, entries >= 0".to_string(),
        );
    }
    Ok(width)
}

fn output_distribution(px: &[f64], channel: &[Vec<f64>], width: usize) -> Vec<f64> {
    let mut q = vec![0.0; width];
    for (p, row) in px.iter().zip(channel) {
        for (qy, v) in q.iter_mut().zip(row) {
            *qy += p * v;
        }
    }
    q
}

fn information(px: &[f64], channel: &[Vec<f64>], width: usize) -> f64 {
    let q = output_distribution(px, channel, width);
    let mut rate = 0.0;
    for (p, row) in px.iter().zip(channel) {
        for (qy, v) in q.iter().zip(row) {
            if *p > 0.0 && *v > 0.0 && *qy > 0.0 {
                rate += p * v * (v / qy).log2();
            }
        }
    }
    rate.max(0.0)
}

/// Mutual information (bits) and Hamming distortion of a channel you supply.
/// Nothing is optimized.
pub fn channel_information(px: &[f64], channel: &[Vec<f64>]) -> Result<(f64, f64), String> {
    let width = check_matrix(px, channel)?;
    if channel
        .iter()
        .any(|r| (r.iter().sum::<f64>() - 1.0).abs() > 1e-9)
    {
        return Err("each channel row must sum to 1".to_string());
    }
    let mut distortion = 0.0;
    for (x, (p, row)) in px.iter().zip(channel).enumerate() {
        for (y, v) in row.iter().enumerate() {
            if x != y {
                distortion += p * v;
            }
        }
    }
    Ok((information(px, channel, width), distortion))
}

/// Blahut-Arimoto iteration at slope `s` for the distortion matrix `d`
/// (`d[x][y]` is the cost of reproducing `x` as `y`).
///
/// A larger `s` gives lower distortion at a higher rate. Stops when the gap to
/// R(D) is at most `tolerance` bits, or after `max_iterations`.
pub fn blahut_arimoto(
    px: &[f64],
    d: &[Vec<f64>],
    s: f64,
    max_iterations: usize,
    tolerance: f64,
) -> Result<RdPoint, String> {
    let width = check_matrix(px, d)?;
    if !(s.is_finite() && s >= 0.0 && tolerance.is_finite() && tolerance >= 0.0) {
        return Err("s and tolerance must be finite and not negative".to_string());
    }
    if max_iterations == 0 || max_iterations > MAX_ITERATIONS {
        return Err(format!("max_iterations must be 1 to {MAX_ITERATIONS}"));
    }
    let lowest: Vec<f64> = d
        .iter()
        .map(|r| r.iter().copied().fold(f64::INFINITY, f64::min))
        .collect();
    // exp(-s d), shifted by each row's minimum so a row never underflows to 0.
    let weight: Vec<Vec<f64>> = d
        .iter()
        .zip(&lowest)
        .map(|(r, low)| r.iter().map(|v| (-s * (v - low)).exp()).collect())
        .collect();

    let mut q = vec![1.0 / width as f64; width];
    let mut channel = vec![vec![0.0; width]; px.len()];
    let mut iteration = 0;
    loop {
        iteration += 1;
        let mut c = vec![0.0; width];
        // -s D - sum p ln Z, the common part of the dual bound.
        let mut bound = 0.0;
        let (mut distortion, mut used) = (0.0, 0.0);
        for (x, w) in weight.iter().enumerate() {
            let z: f64 = q.iter().zip(w).map(|(q, w)| q * w).sum();
            if !(z.is_finite() && z > 0.0) {
                return Err("s is too large to compute".to_string());
            }
            for y in 0..width {
                channel[x][y] = q[y] * w[y] / z;
                c[y] += px[x] * w[y] / z;
                distortion += px[x] * channel[x][y] * d[x][y];
                used += px[x] * channel[x][y] * s * (d[x][y] - lowest[x]);
            }
            bound -= px[x] * z.ln();
        }
        let max_c = c.iter().copied().fold(0.0, f64::max);
        let lower = (bound - used - max_c.ln()) / std::f64::consts::LN_2;
        let rate = information(px, &channel, width);
        let gap = (rate - lower).max(0.0);
        if !(gap.is_finite() && distortion.is_finite()) {
            return Err("numbers out of range".to_string());
        }
        if gap <= tolerance || iteration == max_iterations {
            return Ok(RdPoint {
                rate,
                distortion,
                gap,
                converged: gap <= tolerance,
                channel,
            });
        }
        q = output_distribution(px, &channel, width);
    }
}

/// R(D) in bits for the source `px` under Hamming distortion (the chance of
/// reproducing a letter wrongly).
///
/// Exact, by reverse water-filling: letters with probability at most `λ` are
/// never reproduced, and `λ` is set by D.
pub fn rate_distortion_function(px: &[f64], target_distortion: f64) -> Result<f64, String> {
    check_source(px)?;
    if target_distortion.is_nan() || target_distortion < 0.0 {
        return Err("distortion must be a number, 0 or more".to_string());
    }
    let mut p: Vec<f64> = px.iter().copied().filter(|&p| p > 0.0).collect();
    p.sort_by(f64::total_cmp);
    // Guessing the likeliest letter every time already costs this much.
    let max_distortion: f64 = p[..p.len() - 1].iter().sum();
    if target_distortion >= max_distortion {
        return Ok(0.0);
    }
    let entropy_term = |v: f64| if v > 0.0 { -v * v.log2() } else { 0.0 };
    // Find how many letters fall at or below the water level λ.
    let mut below = 0.0;
    for k in 0..p.len() - 1 {
        let above = (p.len() - k) as f64;
        let level = (target_distortion - below) / (above - 1.0);
        if level <= p[k] {
            let source: f64 = p[k..].iter().map(|&v| entropy_term(v)).sum();
            let noise = entropy_term(1.0 - target_distortion) + (above - 1.0) * entropy_term(level);
            // Dropped letters leave `below` of the probability unreproduced.
            return Ok((source - noise).max(0.0));
        }
        below += p[k];
    }
    Ok(0.0)
}
