use rate_distortion::{blahut_arimoto::*, bounds::*, distortion::*, *};

#[test]
fn binary_source_matches_one_minus_entropy() {
    let h = -(0.1f64 * 0.1f64.log2() + 0.9 * 0.9f64.log2());
    let r = rate_distortion_function(&[0.5, 0.5], 0.1).unwrap();
    assert!((r - (1.0 - h)).abs() < 1e-6, "{r}");
}

#[test]
fn gaussian_upper_estimate_never_exceeds_the_variance() {
    assert!(rate_distortion_upper_bound(1.0, 0.1) <= 1.0);
}

#[test]
fn mismatched_lengths_do_not_panic() {
    assert!(squared_error(&[1.0], &[]).is_nan());
    assert!(hamming_distance(&[], &[]).is_nan());
}

fn hamming(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|x| (0..n).map(|y| f64::from(u8::from(x != y))).collect())
        .collect()
}

/// Reference values: scipy.optimize.minimize (SLSQP) over all channels.
#[test]
fn matches_scipy_constrained_minimum() {
    for (p, d, want) in [
        (vec![0.6, 0.3, 0.1], 0.2, 0.3735337493526883),
        (vec![0.5, 0.3, 0.15, 0.05], 0.3, 0.3214332963952644),
        (vec![0.7, 0.2, 0.1], 0.05, 0.8203826923310924),
    ] {
        let got = rate_distortion_function(&p, d).unwrap();
        assert!((got - want).abs() < 1e-6, "{got} {want}");
    }
}

#[test]
fn formula_agrees_with_blahut_arimoto_on_random_sources() {
    let mut s = 5u64;
    let mut r = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for case in 0..100 {
        let n = 2 + case % 4;
        let mut p: Vec<f64> = (0..n).map(|_| 0.05 + r()).collect();
        let t: f64 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= t);
        let point = blahut_arimoto(&p, &hamming(n), 0.5 + 5.0 * r(), 200_000, 1e-7).unwrap();
        let exact = rate_distortion_function(&p, point.distortion).unwrap();
        assert!(exact <= point.rate + 1e-9, "{p:?} {exact} {}", point.rate);
        assert!(exact >= point.rate - point.gap - 1e-9, "{p:?} {exact}");
    }
}

#[test]
fn impossible_input_is_an_error() {
    assert!(rate_distortion_function(&[], 0.1).is_err());
    assert!(rate_distortion_function(&[0.5, 0.6], 0.1).is_err());
    assert!(rate_distortion_function(&[0.5, 0.5], f64::NAN).is_err());
    assert!(channel_information(&[0.5, 0.5], &[]).is_err());
    assert!(blahut_arimoto(&[1.0], &[vec![0.0]], f64::NAN, 10, 0.0).is_err());
    assert!(lloyd_max(&[f64::NAN], 4, 10).is_err());
    assert!(ScalarQuantizer::uniform(0, 0.0, 1.0).is_err());
    let q = ScalarQuantizer::uniform(4, 0.0, 1.0).unwrap();
    assert_eq!(q.quantize(f64::NAN), None);
    assert!(q.dequantize(4).is_nan());
}

#[test]
fn lloyd_max_levels_are_cell_means() {
    let samples: Vec<f64> = (0..500).map(|i| (i as f64 * 0.37).sin() * 3.0).collect();
    let q = lloyd_max(&samples, 5, 10_000).unwrap();
    for i in 0..5 {
        let cell: Vec<f64> = samples
            .iter()
            .copied()
            .filter(|&x| q.quantize(x) == Some(i))
            .collect();
        let mean = cell.iter().sum::<f64>() / cell.len() as f64;
        assert!((q.dequantize(i) - mean).abs() < 1e-9);
    }
}
