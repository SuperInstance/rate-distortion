# rate-distortion

Rate-distortion theory algorithms in pure Rust with no external dependencies.

## Features

- **Distortion measures**: Hamming distance, squared error, absolute error
- **Rate-distortion function**: exact R(D) for any discrete source under Hamming distortion
- **Blahut-Arimoto algorithm**: iterative R(D) points for any distortion matrix, with the remaining gap
- **Scalar quantizer**: Uniform and custom quantization
- **Lloyd-Max algorithm**: Quantizer design via iterative refinement (a local optimum)
- **Gaussian sources**: Shannon lower bound, R(D), and a high-rate estimate for entropy-coded uniform quantization

## Usage

```rust
use rate_distortion::*;

// Distortion measures
let d = hamming_distance(&[1, 2, 3], &[1, 3, 3]);
let e = squared_error(&[0.0, 2.0], &[2.0, 0.0]);

// Lloyd-Max quantizer
let samples: Vec<f64> = (0..1000).map(|i| (i as f64 / 1000.0) * 2.0 - 1.0).collect();
let q = lloyd_max(&samples, 4, 50)?;
let idx = q.quantize(0.3).ok_or("not a number")?;
let reconstructed = q.dequantize(idx);

// R(D) of a fair coin at 10% errors: about 0.531 bits
let rate = rate_distortion_function(&[0.5, 0.5], 0.1)?;

// Blahut-Arimoto at slope 2, to within 1e-6 bits
let px = vec![0.5, 0.5];
let cost = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
let point = blahut_arimoto(&px, &cost, 2.0, 10_000, 1e-6)?;

// Rate and Hamming distortion of a channel you already have
let channel = vec![vec![0.9, 0.1], vec![0.1, 0.9]];
let (r, d) = channel_information(&px, &channel)?;
# Ok::<(), String>(())
```

## Version history

See CHANGELOG.md and crates.io.

## License

MIT
