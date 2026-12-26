# Changelog

## 0.2.0

- `rate_distortion_function(px, D)` is now the exact Hamming R(D). It bisected the wrong way and
  returned about 1 bit for a fair coin at D = 0.1 (correct: 0.531). Signature changed.
- `blahut_arimoto` now runs the Blahut-Arimoto iteration on a distortion matrix. The old function
  only measured a channel you gave it; that is now `channel_information`.
- `rate_distortion_upper_bound` never exceeds the variance, and is documented as a high-rate
  estimate, not a bound.
- Bad input gives an error, `None` or NaN instead of a panic. Quantizer constructors,
  `quantize` and `lloyd_max` changed their return types.
