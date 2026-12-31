# CPU fusion development sweep

Scope: existing 292 MA-CIR development queries, full gallery. No held-out evaluation, training, GPU inference or new downloads.

| Method | R@1 | R@5 | R@10 | Gain / loss vs LinCIR |
|---|---:|---:|---:|---:|
| image_only | 11.3 | 66.4 | 83.2 | 23 / 64 |
| text_only | 9.6 | 33.2 | 44.5 | 9 / 55 |
| equal_image_text | 15.4 | 74.7 | 87.3 | 21 / 50 |
| lincir | 25.3 | 77.1 | 90.8 | 0 / 0 |
| searle_xl | 24.3 | 82.2 | 91.8 | 23 / 26 |
| score_lin_searle_a0p25 | 24.0 | 83.6 | 93.2 | 15 / 19 |
| rrf_lin_searle_a0p25 | 24.0 | 82.9 | 92.8 | 21 / 25 |
| score_lin_searle_a0p50 | 26.7 | 84.2 | 92.8 | 14 / 10 |
| rrf_lin_searle_a0p50 | 27.7 | 82.9 | 92.1 | 15 / 8 |
| score_lin_searle_a0p75 | 26.0 | 82.5 | 93.2 | 8 / 6 |
| rrf_lin_searle_a0p75 | 26.0 | 80.1 | 92.5 | 3 / 1 |
| image_text_a0p25 | 19.9 | 80.5 | 89.0 | 19 / 35 |
| image_text_a0p75 | 12.7 | 67.8 | 84.9 | 22 / 59 |

Weights are exploratory on this same development subset; the best row is not a test result. RRF uses a top100 union, whereas score mixtures use the full gallery. The original five baselines were replay-checked against saved results. No historical RRF result exists for the full development split.

Per-condition and per-composition metrics, gains and losses by query ID are in metrics.json. Configurations and source hashes are in run.json.
