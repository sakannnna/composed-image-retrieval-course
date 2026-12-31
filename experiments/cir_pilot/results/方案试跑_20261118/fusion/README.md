# CPU fusion development sweep

Scope: existing 100 MA-CIR development pilot queries, full gallery. No held-out evaluation, training, GPU inference or new downloads.

| Method | R@1 | R@5 | R@10 | Gain / loss vs LinCIR |
|---|---:|---:|---:|---:|
| image_only | 18.0 | 70.0 | 83.0 | 12 / 19 |
| text_only | 13.0 | 33.0 | 44.0 | 4 / 16 |
| equal_image_text | 21.0 | 78.0 | 85.0 | 11 / 15 |
| lincir | 25.0 | 77.0 | 88.0 | 0 / 0 |
| searle_xl | 23.0 | 80.0 | 88.0 | 6 / 8 |
| score_lin_searle_a0p25 | 25.0 | 83.0 | 90.0 | 3 / 3 |
| rrf_lin_searle_a0p25 | 23.0 | 81.0 | 89.0 | 5 / 7 |
| score_lin_searle_a0p50 | 25.0 | 85.0 | 90.0 | 2 / 2 |
| rrf_lin_searle_a0p50 | 27.0 | 81.0 | 88.0 | 4 / 2 |
| score_lin_searle_a0p75 | 25.0 | 82.0 | 90.0 | 1 / 1 |
| rrf_lin_searle_a0p75 | 25.0 | 78.0 | 89.0 | 0 / 0 |
| image_text_a0p25 | 19.0 | 82.0 | 88.0 | 6 / 12 |
| image_text_a0p75 | 19.0 | 72.0 | 84.0 | 11 / 17 |

Weights are exploratory on this same development subset; the best row is not a test result. RRF uses a top100 union, whereas score mixtures use the full gallery. The original five baselines and fixed equal RRF were replay-checked against saved results.

Per-condition and per-composition metrics, gains and losses by query ID are in metrics.json. Configurations and source hashes are in run.json.
