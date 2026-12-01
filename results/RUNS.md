# Every run

## Full-resolution study (seed 42, 512 training triplets, 20 epochs)

| Run | Jobs | Best epoch | Val MAE | Test MAE |
|---|---|---|---|---|
| A1 (ATT-CR) | 13667, 15346 | 6 | 0.0522 | 0.0433 |
| B | 15430, 15431 | 20 | 0.0376 | 0.0498 |
| C1 | 15432, 15433 | 6 | 0.0419 | 0.0434 |
| C2 | 15434, 15435 | 15 | 0.0372 | 0.0389 |
| C3 | 15347, 15361, 15465 | 18 | 0.0472 | 0.0389 |
| CR-Former-L, 13 bands, GPU | 18093 | 3 | 0.0538 | 0.0540 |
| CR-Former-L, 13 bands, CPU | 18146, 18147 | 2 | 0.0546 | 0.0603 |

Job 18147 finished training and testing. It is recorded as failed because its final copy step needed `rsync`, which that node lacked.
Other jobs: 15916 (final test), 17861 (test images), 18145 (CPU timing).

## Gate check (trained C2, all 128 test images)

| Radar input | Test MAE |
|---|---|
| Real radar | 0.0389 |
| Flat average of each image's radar | 0.0393 |
| Another image's radar | 0.0413 |
| Zeros | 0.0617 |

The gate gives radar less weight under bright cloud at the two finer scales, so it did not learn the behaviour we intended.

## Earlier work

Text records (metrics, histories, configs, logs) are in `results/runs/`: pilots, ablations, smoke tests, precision and resume checks,
the larger C3 pilot, seeds 42, 123 and 2024 of the C3 follow-up, the preservation comparison and the cloud-mask study.
These used smaller crops or data, so their numbers are not comparable with the study above.

## Configured but not completed

Seeds 123 and 2024 of A1 to C3 have configs but no finished runs. A seed-123 run of A1 was started on another account, then paused. It is not included.
