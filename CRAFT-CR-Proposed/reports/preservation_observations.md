# Preservation review: observations from saved results

This report summarizes existing 64×64 exploratory crops; it does not run the model. The images were already inspected to choose the hypothesis, so these are not a fresh test set. Overall image errors do not identify cloudy versus clear pixels. No independently reviewed masks or original CRS/nodata metadata are currently available.

| Scene | Crops | Input MAE | Off MAE | On MAE |
|---|---:|---:|---:|---:|
| fall:6 | 8 | 0.0886 | 0.0551 | 0.0633 |
| spring:15 | 8 | 0.1115 | 0.0423 | 0.0614 |
| summer:15 | 8 | 0.0733 | 0.0356 | 0.0501 |
| winter:42 | 8 | 0.0605 | 0.0332 | 0.0394 |

Among the 32 seed-42 crops, 6 had higher MAE with preservation off than the unchanged input. These are selected failure examples, not a representative sample.

| Previously worse sample | Input MAE | Off MAE | On MAE |
|---|---:|---:|---:|
| winter_42_p165 | 0.0117 | 0.0241 | 0.0172 |
| winter_42_p89 | 0.0176 | 0.0251 | 0.0202 |
| winter_42_p94 | 0.0205 | 0.0278 | 0.0231 |
| fall_6_p170 | 0.0273 | 0.0313 | 0.0235 |
| winter_42_p84 | 0.0249 | 0.0277 | 0.0247 |
| fall_6_p100 | 0.0763 | 0.0784 | 0.0754 |

The same checkpoint was used for off/on. Preservation on scales the correction by the uncalibrated learned score M; it is not a model trained with preservation enabled. Results cannot establish whether M identifies cloud or whether clear regions were preserved. Four of the six selected worse crops share one scene and are not independent scenes.

Next, use model-blind optical images for independent mask review and inspect matching original GeoTIFF metadata. `docs/preservation_experiment.md` describes both steps.
