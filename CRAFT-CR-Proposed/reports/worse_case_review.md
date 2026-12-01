# C3: worse-case review

These held-out scene-ID crops had greater 13-band MAE after C3 than the unchanged cloudy input. The errors alone do not reveal whether a specific pixel is cloudy, clear, misregistered, or affected by temporal change. Original geospatial and nodata metadata are unavailable. Cloud detector output is unverified.

| Sample | Input MAE | C3 MAE | Image |
|---|---:|---:|---|
| winter_42_p165 | 0.0117 | 0.0241 | [View](../outputs/worse_case_review/case_winter_42_p165.png) |
| winter_42_p89 | 0.0176 | 0.0251 | [View](../outputs/worse_case_review/case_winter_42_p89.png) |
| winter_42_p94 | 0.0205 | 0.0278 | [View](../outputs/worse_case_review/case_winter_42_p94.png) |
| fall_6_p170 | 0.0273 | 0.0313 | [View](../outputs/worse_case_review/case_fall_6_p170.png) |
| winter_42_p84 | 0.0249 | 0.0277 | [View](../outputs/worse_case_review/case_winter_42_p84.png) |
| fall_6_p100 | 0.0763 | 0.0784 | [View](../outputs/worse_case_review/case_fall_6_p100.png) |

Each image shows the cloudy input, SAR VV, clear reference, C3 reconstruction, 13-band mean absolute error, learned map M and independent detector score. RGB panels use a display stretch. Neither M nor detector scores are verified cloud masks. No training occurs in this review.
