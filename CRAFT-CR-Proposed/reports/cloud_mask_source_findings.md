# Cloud-mask source findings

No independently verified pixel masks for the reviewed C3 crops have been obtained in this project. The existing s2cloudless maps are algorithmic predictions and remain unverified for these crops. The [SEN12MS-CR-TS dataset description](https://patricktum.github.io/cloud_removal/sen12mscrts/) also describes its shown masks as automatically annotated; they should not be relabeled as human-verified ground truth.

A separate [SEN12MS-CR-derived Zenodo dataset](https://zenodo.org/records/17114706) provides computed **whole-tile cloud-coverage percentages**, not aligned pixel masks. Its CSV includes `winter_42_p94` with a computed value for the full 256×256 tile. That value cannot establish the cloud status of individual pixels or even the cloud coverage of our central 64×64 crop; its calculation and reliability have not been independently checked here. It is not used as a label in this project.

[CloudSEN12](https://zenodo.org/records/7320147) describes a separate dataset with human annotations. It is not automatically a label source for our SEN12MS-CR patches: matching the same acquisition and pixel geometry would need to be demonstrated. The mirror samples here lack original geospatial metadata, so such a match has not been established.

The original [SEN12MS-CR dataset page](https://patricktum.github.io/cloud_removal/sen12mscr/) provides download information. The original matching GeoTIFF triplets are not currently in the proposed-model folder. Once obtained, `scripts/audit_original_geotiffs.py` can check dimensions, CRS, transforms, nodata and mirror-array correspondence; even matching metadata does not prove subpixel registration.

The files `tools/cloud_annotation.html` and `reports/priority_mask_review.csv` are review aids and an unfilled template only. They do not create verified masks or establish annotation quality. A suitably qualified independent reviewer must document the annotation method, use the cloudy optical observation or independent metadata, retain uncertainty, and verify alignment. The six priority cases were selected because C3 performed worse; they are not a representative evaluation set.
