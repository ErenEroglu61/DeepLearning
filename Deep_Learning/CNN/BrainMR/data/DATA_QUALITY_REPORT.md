# DATA QUALITY REPORT

Build date: 2026-11-24.

| Check | Result |
|---|---|
| Images read | 17,895, read errors 0 |
| Duplicate pairs | 58,689 (near_high 35,878, near_possible 14,472, exact 8,339) |
| figshare patients | 233 |
| Calibration (within figshare, distinct slices) | exact 0; pHash<=4 728 pairs, same-patient share 0.894; pHash 5-6 1228 pairs, same-patient share 0.672 |

## Limitations
- Patient-level leakage can only be measured for images traced to the figshare release; images from SARTAJ's or Br35H's other sources have no patient IDs, so the patient-level figures are lower bounds.
- pHash (imagehash) thresholds DCT coefficients at their median, so hashes have (almost always) 32 ones and distances between them are even (all distances observed here are); the tiers "<= 4" and "<= 6" are therefore the same as "<= 5" and "<= 7".
- pHash links copies and adjacent slices; it does not link different sequences or distant slices of the same patient.
- figshare slices are min-max scaled from int16 for hashing; copies in other datasets were converted to JPEG by their uploaders with unknown windowing, so their matches are near-duplicate rather than exact.
- Labels: Br35H and Navoneel only say tumour / no tumour; conflicts are counted only when labels are incompatible.
- Counts refer to the dataset versions downloaded on the dates in SOURCES.md.
