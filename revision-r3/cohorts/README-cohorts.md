# Prospective cohorts

`fetch_r3.py` and the `prep_*.py` scripts download and prepare the three cohorts of `PROTOCOL-R3.md`, section 3.2: mouse
spinal-cord MERFISH, the four colorectal Visium patients outside the pilot, and the breast Visium patients of Wu et al. Each unit
becomes one input of at most 6,000 observations under `data-r3/`, next to the clone.

```bash
python fetch_r3.py                          # list the planned files with sizes and MD5 sums
python fetch_r3.py --execute spinal         # 205 MiB; likewise colorectal (451 MiB) and wu_breast (200 MiB)
python inspect_r3.py FILE                   # column names and types of a downloaded file
python prep_spinal.py --file healthy --mouse COL --section COL --coords obsm:KEY --celltype COL --celltype COL --confirm-branch-c
python prep_colorectal.py
python prep_wu.py
python -m pytest test_cohorts_r3.py -q      # synthetic inputs
```

Every download is checked against its MD5 sum and leaves a receipt with its SHA-256. The colorectal pathology labels
(`Pathology_SpotAnnotations.zip` of doi:10.5281/zenodo.7760264) are read from `current-release/validation-independent-crc/raw/`.

- `input.npz` holds `x` (up to 50 principal components), `coords`, `field` (frame identifiers), `y_<target>` (−1 = missing) and
  `classes_<target>`.
- `input.json` holds the source DOI and file SHA-256, the frames, the class counts of each target and the coordinate units.
- Whole frames are visited in SHA-256 order of the frame identifier and admitted while the total stays at or below 6,000; a first
  frame larger than 6,000 is subsampled with `RandomState(0)`. No label is read for this choice.
- A colorectal section that fails an eligibility check is written to `colorectal/exclusions.json` and is not replaced.
