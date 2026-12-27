"""Physical size of the neighbourhood scales: median distance from each observation to its k-th nearest neighbour.

Descriptive geometry only (no labels, no scores). Distances are taken within coordinate frames, as in every
analysis, and converted to micrometres with the coordinate scale of each platform:

- CosMx lung (He et al. 2022): 0.18 um per pixel, as stated in the data provider's ReadMe for these files;
- CosMx basal cell carcinoma (Yerly et al. 2024): 510 / 4,256 = 0.1198 um per pixel, derived from the 0.51-mm field
  width stated in the data record (doi:10.5281/zenodo.14330691) and the 4,256-pixel field width of the coordinates;
- CosMx colorectal adenoma: coordinates already in micrometres (fields span 0.51 mm);
- spot arrays: the centre-to-centre pitch (Visium 100 um, ST 200 um) divided by the median nearest-spot distance;
- mouse spinal cord MERFISH (Wang et al. 2026): coordinates in micrometres, as stated by the authors.

Development datasets whose coordinate unit the source does not state are reported in nearest-neighbour units only.

Writes results/revision-r3/R5/neighbour_radii.csv (one row per dataset) and neighbour_radii_by_cohort.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_r3 as c3  # noqa: E402
import diagnostics_r3 as dg  # noqa: E402

KS = (1, 6, 30, 200, 400)
UM_PER_UNIT = {'NSCLC': 0.18, 'BCC': 510 / 4256, 'Colorectal_TVA232': 1.0, 'spinal': 1.0}
PITCH_UM = {'Breast_Visium': 100.0, 'DLPFC_151673': 100.0, 'HER2ST': 200.0}
DATA_R3 = c3.c1.RESULTS.parent / 'data-r3'
OUT = c3.OUT / 'R5'


def radii(coords, frames) -> dict:
    _, dist, _ = dg.frame_knn(coords, frames, max(KS))
    out = {}
    for k in KS:
        col = dist[:, k - 1]
        out[f'r{k}'] = float(np.nanmedian(col)) if np.isfinite(col).mean() >= 0.5 else np.nan
    return out


def row(name, cohort, group, coords, frames, um_per_unit=None) -> dict:
    r = radii(np.asarray(coords, float), np.asarray(frames).astype(str))
    if um_per_unit is None and cohort in PITCH_UM:
        um_per_unit = PITCH_UM[cohort] / r['r1']
    rec = dict(dataset=name, cohort=cohort, group=group, n=len(coords), um_per_coordinate_unit=um_per_unit)
    for k in KS:
        rec[f'r{k}_d1'] = r[f'r{k}'] / r['r1']
        rec[f'r{k}_um'] = r[f'r{k}'] * um_per_unit if um_per_unit else np.nan
    return rec


def main():
    rows = []
    for u in c3.existing_units():
        group = 'development' if u['cohort'] in c3.DEVELOPMENT or u['name'] in c3.DEVELOPMENT else 'calibration'
        rows.append(row(u['name'], u['cohort'], group, u['coords'], u['frames'], UM_PER_UNIT.get(u['cohort'])))
        print(rows[-1]['dataset'], flush=True)
    for d in json.loads((DATA_R3 / 'index.json').read_text())['datasets']:
        z = np.load(DATA_R3 / d['input'], allow_pickle=True)
        info = json.loads((DATA_R3 / d['input']).with_suffix('.json').read_text())
        scale = info.get('um_per_coordinate_unit') or UM_PER_UNIT.get(d['cohort'])
        group = 'pilot' if d['cohort'] == 'colorectal_pilot' else 'prospective'
        rows.append(row(d['dataset'], d['cohort'], group, z['coords'], z['field'], scale))
        print(rows[-1]['dataset'], flush=True)
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / 'neighbour_radii.csv', index=False)
    cols = [f'r{k}_um' for k in KS] + [f'r{k}_d1' for k in KS]
    by = t.groupby(['group', 'cohort'])[cols].agg(['min', 'max']).round(2)
    by.columns = [f'{a}_{b}' for a, b in by.columns]
    by.to_csv(OUT / 'neighbour_radii_by_cohort.csv')
    print(by[[f'r{k}_um_{s}' for k in (1, 6, 30, 200, 400) for s in ('min', 'max')]].to_string())


if __name__ == '__main__':
    main()
