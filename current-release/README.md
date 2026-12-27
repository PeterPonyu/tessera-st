# Controls audit of Tessera-ST

Code and saved score tables of the controls audit (Supplementary Notes S6 and S7 of the article).

| Path | Contents |
|---|---|
| `source/scripts/` | input preparation, primary fits, patient-held-out transfer and follow-up controls |
| `validation-external/`, `validation-extension/` | breast sections (HER2ST), further controls and tissues: scripts and score tables |
| `validation-independent-crc/` | colorectal pilot: script and score tables |
| `results/` | score record of every fit and the seed-1 cluster assignments drawn in the map figures |
| `ledgers/` | score tables read by the summary and figure scripts |
| `data/` | input records and subsample selections of the calibration datasets; the inputs are on Figshare |
| `provenance/upstream-inputs.json` | source files with sizes and SHA-256 |
| `portable/` | `acquire.py` (fetch and check source files) and `run_analysis.py` (refit into a new folder) |

Python 3.13 with `requirements-analysis.txt`.
