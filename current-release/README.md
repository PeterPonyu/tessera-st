# Controls audit of Tessera-ST: code and saved results

This folder holds the code, protocols, run records and saved score tables of the controls audit of Tessera-ST, the
analyses reported in Supplementary Notes S6 and S7 of the article. The full archive of these analyses, with the
saved predictions, model states and the documents of its first release, is version 2026.10.11 of the Zenodo record
([doi:10.5281/zenodo.23308077](https://doi.org/10.5281/zenodo.23308077)) and tag `2026.10.11-controls-audit` of this
repository.

## Contents

| Path | Contents |
|---|---|
| `source/src/` | Tessera-ST as evaluated in these analyses |
| `source/scripts/`, `source/provenance/`, `source/tests/` | Analysis scripts, provenance helpers and tests |
| `portable/` | Entry points: `run_analysis.py` (refit), `acquire.py` (fetch and check source files), `verify_saved_results.py`, `verify_manifest.py` and `import_check.py` |
| `results/`, `validation-external/`, `validation-extension/`, `validation-independent-crc/` | Saved score tables and run records, with the protocol and results note of each analysis |
| `data/` | Input records and subsample selections of the calibration datasets; the derived inputs are on Figshare |
| `source/manuscript/ledgers/` | Score ledgers read by the checks and by the supplementary figure code |
| `provenance/` | Source identifiers and checksums of every upstream input, and environment records |
| `PROTOCOL.md`, `REPRODUCE.md`, `FOLLOWUP_PROVENANCE.md` | Protocol, reproduction commands and provenance of the follow-up analyses |
| `MANIFEST.sha256` | SHA-256 of every file in this folder |

## Checks

```bash
PYTHONDONTWRITEBYTECODE=1 python current-release/portable/verify_manifest.py
PYTHONDONTWRITEBYTECODE=1 python current-release/portable/import_check.py
PYTHONDONTWRITEBYTECODE=1 python current-release/portable/verify_saved_results.py
```

`verify_saved_results.py` recomputes the original tables from the saved predictions, without fitting. It needs the
derived inputs in `current-release/data/` (11 of the 13 are in the Figshare deposit,
[doi:10.6084/m9.figshare.35231782](https://doi.org/10.6084/m9.figshare.35231782); all 13 are in the full archive)
and the saved predictions of the full archive in `current-release/results/`.

Use Python 3.13.7 with `requirements-analysis.txt` or `environment.yml`. Rights and source terms are in
`LICENSING.md` and `NOTICE.md`.
