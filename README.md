# Tessera-ST: a gated graph encoder for spatial omics, with matched controls and label diagnostics

This repository holds Tessera-ST and the analysis code of the article *Matched neighbourhood controls and annotation
diagnostics for attributing the gains of spatial encoders* by Zeyu Fu, Tianfei Ran and Jie Li (submitted to
*Frontiers in Genetics*).

| Record | Identifier |
|---|---|
| Code archive, every version (this version is tag `2026.12.05.2`) | [doi:10.5281/zenodo.23101190](https://doi.org/10.5281/zenodo.23101190) |
| Data: derived inputs, results, fit records and the source data of every figure and table | [doi:10.6084/m9.figshare.35231782](https://doi.org/10.6084/m9.figshare.35231782) |
| Analysis protocol for the prospective cohorts, deposited before their expression data were downloaded | [doi:10.5281/zenodo.24303149](https://doi.org/10.5281/zenodo.24303149) |

Tessera-ST is a self-supervised graph encoder for spatial molecular data (package `tessera_st`). Some files call it
Tessera. It is unrelated to other tools named Tessera, such as the tissue-tiling method of Stein et al. (2025), the
multi-sample differential-expression model of Constantine et al. (2026) and the representation-learning framework of
Dehghani Amirabad et al. (2026). The study asks what a learned spatial encoder adds beyond averaging each observation
with its neighbours, using label diagnostics of reference annotations, parameter-free averaging matched to each
encoder's own graph and depth, component removals and patient-held-out evaluation.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Tessera-ST (package `tessera_st`) |
| `revision-r3/` | Label diagnostics, construction-scale experiment, prospective test and encoder comparison (GraphST, STAGATE and Tessera-ST); the analysis protocol, byte-identical to its deposit, and its recorded departures; tables and main figures |
| `revision-r1/` | Training-budget, tuning, cluster-number and native-method analyses of Tessera-ST; supplementary figures |
| `current-release/` | Code, saved score tables and run records of the controls audit of Tessera-ST |
| `experiments/`, `tests/`, `scripts/` | Package experiments, tests and helpers |

## Reproduce this study

There are three levels of reproduction. Level 1 needs only the saved results. Levels 2 and 3 refit models.

**Getting the data.** Clone this repository, download the archives of the Figshare deposit and unzip them in the
folder that holds the clone. They unpack into `results/revision-r3/`, `results/revision-r1/`, `data/` and `data-r3/`,
where the scripts of `revision-r3/` and `revision-r1/` look by default. The scripts in `current-release/portable/`
read `current-release/data/` and `current-release/results/` instead. Two kinds of file are not on Figshare:

- the derived inputs of three datasets whose sources state no redistribution licence (mouse spinal cord MERFISH,
  Open-ST head and neck, MIBI-TOF), which Level 3 rebuilds from the public sources;
- per-fit embeddings and model states, which refitting regenerates. The saved predictions and model states of the
  controls audit are in its full archive, version 2026.10.11 of the Zenodo record
  ([doi:10.5281/zenodo.23308077](https://doi.org/10.5281/zenodo.23308077)), reassembled as described in its
  `REASSEMBLE.md`.

**Environment.** Python 3.13 with the versions in `current-release/requirements-analysis.txt`. PyTorch 2.12 with CUDA
is used for the GPU steps; every step also runs on CPU, more slowly. The encoder fits of the prospective analyses
(GraphST, STAGATE and Tessera-ST, `revision-r3/remote/`) ran in a separate environment: Python 3.11.10 and PyTorch
2.5.1 with CUDA 12.4, in the container image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, on two NVIDIA GeForce
RTX 3090 GPUs. `COMPUTE-ENVIRONMENT.md` in the Figshare deposit and every fit record give the exact versions;
calibration, scoring and summaries ran in the Python 3.13 environment above.

**Where the files go.** Override the default locations with the environment variables `TESSERA_DATA`,
`TESSERA_DATA_R3`, `TESSERA_RESULTS`, `TESSERA_R3_OUT`, `TESSERA_VALIDATION`, `TESSERA_R1_OUT` (outputs of
`revision-r1/`), `TESSERA_R1_SUMMARY` (its summary tables) and `TESSERA_LAB_ROOT` (raw anatomical sections). The
figure scripts honour the same variables, write to the folders given by `R3_FIG_OUT`, `R1_PDF_OUT`, `R1_JPG_OUT` and
`R1_QA_OUT`, and use Arial; if Arial is not installed system-wide, set `R1_FONT_DIR` to a folder containing the Arial
TTF files.

### Level 1: regenerate every table and figure from saved results (minutes, no fitting)

With the Figshare archives unzipped next to the clone, run from the clone:

```bash
python revision-r3/analyze_r3.py                              # summary of the prospective study (summary/summary.json)
python revision-r3/make_macros_r3.py; python revision-r3/make_tables_r3.py
python revision-r3/figures/figures_r3.py fig-concept fig-diagnostics fig-construction fig-prospective fig-mechanism fig-encoders fig-noise
export TESSERA_RESULTS=$PWD/current-release/results TESSERA_VALIDATION=$PWD/current-release TESSERA_R1_OUT=$PWD/../results/revision-r1
python revision-r1/analyze_r1.py                              # tables, decision rules and numbers of revision-r1/
```

These commands reproduce the deposited summaries byte for byte, and the plotted values of Figures 1, 2 and 4 to 8.
Figure 3, the supplementary figures and `current-release/portable/verify_saved_results.py` also need the saved
predictions of the controls audit, which are in its full archive
([doi:10.5281/zenodo.23308077](https://doi.org/10.5281/zenodo.23308077)); place them under `current-release/results/`
and run:

```bash
python revision-r3/figures/figures_r3.py fig-maps             # Figure 3
python revision-r1/figures/build_r1_figures.py all            # supplementary figures (needs matplotlib and PyMuPDF)
python current-release/portable/verify_saved_results.py      # original tables, recomputed from the saved predictions
```

| Item | Produced by |
|---|---|
| Main figures, Tables 1 and 2 and the tables of the prospective study | `revision-r3/` scripts above, from `results/revision-r3/` |
| Tables of the calibration analyses | the original analyses, checked by `verify_saved_results.py` |
| Tables of settings and data sources | written from the configuration and the source manifests |
| Tables and figures of the budget, tuning and cluster-number analyses | `revision-r1/analyze_r1.py` and `revision-r1/figures/build_r1_figures.py` |

### Level 2: refit the supported analyses from the derived inputs

The primary analyses of the controls audit take about 2 h on a laptop GPU; the budget, tuning and cluster-number
analyses take longer. The graphs of 200 neighbours need a GPU with about 80 GB of memory, and the breast and
colorectal fits need the raw downloads of Level 3. Some extension outputs cannot be refitted from scratch; they are
kept with the archived results.

The primary analyses:

```bash
python current-release/portable/run_analysis.py primary  --device cuda --output-root OUT/primary
python current-release/portable/run_analysis.py transfer --device cuda --output-root OUT/transfer
python current-release/portable/run_analysis.py her2st   --raw-dir RAW/her2st --output-root OUT/her2st
python current-release/portable/run_analysis.py crc      --output-root OUT/crc
```

The budget, tuning and cluster-number analyses follow `revision-r1/PROTOCOL-R1.md`. Run the tests before any fit:

```bash
python -m pytest revision-r1/test_r1.py                       # the training loop reproduces the primary fits exactly on CPU
python revision-r1/run_budget.py gpu;    python revision-r1/run_budget.py her2st;      python revision-r1/run_budget.py transfer
python revision-r1/run_tuning.py grid-gpu; python revision-r1/run_tuning.py grid-her2st; python revision-r1/run_tuning.py mechanism
python revision-r1/run_k_sweep.py sweep; python revision-r1/run_k_sweep.py harmonize; python revision-r1/run_k_sweep.py refine
python revision-r1/native/prepare_inputs.py                   # then the native methods; see revision-r1/native/VERSIONS.md
python revision-r1/run_tuning.py grid-gpu-wide; python revision-r1/run_tuning.py grid-her2st-wide; python revision-r1/run_tuning.py mechanism-wide
python revision-r1/run_budget.py early; python revision-r1/run_budget.py her2st-seeds
python revision-r1/run_k_sweep.py agreement
python revision-r1/analyze_r1.py
```

The last three command lines run the exploratory extensions A1 (graphs of 50 and 100 neighbours) and A3 (earlier
checkpoints, ten breast seeds) of the protocol, and A4 (partition agreement at the reference cluster number, from
saved embeddings, about a minute); A1 and A3 take several more hours. Extension A2, the 200-neighbour lung graphs,
needs a GPU with about 80 GB of memory. `revision-r1/remote/setup_box.sh` prepares such a machine from a commit of
this repository and `revision-r1/remote/run_a2.sh` runs the modes `hwcheck-a2`, `grid-gpu-a2` and `mechanism-a2` of
`run_tuning.py`.

Breast (HER2ST) fits run on one CPU thread, so they are deterministic. GPU fits are not bitwise deterministic, so
refitted scores can differ slightly from the saved ones.

### Level 3: rebuild the derived inputs from the public sources

The public datasets and their repository identifiers are recorded in `current-release/provenance/upstream-inputs.json`
and in the download receipts of the Figshare deposit. Each acquired file is checked against its recorded size and
SHA-256:

```bash
python current-release/portable/acquire.py her2st --source-dir RAW/manual-her2st --destination RAW/her2st
python current-release/portable/acquire.py crc    --source-dir RAW/manual-crc    --destination RAW/crc
python current-release/portable/run_analysis.py prepare --lab-root RAW/sources --output-root OUT/inputs
```

The prospective cohorts are fetched and prepared by `revision-r3/cohorts/` (next section).

## Prospective analyses

The label diagnostics, the construction-scale experiment, the prospective test and the encoder comparison are in
`revision-r3/`. The protocol is `revision-r3/PROTOCOL-R3.md`, byte-identical to its deposit, and every
departure from it is listed in `revision-r3/PROTOCOL-R3-DEVIATIONS.md`. Results are written under
`results/revision-r3/` (override with `TESSERA_R3_OUT`).

1. **Calibration on the 24 calibration datasets** (CPU): `run_w1.py` (label diagnostics and the control grid),
   `run_w1b.py` (lung niches rebuilt at known construction scales), `run_w2.py leiden` and `run_w2.py seeds` (clustering
   rule and seed spread), `run_w3.py` (component removals and propagation depth), then `prepare_freeze.py`, which fixed
   the scale rule and the margins before any prospective cohort was downloaded.
2. **Prospective cohorts** (CPU): `cohorts/fetch_r3.py` downloads the public records with receipts; `cohorts/prep_spinal.py`,
   `prep_colorectal.py` and `prep_wu.py` write the derived inputs under `data-r3/`; `run_w6_local.py` computes their
   diagnostics and control grid; `run_w7_secondary.py` and `run_w8_selfloop.py` run the secondary analyses.
3. **Encoders** (GPU): `remote/setup_box.sh` prepares a machine; `remote/run_box.sh` fits the stage-1 grids of
   GraphST, STAGATE and Tessera-ST; `remote/resume2_wp4.sh` then scores them, selects each unit's configuration on the
   other units, fits every component removal at five seeds, scores everything under K-means and Leiden, and computes
   the parameter-free counterparts. Each fit is its own process and leaves a record with its input fingerprint;
   `remote/verify_w4.py` checks records, embedding hashes and the stage-2 plan.
4. **Summaries, tables and figures** (CPU, minutes): `analyze_r3.py` (writes `summary/summary.json`),
   `make_macros_r3.py`, `make_tables_r3.py` and `figures/figures_r3.py`; `report_p3.py` prints the encoder comparison.

Tests: `test_r3.py`, `external/test_external_r3.py`, `external/test_tessera_adapter_r3.py`,
`cohorts/test_cohorts_r3.py` and `figures/test_figures_r3.py`. Two practical notes: the score tables are read with
`float_precision="round_trip"`, because pandas' default float parser crashed on some of their values; and scoring and
the counterparts run as independent shard processes (`--shard i --nshards N`) rather than in a Python worker pool.

## Earlier versions

Every version of the code archive is listed under the concept record
[doi:10.5281/zenodo.23101190](https://doi.org/10.5281/zenodo.23101190). Earlier versions also hold the full analysis
archives with retained arrays and model states; the controls audit is version 2026.10.11
([doi:10.5281/zenodo.23308077](https://doi.org/10.5281/zenodo.23308077)), and the first public release of the
software is [doi:10.5281/zenodo.23101191](https://doi.org/10.5281/zenodo.23101191).

The root `src/` implementation is byte-identical to the archived implementation. The neural core and the field-aware
graph and data adapters have distinct provenance, documented in
[the comparison record](current-release/provenance/historical-core-versus-adapters.json).

## Licence

Author-owned code is MIT; author-owned research content is CC BY 4.0. [Licensing](LICENSING.md) and
[source notices](NOTICE.md) preserve third-party terms. Breast displays use author-generated coordinate maps; no 10x
breast H&E image or background is redistributed. The separate dataset-licensed CRC images retain their attribution.

## Citation

Please cite the article and the records above; `CITATION.cff` gives the citation of this code archive.
