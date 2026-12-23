# Tessera-ST: matched neighbourhood controls and label diagnostics for spatial encoders

This repository holds Tessera-ST, a gated graph encoder for spatial molecular data, and the code of the article
*Matched neighbourhood controls and annotation diagnostics for attributing the gains of spatial encoders* by Zeyu Fu,
Tianfei Ran and Jie Li. The study asks what a learned spatial encoder adds beyond
averaging each observation with its neighbours, and how much the construction of a reference annotation decides that
comparison before any method is run.

## Analysis code, data and archives

- **Analysis code:** the branch [`revision-r3`](https://github.com/PeterPonyu/tessera-st/tree/revision-r3) (this version
  is tag [`2026.12.05.2`](https://github.com/PeterPonyu/tessera-st/tree/2026.12.05.2)), whose README gives the commands for
  each step: label diagnostics of reference annotations, the construction-scale experiment, the prospective test, and
  the comparison of GraphST, STAGATE and Tessera-ST with parameter-free propagation on their own graphs.
- **Code archive:** [doi:10.5281/zenodo.23101190](https://doi.org/10.5281/zenodo.23101190), which resolves to the latest
  version (identical to the latest analysis tag). Earlier versions of the record also hold the complete earlier analysis
  archives.
- **Data:** derived inputs, results, fit records and the source data of every figure and table, on Figshare at
  [doi:10.6084/m9.figshare.35231782](https://doi.org/10.6084/m9.figshare.35231782).
- **Analysis protocol** for the prospective cohorts, deposited before their expression data were downloaded:
  [doi:10.5281/zenodo.24303149](https://doi.org/10.5281/zenodo.24303149).

## This branch

- `src/tessera_st/`: the evaluated Tessera-ST implementation (gated message passing, contrastive objective and data
  adapters), with tests in `tests/`.
- `experiments/`: exploratory benchmark code from the development of Tessera-ST, including an unpublished
  label-contiguity analysis that the study does not rely on.
- `DESIGN.md`, `BASELINE_REFERENCES.md` and `ALLOWED_BASELINE_CONTEXTS.md`: design notes and the clean-room boundary
  for the baseline methods, which are run from their own repositories through adapters.
- `pages-landing/`: the project page (https://peterponyu.github.io/tessera-st/), plain HTML, CSS and JavaScript without a build.
  `mosaic.js` computes the made-up tissue and `page.js` draws it; the drawings hold no data. `pages-gateway-tests/` holds its
  browser tests.

## Licence

Author-owned code is MIT licensed ([LICENSE](LICENSE)); author-written text, tables and result aggregates are
CC BY 4.0. This branch contains no third-party measurements, annotations or images. The analysis branch and the data
deposit record the source, licence and attribution of the data they contain ([LICENSING.md](LICENSING.md)).
