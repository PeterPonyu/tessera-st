# E4 native-method environment

Conda environment `tessera-native`

- Python: 3.11.18
- Platform: Linux-7.0.0-42-generic-x86_64-with-glibc2.43
- PyTorch CUDA runtime: 12.8; GPU: NVIDIA GeForce RTX 5090 Laptop GPU
- R version 4.5.3 (2026-03-11); R package mclust 6.1.1 (conda-forge)

| Package | Version |
|---|---|
| torch | 2.8.0 |
| numpy | 2.2.6 |
| scipy | 1.16.2 |
| pandas | 2.3.3 |
| scikit-learn | 1.6.1 |
| scanpy | 1.11.4 |
| anndata | 0.12.3 |
| leidenalg | 0.10.2 |
| igraph | 0.11.9 |
| python-igraph | 0.11.9 |
| POT | 0.9.6.post1 |
| umap-learn | 0.5.9.post2 |
| scikit-misc | 0.5.1 |
| numba | 0.68.1 |
| h5py | 3.15.1 |
| rpy2 | 3.5.17 |
| tqdm | 4.68.3 |
| GraphST | 1.1.1 |
| pybanksy | 1.3.5 |

## Third-party method sources

- GraphST: PyPI GraphST==1.1.1 (wheel GraphST-1.1.1-py3-none-any.whl, sha256 3d384ac093a20cb928c6e804751b7bf3bc99c545453744098acfa392a36231f3); https://github.com/JinmiaoChenLab/GraphST
- BANKSY (pybanksy): https://github.com/prabhakarlab/Banksy_py.git commit 9278996c39e376277d57ef95278000447ba6c57c (2026-07-03 18:47:22 -0700), installed with pip from the clone at results/revision-r1/E4/third_party/Banksy_py/src (sparse checkout: source only, no data)
- CASTLE: https://github.com/Cui-STT-Lab/CASTLE.git commit ea57f933607578f47d619314029ecbdf7ad2f55e (2026-07-26 21:35:32 +0800); no installer in the repository, imported as package `CASTLE` from results/revision-r1/E4/third_party/CASTLE (GPL-3.0; not copied into this repository)

## Pins

- r-mclust 6.1.1 (conda-forge). mclust >= 6.1.2 names columns from deparse(call$data), which fails when the matrix arrives through rpy2 without column names, as in GraphST.utils.mclust_R
- rpy2 3.5.17 (PyPI sdist built against the environment's R). rpy2 3.6 raises on numpy2ri.activate(), which GraphST.utils.mclust_R calls
