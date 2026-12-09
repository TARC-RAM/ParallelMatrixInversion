# ParallelMatrixInversion

Parallel Gauss-Jordan matrix inversion with Sequential, OpenMP, MPI, and CUDA implementations.

## Build and test

See the project README in the working tree for the Visual Studio build instructions. Install the packages in `requirements.txt`.

## Public datasets

The SuiteSparse Matrix Collection sources and their original compressed Matrix Market archives are included in `data/bundle-parts/`. `data/dataset_manifest.csv` records dimensions, checksums, source URLs, and attribution. The archives are distributed under CC BY 4.0; see `data/ATTRIBUTION.md`.

Download, extract, convert, and screen locally:

```powershell
python download_github_datasets.py --output datasets/public-download --sequential build/x64/Release/Sequential.exe
```

This script verifies the reassembled archive checksum and retains the original archives. It creates PMINV001 converted inputs and a runner manifest. Do not use the public repository to claim benchmark results; completed measurements are exported separately after SQLite/CSV reconciliation.
