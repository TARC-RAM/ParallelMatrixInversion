# Public SuiteSparse dataset acquisition and experiment status

This directory contains a separate public-source experiment; synthetic datasets and prior results were not modified.

## Source and screening

- Official index: `https://sparse.tamu.edu/files/ssstats.csv` (local preserved copy `ssstats.csv`; SHA-256 is in `acquisition_state.json`).
- Metadata documentation: `https://sparse.tamu.edu/statistics`; acquisition documentation: `https://sparse.tamu.edu/interfaces`.
- The official index has 2,904 collection entries. This sweep identified 525 real, square matrices of dimension 8–4096 as the metadata-level pool. It does not require symmetry or positive definiteness.
- Automated screening downloaded archives from the documented Matrix Market endpoint, preserved the archives and selected original Matrix Market values, validated dimensions/finiteness, estimated the 1-norm condition number (sparse LU plus `onenormest` for sparse input), rejected singular/ill-conditioned/hardware-incompatible inputs, converted the dense input and applied the native Sequential verification gate. The fixed native tolerance was not changed.
- At acquisition target: 100 distinct converted payloads passed Sequential screening; 114 candidates had explicit rejections. The remaining candidate pool was not exhausted because the target was reached. The exact accepted and rejected records are in `dataset_manifest.csv` and `rejections.csv`.
- Accepted dimensions span all seven categories: 8–64 (12), 65–128 (14), 129–256 (17), 257–512 (10), 513–1024 (19), 1025–2048 (19), 2049–4096 (9). Converted dense size is 1,536,471,288 bytes total; six matrices exceed 100 MB; largest dimension 4096 and largest input 134,217,744 bytes.
- Exact duplicate dense payloads were detected and excluded; accepted manifest hashes are unique.

## 1138_bus numerical investigation

`1138_bus` is finite and exactly symmetric. Its 2-norm condition estimate is 8,572,645.5864; its 1-norm condition estimate is 12,284,163.73. Its extremal eigenvalues are approximately 0.00351686 and 30148.7944, so it is positive definite but moderately conditioned rather than singular. The implementation used 12 partial-pivot row swaps; its smallest selected pivot was approximately 0.3024, well above the `1e-12` pivot cutoff.

An independent SciPy inverse had maximum absolute full-residual component `3.64e-12` and infinity-norm residual `2.12e-9`; normalized by `||A||inf * ||X||inf + 1`, that residual is `1.73e-16`. Replaying the Gauss–Jordan operations in FP64 produced maximum inverse-component difference from SciPy of `5.16e-12`, maximum full-residual component `9.09e-12`, and normalized infinity residual `5.04e-16`. Yet the fixed 16-probe absolute residual was `6.984919309616089e-10` in the native run. Applying the same sign probes to the SciPy inverse also yields an absolute projected residual about `1.75e-10`.

This evidence points to the absolute projected residual’s sensitivity to matrix scaling and accumulated dot-product rounding—not a pivot failure or a materially inaccurate inverse. Because both inverses exceed the existing `1e-10` projected threshold, this matrix remains excluded; no tolerance was loosened. A future criterion would need to be explicitly justified, normalized and applied consistently rather than retroactively changing this run.

## Compatibility and benchmark

A seven-dataset cross-configuration validation sampled one accepted matrix per dimension band. All 119 planned configuration trials (Sequential 1; OpenMP/MPI 1,2,4,6,8,12; CUDA 32,64,128,256) passed, including the 3600- and 2000-dimensional cases. This is a representative compatibility check, not a claim that every accepted dataset has completed every configuration.

The full benchmark plan is 8,092 trials: 88 datasets below 2048 with five repetitions and 12 datasets at/above 2048 with three repetitions, across 17 configurations. The persistent full-run journal is `benchmark.sqlite3`; its progress log is `logs/benchmark.log`. It is running independently of prior synthetic result directories. CSVs and final performance graphs must only be declared complete after the journal finishes and exported rows are checked against the database.

## References

- T. A. Davis and Y. Hu, “The University of Florida Sparse Matrix Collection,” *ACM Transactions on Mathematical Software*, 38(1), Article 1, 2011. DOI: 10.1145/2049662.2049663.
- SuiteSparse Matrix Collection, official collection index and download interface: https://sparse.tamu.edu/ (accessed for this experiment; cite individual group/name entries from `dataset_manifest.csv`).
