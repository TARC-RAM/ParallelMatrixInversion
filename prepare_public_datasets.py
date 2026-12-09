"""Convert public Matrix Market sources to PMINV001 without changing matrix values.

Input CSV columns: dataset_id,name,source,webpage,download_url,license,path
Requires scipy. Original files are copied into originals/ and never modified.
"""
import argparse
import csv
import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np
from scipy.io import mmread
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator, onenormest, splu

MAGIC = b"PMINV001"
HEADER = struct.Struct("<8sII")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def convert(rows, output, max_dimension):
    output.mkdir(parents=True, exist_ok=True)
    originals = output / "originals"
    converted = output / "converted"
    originals.mkdir(exist_ok=True)
    converted.mkdir(exist_ok=True)
    records, rejected = [], []
    for row in rows:
        src = Path(row["path"]).resolve()
        entry = {**row, "local_original": str((originals / src.name).resolve())}
        try:
            if not src.is_file():
                raise ValueError("source file not found")
            saved = originals / f'{row["dataset_id"]}-{src.name}'
            shutil.copy2(src, saved)
            mat = mmread(saved)
            if getattr(mat, "ndim", 2) != 2 or mat.shape[0] != mat.shape[1]:
                raise ValueError(f"not square: {mat.shape}")
            n = int(mat.shape[0])
            if n < 2 or n > max_dimension:
                raise ValueError(f"dimension {n} outside configured hardware limit")
            # mmread applies Matrix Market symmetry expansion and sums duplicate coordinates.
            dense = mat.toarray() if issparse(mat) else np.asarray(mat)
            if np.iscomplexobj(dense) or not np.isfinite(dense).all():
                raise ValueError("complex or non-finite values")
            dense = np.asarray(dense, dtype="<f8", order="C")
            if not np.isfinite(dense).all():
                raise ValueError("values overflowed binary64")
            # Sparse LU is an efficient general-matrix singularity screen; a
            # 1-norm inverse estimate avoids cubic dense SVD/eigenvalue work.
            sparse = mat.tocsr().astype(np.float64) if issparse(mat) else None
            try:
                if sparse is not None:
                    sparse.sum_duplicates(); sparse.eliminate_zeros()
                    lu = splu(sparse.tocsc())
                    invop = LinearOperator(sparse.shape, matvec=lu.solve,
                        rmatvec=lambda v: lu.solve(v, "T"), matmat=lu.solve)
                    cond = float(__import__("scipy").sparse.linalg.norm(sparse, ord=1)) * float(onenormest(invop))
                else:
                    cond = float(np.linalg.cond(dense, 1))
                assessment = "unstable" if not np.isfinite(cond) or cond > 1e12 else "candidate"
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                cond = float("inf")
                assessment = "singular"
            out = converted / f'{row["dataset_id"]}.bin'
            with out.open("wb") as f:
                f.write(HEADER.pack(MAGIC, n, 0))
                dense.tofile(f)
            nnz = int(np.count_nonzero(dense))
            records.append({**entry, "dataset_id": row["dataset_id"], "name": row["name"],
                "source": row["source"], "webpage": row["webpage"], "download_url": row["download_url"],
                "license": row["license"], "original_sha256": sha256(saved), "dimension": n,
                "nnz": nnz, "density": nnz / (n*n), "original_size_bytes": saved.stat().st_size,
                "converted_size_bytes": out.stat().st_size, "classification": "Matrix Market",
                "invertibility": assessment, "condition_estimate_2norm": cond,
                "converted_path": str(out.resolve()), "converted_sha256": sha256(out),
                "validation_status": "screened_candidate" if assessment == "candidate" else assessment})
            if assessment != "candidate":
                rejected.append({"dataset_id": row["dataset_id"], "reason": assessment,
                                 "dimension": n, "condition_estimate_2norm": cond})
        except Exception as exc:
            rejected.append({"dataset_id": row.get("dataset_id", ""), "reason": str(exc)})
    # Keep rich provenance separately, and emit a strict runner-compatible manifest.
    (output / "dataset_manifest.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    runner_entries = []
    for r in records:
        if r["validation_status"] != "screened_candidate":
            continue
        runner_entries.append({"dataset_id": r["dataset_id"], "dimension": r["dimension"], "seed": 0,
            "path": str(Path(r["converted_path"]).relative_to(output.resolve())).replace("\\\\", "/"),
            "size_bytes": r["converted_size_bytes"], "sha256": r["converted_sha256"]})
    (output / "benchmark_manifest.json").write_text(json.dumps(
        {"format": "PMINV001", "smoke": False, "datasets": runner_entries}, indent=2) + "\n", encoding="utf-8")
    with (output / "dataset_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader(); w.writerows(records)
    with (output / "rejections.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset_id", "reason", "dimension", "condition_estimate_2norm"])
        w.writeheader(); w.writerows(rejected)
    return records, rejected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path, help="CSV catalog of downloaded Matrix Market inputs")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-dimension", type=int, default=4096)
    a = p.parse_args()
    with a.catalog.open(newline="", encoding="utf-8-sig") as f:
        records, rejected = convert(list(csv.DictReader(f)), a.output, a.max_dimension)
    print(f"Screened {len(records)} matrices; {sum(r['validation_status']=='screened_candidate' for r in records)} candidates; {len(rejected)} rejected")

if __name__ == "__main__":
    main()
