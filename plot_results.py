"""Export benchmark observations and render high-resolution comparison plots."""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter

from benchmark import CONFIGS


def summarize(rows):
    groups = defaultdict(list)
    baselines = defaultdict(dict)
    for row in rows:
        groups[row["dataset_id"], row["implementation"], row["workers"]].append(row)
        if row["implementation"] == "Sequential" and row["execution_status"] == "ok":
            baselines[row["dataset_id"]][row["repetition"]] = row["seconds"]
    summary = []
    for (dataset_id, implementation, workers), group in groups.items():
        first = group[0]
        good = [r for r in group if r["execution_status"] == "ok"]
        baseline = baselines[dataset_id]
        matched = [(baseline[r["repetition"]], r["seconds"]) for r in good if r["repetition"] in baseline]
        speedup = mean(a for a, _ in matched) / mean(b for _, b in matched) if matched else None
        summary.append(dict(dataset_id=dataset_id, dimension=first["dimension"], size_bytes=first["size_bytes"],
                            seed=first["seed"], implementation=implementation, workers=workers,
                            comparison=first["comparison"], scalability=first["scalability"],
                            recorded=len(group), passed=len(good), paired=len(matched),
                            mean_seconds=mean(r["seconds"] for r in good) if good else None,
                            speedup=speedup, efficiency=speedup / workers if speedup is not None and
                            (implementation == "MPI" or (implementation == "OpenMP" and workers > 1))
                            else None))
    return summary


def export_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def series(rows, xs, x_key, metric):
    values = defaultdict(list)
    for row in rows:
        if row[metric] is not None:
            values[row[x_key]].append(row[metric])
    return [mean(values[x]) if values[x] else float("nan") for x in xs]


def chart(output, filename, title, x_label, y_label, lines, x_sizes=False,
          y_log=False, efficiency=False, reference=None, coverage="", empty_label="No verified measurements",
          dataset_labels=None):
    with plt.style.context("seaborn-v0_8-colorblind"), plt.rc_context({
            "font.size": 11, "axes.titlesize": 15, "axes.spines.top": False,
            "axes.spines.right": False, "legend.frameon": False}):
        figsize = (max(8.3, 0.18 * len(dataset_labels)), 6.0) if dataset_labels else (8.3, 5.2)
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        for index, (label, xs, ys) in enumerate(lines):
            ax.plot(xs, ys, label=label, marker=("o", "s", "^", "D")[index % 4], lw=1.6, ms=4)
        if reference is not None and lines:
            xs = lines[0][1]
            ax.plot(xs, [reference(x) for x in xs], color="0.4", linestyle="--", lw=1, label="Reference")
        if dataset_labels:
            ax.set_xticks(range(len(dataset_labels)), dataset_labels, rotation=90, fontsize=7)
            ax.set_xlim(-0.5, len(dataset_labels) - 0.5)
        elif x_sizes:
            ax.set_xscale("log", base=2)
            ticks = [x for x in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
                     if lines and min(lines[0][1]) <= x <= max(lines[0][1])]
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(ScalarFormatter())
        elif lines:
            ax.set_xticks(lines[0][1])
        if y_log:
            ax.set_yscale("log", nonpositive="mask")
        if efficiency:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set(title=title, xlabel=x_label, ylabel=y_label)
        ax.grid(axis="y", alpha=0.25)
        if lines:
            ax.legend(loc="best")
        if not any(y == y for _, _, ys in lines for y in ys):
            ax.text(0.5, 0.5, empty_label, transform=ax.transAxes,
                    ha="center", bbox=dict(facecolor="white", edgecolor="none"))
        if coverage:
            fig.supxlabel(coverage, fontsize=9, color="0.35")
        fig.savefig(output / filename, dpi=350, facecolor="white")
        plt.close(fig)


def plot(database, output):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        metadata = json.loads(db.execute("SELECT metadata FROM session WHERE id=1").fetchone()[0])
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute("""SELECT * FROM executions
                    ORDER BY dimension, dataset_id, implementation, workers, repetition""")]
    if not rows:
        raise ValueError("No completed benchmark outcomes")
    summary = summarize(rows)
    output.mkdir(parents=True, exist_ok=True)
    export_csv(output / "executions.csv", rows)
    export_csv(output / "summary.csv", summary)
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    fixed = metadata["fixed"]
    counts_by_impl = {impl: tuple(sorted(map(int, configs)))
                      for impl, configs in metadata["capabilities"].items()}
    serial_openmp = counts_by_impl["OpenMP"] == (1,)
    smoke = metadata["smoke"]
    from generate_datasets import suite
    plan = sorted(suite(smoke))
    dimensions = sorted({n for n, _ in plan})
    dataset_ids = [f"n{n:04d}-{variant}" for n, variant in plan]
    expected = len(dataset_ids)
    prefix = "Smoke run · " if smoke else ""
    for metric, filename_stem, label in (
        ("mean_seconds", "time", "Mean inversion time (s)"),
        ("speedup", "speedup", "Speedup vs. Sequential"),
    ):
        size_lines, dataset_lines, coverage = [], [], []
        subject = "Execution time" if metric == "mean_seconds" else "Speedup"
        for impl in CONFIGS:
            chosen = [r for r in summary if r["comparison"] and r["implementation"] == impl]
            label_name = "OpenMP.exe (serial)" if impl == "OpenMP" and serial_openmp else f"{impl} ({fixed[impl]})"
            size_lines.append((label_name, dimensions, series(chosen, dimensions, "dimension", metric)))
            dataset_lines.append((label_name, range(expected), series(chosen, dataset_ids, "dataset_id", metric)))
            coverage.append(f"{impl} {sum(r[metric] is not None for r in chosen)}/{expected}")
        coverage_text = "Datasets contributing: " + "  ·  ".join(coverage)
        chart(output, f"{filename_stem}_vs_size.png", prefix + f"{subject} by matrix size",
              "Matrix dimension N (N × N)", label, size_lines, x_sizes=True, y_log=True, coverage=coverage_text)
        chart(output, f"{filename_stem}_by_dataset.png", prefix + f"{subject} across all {expected} datasets",
              "Dataset ID (ordered by dimension, then variant)", label, dataset_lines,
              y_log=True, coverage=coverage_text, dataset_labels=dataset_ids)

    for impl, metric, filename, title, y_label, x_label, reference in (
        ("OpenMP", "speedup", "openmp_scalability.png", "OpenMP strong scaling", "Speedup vs. Sequential", "Threads", lambda x: x),
        ("MPI", "speedup", "mpi_scalability.png", "MPI strong scaling", "Speedup vs. Sequential", "Local processes", lambda x: x),
        ("CUDA", "mean_seconds", "cuda_block_size.png", "CUDA block size performance", "Mean inversion time (s)", "Threads per block", None),
        ("OpenMP", "efficiency", "openmp_efficiency.png", "OpenMP parallel efficiency", "Efficiency", "Threads", lambda _: 1),
        ("MPI", "efficiency", "mpi_efficiency.png", "MPI parallel efficiency", "Efficiency", "Local processes", lambda _: 1),
    ):
        chosen = [r for r in summary if r["scalability"] and r["implementation"] == impl]
        if impl == "OpenMP" and serial_openmp:
            chart(output, filename, prefix + title, x_label, y_label, [],
                  empty_label="Not applicable: OpenMP.exe runs serially")
            continue
        counts = counts_by_impl[impl]
        lines = []
        for n in ((32, 320) if smoke else (32, 256, 1024)):
            lines.append((f"N = {n}", counts, series([r for r in chosen if r["dimension"] == n], counts,
                                                     "workers", metric)))
        chart(output, filename, prefix + title, x_label, y_label, lines,
              y_log=impl == "CUDA", efficiency=metric == "efficiency", reference=reference,
              coverage="Gaps indicate configurations with no eligible measurements.")
    print(f"Saved observations, summaries, environment and nine PNGs in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        plot(args.database, args.output)
    except (OSError, ValueError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Plot error: {error}\n")


if __name__ == "__main__":
    main()
