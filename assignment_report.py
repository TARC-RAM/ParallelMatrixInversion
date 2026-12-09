"""Export the full-sweep assignment journal as CSVs and eleven PNG/PDF figure pairs."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sqlite3
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, PercentFormatter, ScalarFormatter

from benchmark import ASSIGNMENT_CONFIGS, LARGE_REPETITION_DIMENSION, assignment_experiments, read_manifest

COLORS = {"Sequential": "#222222", "OpenMP": "#0072B2", "MPI": "#D55E00", "CUDA": "#009E73"}
MARKERS = ("o", "s", "^", "D", "v", "P")
STYLES = ("-", "--", "-.", ":", (0, (6, 2, 1, 2)), (0, (1, 1)))
FIGURES = (
    ("01_execution_time", "Execution time comparison", "mean_seconds", None),
    ("02_speedup", "Speedup comparison", "speedup", None),
    ("03_openmp_time", "OpenMP inversion time by thread count", "mean_seconds", "OpenMP"),
    ("04_openmp_speedup", "OpenMP speedup by thread count", "speedup", "OpenMP"),
    ("05_openmp_efficiency", "OpenMP parallel efficiency", "efficiency_pct", "OpenMP"),
    ("06_mpi_time", "MPI: time by process count", "mean_seconds", "MPI"),
    ("07_mpi_speedup", "MPI: speedup by process count", "speedup", "MPI"),
    ("08_mpi_efficiency", "MPI: efficiency by process count", "efficiency_pct", "MPI"),
    ("09_cuda_time", "CUDA: time by block configuration", "mean_seconds", "CUDA"),
    ("10_cuda_speedup", "CUDA: speedup by block configuration", "speedup", "CUDA"),
    ("11_verification_error", "Numerical verification error comparison", "max_verification_error", None),
)
YLABELS = {"mean_seconds": "Mean inversion time (s)", "speedup": "Speedup vs. Sequential (×)",
           "efficiency_pct": "CPU parallel efficiency (%)", "max_verification_error": "Max verified residual (dimensionless)"}


def export_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def timing_stats(values, suffix):
    return {f"{name}_{suffix}": fn(values) if len(values) >= minimum else None
            for name, fn, minimum in (("mean", mean, 1), ("min", min, 1), ("max", max, 1),
                                      ("median", median, 1), ("stdev", stdev, 2))}


def summarize(entries, rows, repetitions, large_repetitions, fixed):
    keys = ("dataset_id", "implementation", "workers", "repetition")
    indexed = {tuple(row[k] for k in keys): row for row in rows}
    plan = list(assignment_experiments(entries, repetitions, large_repetitions))
    if len(indexed) != len(rows) or indexed.keys() - {(e["dataset_id"], impl, workers, rep)
                                                      for e, impl, workers, rep, *_ in plan}:
        raise ValueError("Journal contains duplicates or trials outside the assignment plan")
    groups = defaultdict(list)
    for e, impl, workers, rep, *_ in plan:
        group = (e["dataset_id"], impl, workers)
        groups[group].append(indexed.get((*group, rep)))
    baselines = {}
    summaries = []
    for dataset in entries:
        dataset_id = dataset["dataset_id"]
        for impl, counts in ASSIGNMENT_CONFIGS.items():
            for workers in counts:
                group = groups[dataset_id, impl, workers]
                statuses = Counter(r["execution_status"] if r is not None else "pending" for r in group)
                verified = [r for r in group if r is not None and r["execution_status"] == "ok"
                            and r["verification_status"] == "passed"]
                times = [r["seconds"] for r in verified]
                total_times = [r["total_seconds"] for r in verified if r.get("total_seconds") is not None]
                if statuses["ok"] != len(verified) or any(not math.isfinite(t) or t <= 0 for t in times):
                    raise ValueError("Journal reports success without a verified, positive timing")
                if impl == "Sequential":
                    baselines[dataset_id] = {r["repetition"]: r["seconds"] for r in verified}
                baseline = baselines[dataset_id]
                pairs = [(baseline[r["repetition"]], r["seconds"]) for r in verified
                         if r["repetition"] in baseline]
                baseline_matched = mean(a for a, _ in pairs) if pairs else None
                target_matched = mean(b for _, b in pairs) if pairs else None
                speedup = baseline_matched / target_matched if pairs else None
                actual = {r["actual_workers"] for r in verified if r.get("actual_workers") is not None}
                if actual - {workers}:
                    raise ValueError("Verified records disagree with requested resources")
                active = [r["elimination_workers"] for r in verified if r.get("elimination_workers")]
                summaries.append(dict(dataset_id=dataset_id, dimension=dataset["dimension"],
                                      size_bytes=dataset["size_bytes"], seed=dataset["seed"], implementation=impl,
                                      requested_workers=workers, workers=workers,
                                      actual_workers=next(iter(actual), None),
                                      min_elimination_workers=min(active, default=None),
                                      max_elimination_workers=max(active, default=None),
                                      representative=workers == fixed[impl],
                                      planned=len(group), recorded=len(group) - statuses["pending"],
                                      verified=len(verified), pending=statuses["pending"], unsupported=statuses["unsupported"],
                                      timeouts=statuses["timeout"], failed=sum(n for s, n in statuses.items() if s not in
                                                                               {"ok", "unsupported", "pending", "timeout"}),
                                      **timing_stats(times, "seconds"), **timing_stats(total_times, "total_seconds"),
                                      paired=len(pairs), sequential_matched_mean_seconds=baseline_matched,
                                      parallel_matched_mean_seconds=target_matched, sequential_verified=len(baseline),
                                      speedup=speedup, efficiency_pct=100 * speedup / workers if speedup is not None and
                                      impl in ("OpenMP", "MPI") else None,
                                      verification_method=verified[0]["verification_method"] if verified else None,
                                      max_verification_error=max(r["verification_error"] for r in verified) if verified else None))
    return summaries, len(plan)


def series_specs(backend, metric, fixed):
    if backend:
        return [(backend, n) for n in ASSIGNMENT_CONFIGS[backend]]
    return [(impl, fixed[impl]) for impl in ASSIGNMENT_CONFIGS if impl != "Sequential" or metric != "speedup"]


def series_label(impl, workers, backend):
    resource = {"Sequential": "thread", "OpenMP": "thread", "MPI": "rank", "CUDA": "threads/block"}[impl]
    if impl != "CUDA" and workers != 1:
        resource += "s"
    return f"{'' if backend else impl + ' · '}{workers} {resource}"


def dimension_stats(summaries, impl, workers, metric):
    values = defaultdict(list)
    for row in summaries:
        if row["implementation"] == impl and row["workers"] == workers and row[metric] is not None:
            values[row["dimension"]].append(row[metric])
    aggregate = max if metric == "max_verification_error" else mean
    return {n: (aggregate(ys), min(ys), max(ys), len(ys)) for n, ys in values.items()}


def draw(output, entries, summaries, fixed, figure_spec, incomplete):
    name, title, metric, backend = figure_spec
    series = series_specs(backend, metric, fixed)
    dimensions = sorted({e["dimension"] for e in entries})
    stats_by_series = {(impl, workers): dimension_stats(summaries, impl, workers, metric)
                       for impl, workers in series}
    covered = sorted({n for stats in stats_by_series.values() for n in stats})
    clipped = bool(covered and (covered[0], covered[-1]) != (dimensions[0], dimensions[-1]))
    # Keep internal gaps but remove unmeasured tails in a partial snapshot.
    visible = [n for n in dimensions if not covered or covered[0] <= n <= covered[-1]]
    with plt.style.context("seaborn-v0_8-whitegrid"), plt.rc_context({
        "font.size": 10, "axes.titlesize": 12, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(6.65, 4.3))
        fig.subplots_adjust(left=0.135, right=0.98, bottom=0.20, top=0.75)
        suffix = " — partial coverage" if incomplete else ""
        fig.suptitle(f"{title}{suffix}", y=0.97, fontsize=12, weight="bold")
        plotted = False
        show_range = backend is None and metric in ("mean_seconds", "speedup")
        for impl, workers in series:
            stats = stats_by_series[impl, workers]
            style = ASSIGNMENT_CONFIGS[impl].index(workers) if backend else list(COLORS).index(impl)
            coverage = sum(s[3] for s in stats.values())
            plotted |= bool(stats)
            ax.plot(visible, [stats[n][0] if n in stats else math.nan for n in visible],
                    color=COLORS[impl], linestyle=STYLES[style], marker=MARKERS[style],
                    linewidth=1.25, markersize=3.5,
                    label=f"{series_label(impl, workers, backend)} [{coverage}/{len(entries)}]")
            if show_range:
                for n, (_, low, high, count) in stats.items():
                    if count > 1:
                        ax.vlines(n, low, high, color=COLORS[impl], linewidth=1, alpha=0.35)
        ax.set_xscale("log", base=2)
        ax.set_xlim(visible[0] / 1.10, visible[-1] * 1.10)
        ticks = [n for n in visible if n & (n - 1) == 0]
        if len(visible) <= 6:
            ticks = visible
        elif len(ticks) > 8:
            ticks = sorted({*ticks[::2], ticks[-1]})
        ax.set_xticks(ticks or (visible[0], visible[-1]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="x", visible=False)
        ax.set(xlabel="Matrix dimension N (N × N)", ylabel=YLABELS[metric])
        if metric in ("mean_seconds", "speedup") and (plotted or metric == "speedup"):
            ax.set_yscale("log")
        if metric == "efficiency_pct":
            ax.set_yscale("symlog", linthresh=1)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        if metric in ("speedup", "efficiency_pct"):
            ax.axhline(1 if metric == "speedup" else 100, color="0.45", linestyle=":", linewidth=1)
        if metric == "max_verification_error":
            ax.set_yscale("symlog", linthresh=1e-16)
            ax.axhline(1e-10, color="0.45", linestyle=":", linewidth=1)
            if visible[-1] > 256:
                ax.axvspan(256, visible[-1] * 1.10, color="0.4", alpha=0.09, zorder=0)
                ax.set_xlim(visible[0] / 1.10, visible[-1] * 1.10)
        if not plotted:
            ax.text(0.5, 0.62, "No verified measurements", transform=ax.transAxes, ha="center")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00),
                  ncols=2 if len(series) == 4 and not backend else 3,
                  fontsize=8, columnspacing=1.1)
        note = ("[datasets contributing / planned]; unmeasured tails omitted (see CSV)."
                if clipped else "[datasets contributing / planned]; gaps have no eligible measurements.")
        if show_range:
            note += "\nWhiskers: range across same-size datasets."
        if metric == "max_verification_error":
            note += "\nShaded: projected residual; unshaded: full residual. Dotted line: tolerance."
        fig.text(0.5, 0.035, note, ha="center", va="bottom", fontsize=8, color="0.30")
        for ext in ("png", "pdf"):
            path = output / "Graphs" / ext.upper() / f"{name}.{ext}"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=350, facecolor="white")
        plt.close(fig)


def report(database, manifest, output, tables_only=False):
    smoke, entries = read_manifest(manifest)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")  # Consistent snapshot even if the runner is still appending trials.
        stored = db.execute("SELECT metadata FROM session WHERE id=1").fetchone()
        if stored is None:
            raise ValueError("Session has not been initialized")
        metadata = json.loads(stored[0])
        from generate_datasets import digest
        identity = metadata["identity"]
        if not identity.get("assignment") or identity["manifest_sha256"] != digest(manifest):
            raise ValueError("Not an assignment journal for this dataset manifest")
        cursor = db.execute("SELECT * FROM executions ORDER BY dimension,dataset_id,implementation,workers,repetition")
        fields = [field[0] for field in cursor.description]
        if not {"actual_workers", "elimination_workers", "total_seconds"}.issubset(fields):
            raise ValueError("Historical journal lacks verified resource counts and wall-clock totals; use a parallel Release journal")
        rows = [dict(row) for row in cursor]
    entries.sort(key=lambda e: (e["dimension"], e["dataset_id"]))
    limits = identity["repetitions"], identity["large_repetitions"]
    fixed = metadata["fixed"]
    summaries, planned = summarize(entries, rows, *limits, fixed)
    data = output / "Benchmark_Data"
    export_csv(data / "dataset_manifest.csv", ("dataset_id", "dimension", "size_bytes", "seed", "path", "sha256"),
               [{k: v for k, v in e.items() if k != "absolute_path"} for e in entries])
    export_csv(data / "raw_results.csv", fields, rows)
    export_csv(data / "summary_results.csv", list(summaries[0]), summaries)
    logs = output / "Logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if not tables_only:
        for spec in FIGURES:
            draw(output, entries, summaries, fixed, spec,
                 len(rows) != planned or any(r["execution_status"] != "ok" for r in rows))
    counts = Counter(row["execution_status"] for row in rows)
    config_counts = defaultdict(Counter)
    for row in rows:
        config_counts[row["implementation"], row["workers"]][row["execution_status"]] += 1
    memory = sum(r["execution_status"] == "memory_limit" or
                 (r["execution_status"] != "ok" and any(text in r["diagnostic"].lower() for text in
                  ("not enough free gpu memory", "out of memory", "std::bad_alloc", "device buffer: cuda error 2")))
                 for r in rows)
    tested = Counter()
    for r in summaries:
        if r["verified"]:
            tested[r["implementation"], r["workers"]] += 1
    figure_info = "11 figures (350 DPI PNG and vector PDF)" if not tables_only else "not exported in this progress snapshot"
    finished = len(rows) == planned
    status = ("Complete and verified" if counts["ok"] == planned else
              "Complete journal, with unsuccessful trials" if finished else "Incomplete (live or interrupted)")
    attempted = len({r["dataset_id"] for r in rows if r.get("total_seconds") is not None})
    verified_datasets = len({r["dataset_id"] for r in rows if r["execution_status"] == "ok"})
    lines = ["# Parallel Matrix Inversion — AMCS2103", "",
             f"**Status:** {status}. Unsupported requests are not treated as measurements.", "",
             f"- Latest recorded trial (UTC): {max((r['finished_utc'] for r in rows), default='none')}.",
             f"- Datasets with recorded native attempts: **{attempted}/{len(entries)}**; "
             f"datasets with a verified trial: **{verified_datasets}/{len(entries)}**.",
             f"- Datasets: **{len(entries)}**{' (smoke)' if smoke else ''}; {len({e['dimension'] for e in entries})} dimensions; "
             f"actual input sizes {min(e['size_bytes'] for e in entries):,} to {max(e['size_bytes'] for e in entries):,} bytes. "
             "PCG64-seeded, distinct, strictly diagonally dominant double matrices. Each backend reads the same files.",
             f"- Trials: **{len(rows):,}/{planned:,} recorded**; {planned - len(rows):,} pending, "
             f"{counts['ok']:,} verified, {counts['unsupported']:,} unsupported, "
             f"{counts['timeout']:,} timed out, {sum(n for s, n in counts.items() if s not in {'ok', 'unsupported', 'timeout'}):,} "
             f"other failures; {memory:,} recorded memory-limit diagnostics (included in status counts).",
             f"- Repetitions: {limits[0]} planned below N = {LARGE_REPETITION_DIMENSION}; {limits[1]} at and above it. "
             "The largest inversions use fewer repetitions across all backends to limit runtime.",
             f"- Representative configurations: Sequential/{fixed['Sequential']}, OpenMP/{fixed['OpenMP']}, "
             f"MPI/{fixed['MPI']}, CUDA/{fixed['CUDA']}. Predetermined, not selected by observed speed.",
             f"- Figures: {figure_info}. Same-size datasets are aggregated; gaps are not estimated.", ""]
    lines.extend(["| Implementation | Workers / block | Datasets verified | Verified trials | Unsuccessful | Pending |",
                  "|---|---:|---:|---:|---:|---:|"])
    for impl, workers in ((impl, w) for impl, ws in ASSIGNMENT_CONFIGS.items() for w in ws):
        c = config_counts[impl, workers]
        group_planned = sum(r["planned"] for r in summaries if r["implementation"] == impl and r["workers"] == workers)
        lines.append(f"| {impl} | {workers} | {tested[impl, workers]}/{len(entries)} | {c['ok']} | "
                     f"{sum(c.values()) - c['ok']} | {group_planned - sum(c.values())} |")
    failures = [r for r in rows if r["execution_status"] != "ok"]
    if failures:
        lines.extend(["", "## Unsuccessful trials", ""])
        for r in failures[:20]:
            reason = " ".join(r["diagnostic"].split())
            lines.append(f"- {r['dataset_id']} {r['implementation']}/{r['workers']} repeat {r['repetition']}: "
                         f"{r['execution_status']} (exit {r['exit_code']}): {reason[:250]}")
        if len(failures) > 20:
            lines.append("- See raw_results.csv for the remaining failures and full diagnostics.")
    cpu = metadata.get("environment", {}).get("windows", {})
    cpu_rows = cpu.get("cpu", []) if isinstance(cpu, dict) else []
    if isinstance(cpu_rows, dict):
        cpu_rows = [cpu_rows]
    lines.extend(["", "## Hardware and source verification", ""])
    for processor in cpu_rows or []:
        lines.append(f"- {processor['Name']}: {processor['NumberOfCores']} physical cores, "
                     f"{processor['NumberOfLogicalProcessors']} logical processors.")
    for workers in ASSIGNMENT_CONFIGS["OpenMP"]:
        entry = next((r for r in rows if r["implementation"] == "OpenMP" and r["workers"] == workers
                      and r["execution_status"] == "ok" and r.get("elimination_workers") == workers), None)
        if entry:
            lines.append(f"- OpenMP/{workers}: team size {entry['actual_workers']}, "
                         f"{entry['elimination_workers']} workers updated rows on {entry['dataset_id']}.")
    lines.extend(["", "## Timing and calculations", "",
                  "- Release x64, double precision, MSVC `/O2 /fp:precise`; CUDA device code disables FMA contraction. "
                  "Jobs execute serially. Dataset loading, augmentation, startup and verification are outside the timing interval; "
                  "inverse extraction, CUDA transfers and MPI inversion communication are included.",
                  "- Speedup is the ratio of mean Sequential and parallel times for the same dataset and mutually verified "
                  "repetition numbers. CPU efficiency is 100 × speedup / actual team size or rank count. "
                  "CUDA efficiency is not calculated. Total process wall time is reported separately.",
                  "- Verification checks each result at tolerance 1e-10: full max entrywise residual through N = 256; "
                  "16 deterministic sign projections for larger matrices. Figure 11 reports the maximum among verified repetitions; "
                  "the metrics in the shaded and unshaded regions are not directly interchangeable.",
                  "- See the repository's `COMPLETION.md` for root causes, changes, preflight evidence and remaining limitations.",
                  "- See `Logs/environment.json` for the hardware, hashes and capability probes, `Logs/benchmark.log` for trial progress, "
                  "and `Benchmark_Data/raw_results.csv` for native diagnostics and explicit failure statuses.", ""])
    (output / "Benchmark_Summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Exported {len(entries)} datasets, {len(rows)}/{planned} recorded trials; figures: {figure_info}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tables-only", action="store_true", help="export a progress snapshot without rendering graphs")
    args = parser.parse_args()
    try:
        report(args.database, args.manifest, args.output, args.tables_only)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Report error: {error}\n")


if __name__ == "__main__":
    main()
