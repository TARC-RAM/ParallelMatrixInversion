"""Run one inversion per child process and commit each outcome to SQLite."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import struct
import sqlite3
import subprocess
import sys
from time import monotonic

from generate_datasets import HEADER, MAGIC, digest, suite

CPU_COUNTS = (1, 2, 4, 6, 8, 12)
CONFIGS = {"Sequential": (1,), "OpenMP": CPU_COUNTS, "MPI": CPU_COUNTS, "CUDA": (32, 64, 128, 256)}
PREFERRED = {"Sequential": 1, "OpenMP": 4, "MPI": 4, "CUDA": 256}
ASSIGNMENT_CONFIGS = CONFIGS
LARGE_REPETITION_DIMENSION = 2048
FLAGS = {"OpenMP": "--threads", "MPI": "--processes", "CUDA": "--block-size"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS session (id INTEGER PRIMARY KEY CHECK (id = 1), metadata TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS executions (
    dataset_id TEXT NOT NULL, implementation TEXT NOT NULL, dimension INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL, seed INTEGER NOT NULL, threads INTEGER, processes INTEGER,
    cuda_threads_per_block INTEGER, workers INTEGER NOT NULL, repetition INTEGER NOT NULL,
    comparison INTEGER NOT NULL, scalability INTEGER NOT NULL,
    seconds REAL, verification_error REAL, verification_status TEXT NOT NULL, verification_method TEXT,
    execution_status TEXT NOT NULL, exit_code INTEGER, timeout_s INTEGER NOT NULL,
    finished_utc TEXT NOT NULL, diagnostic TEXT NOT NULL,
    actual_workers INTEGER, elimination_workers INTEGER, total_seconds REAL,
    PRIMARY KEY (dataset_id, implementation, workers, repetition)
);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_manifest(manifest):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["format"] != MAGIC.decode() or type(data["smoke"]) is not bool:
        raise ValueError("Unknown manifest format")
    entries = sorted(data["datasets"], key=lambda e: e["dataset_id"])
    if not entries or len({e.get("dataset_id") for e in entries}) != len(entries):
        raise ValueError("Manifest must contain uniquely identified datasets")
    hashes = set()
    for entry in entries:
        try:
            n, seed = int(entry["dimension"]), int(entry.get("seed", 0))
            path = (manifest.parent / entry["path"]).resolve()
            size = HEADER.size + 8 * n * n
            with path.open("rb") as stream:
                header = stream.read(HEADER.size)
            if (n < 2 or entry.get("size_bytes", size) != size or path.stat().st_size != size
                    or header != HEADER.pack(MAGIC, n, seed)
                    or digest(path) != entry["sha256"] or entry["sha256"] in hashes):
                raise ValueError(f"Manifest/file mismatch or duplicate: {path}")
        except (KeyError, TypeError, OSError, struct.error) as error:
            raise ValueError(f"Invalid dataset manifest entry {entry.get('dataset_id')}: {error}") from error
        hashes.add(entry["sha256"])
        entry["seed"] = seed
        entry["size_bytes"] = size
        entry["absolute_path"] = str(path)
    return data["smoke"], entries


def cpu_count():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return getattr(os, "process_cpu_count", os.cpu_count)() or 1


@contextmanager
def session_lock(path):
    # An OS advisory lock, released by the OS even if the runner crashes.
    with path.with_suffix(".lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another runner holds the lock for {path}") from error
        yield


def stop_child(process):
    if os.name == "nt":
        # MS-MPI's own watchdog normally tears down its ranks first. This is a fallback.
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                           capture_output=True, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def execute(command, timeout, native_mpi=False):
    """Return (execution status, exit code, combined output). MPI's job timeout is primary."""
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace",
                          start_new_session=os.name != "nt") as process:
        try:
            output, _ = process.communicate(timeout=timeout + (10 if native_mpi else 0))
        except subprocess.TimeoutExpired:
            stop_child(process)
            try:
                output, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("Timed-out job may still have live ranks; stop and check the launcher") from error
            return "timeout", process.returncode, output
        except BaseException:
            stop_child(process)
            raise
    code = process.returncode
    if native_mpi and code in (-2, 4294967294) and "Terminating job" in output:
        return "timeout", code, output
    return {0: "ok", 3: "verification_failed", 4: "unsupported"}.get(code, "failed"), code, output


def command_for(implementation, workers, binaries, mpiexec, timeout, args):
    command = [str(binaries[implementation]), *args]
    if implementation in FLAGS:
        command.extend([FLAGS[implementation], str(workers)])
    if implementation == "MPI":
        prefix = [mpiexec]
        if os.name == "nt":
            prefix.extend(["-timeout", str(timeout)])
        command = [*prefix, "-n", str(workers), *command]
    return command


def invoke(implementation, workers, binaries, mpiexec, timeout, args):
    command = command_for(implementation, workers, binaries, mpiexec, timeout, args)
    try:
        return execute(command, timeout, native_mpi=implementation == "MPI" and os.name == "nt")
    except OSError as error:
        return "failed", None, str(error)


def probe(binaries, mpiexec, limit, timeout, configs=CONFIGS, fixed_requested=None):
    capabilities = {}
    fixed = {}
    for impl, counts in configs.items():
        caps = capabilities[impl] = {}
        for workers in counts:
            status = "unsupported"
            if impl in ("OpenMP", "MPI") and workers > limit:
                detail = f"Exceeds available/configured CPU worker limit ({limit})"
            elif not binaries[impl].is_file():
                detail = f"Missing executable: {binaries[impl]}"
            elif impl == "MPI" and not mpiexec:
                detail = "MPI launcher not found"
            else:
                state, code, detail = invoke(impl, workers, binaries, mpiexec, timeout, ["--probe"])
                if state == "ok" and f"PMI_PROBE Release {workers}" in detail.splitlines():
                    status = "ok"
                elif state != "unsupported":
                    status = "probe_failed"
                    detail = f"Probe status={state}, exit={code}; expected Release and {workers} workers.\n{detail}"
            caps[str(workers)] = dict(status=status, detail=detail.strip())
            print(f"Probe {impl}/{workers}: {status}", flush=True)
        preferred = PREFERRED[impl]
        supported = [n for n in counts if caps[str(n)]["status"] == "ok"]
        fixed[impl] = (fixed_requested[impl] if fixed_requested is not None else
                       max((n for n in supported if n <= preferred), default=min(supported, default=preferred)))
    if capabilities["Sequential"]["1"]["status"] != "ok":
        raise ValueError("Release Sequential baseline required: " + capabilities["Sequential"]["1"]["detail"])
    return capabilities, fixed


def capture(command):
    if not command[0]:
        return None
    try:
        return subprocess.check_output(command, text=True, encoding="utf-8", errors="replace",
                                       stderr=subprocess.STDOUT, timeout=20).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"Unavailable: {error}"


def environment():
    data = dict(started_utc=now(), os=platform.platform(), host=platform.node(),
                cpu=platform.processor(), logical_cpus=os.cpu_count(), available_cpus=cpu_count(),
                python=sys.version, settings={k: v for k, v in os.environ.items() if
                k.upper().startswith(("OMP_", "MPIEXEC_", "CUDA_VISIBLE_DEVICES"))})
    if os.name == "nt":
        ps = shutil.which("powershell.exe")
        details = capture([ps, "-NoProfile", "-Command",
                           "[ordered]@{cpu=@(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors); "
                           "memory=(Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory); "
                           "power=(powercfg /GETACTIVESCHEME | Out-String).Trim()} | ConvertTo-Json -Depth 5 -Compress"])
        try:
            data["windows"] = json.loads(details) if details else None
        except ValueError:
            data["windows"] = details
    data["nvidia_smi"] = capture([shutil.which("nvidia-smi"),
                                 "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free", "--format=csv"])
    return data


def experiments(entries, fixed, smoke, repetitions):
    representative = {"n0032-1", "n0320-1"} if smoke else {"n0032-1", "n0256-1", "n1024-1"}
    # Per-dataset Sequential baseline comes first. Reuse the fixed-configuration trials in both phases.
    for entry in entries:
        for impl, counts in CONFIGS.items():
            for workers in sorted(counts, key=lambda n: n != fixed[impl]):
                comparison = workers == fixed[impl]
                scalability = impl != "Sequential" and entry["dataset_id"] in representative
                if comparison or scalability:
                    for repetition in range(1, repetitions + 1):
                        yield entry, impl, workers, repetition, comparison, scalability


def assignment_experiments(entries, repetitions, large_repetitions):
    # Pass 1 establishes coverage before committing time to repeats; start each
    # pass with the largest inputs so resource problems surface early.
    for repeat in range(1, repetitions + 1):
        for entry in sorted(entries, key=lambda e: (-e["dimension"], e["dataset_id"])):
            if entry["dimension"] >= LARGE_REPETITION_DIMENSION and repeat > large_repetitions:
                continue
            for impl, counts in ASSIGNMENT_CONFIGS.items():
                for workers in counts:
                    yield entry, impl, workers, repeat, workers == PREFERRED[impl], impl != "Sequential"


def parse_result(output, state, entry, workers, impl):
    records = [line.split() for line in output.splitlines() if line.startswith("PMI_RESULT ")]
    if len(records) != 1:
        raise ValueError("Expected exactly one native result record")
    _, build, actual, dimension, seed, seconds, error, verification, method, active = records[0]
    actual, active = int(actual), int(active)
    seconds, error = float(seconds), float(error)
    n = entry["dimension"]
    correct_method = "full" if n <= 256 else "projected16"
    expected_active = 0 if impl == "CUDA" else (min(workers, n) if n > 1 else 0)
    if (build != "Release" or (actual, int(dimension), int(seed)) != (workers, n, entry["seed"])
            or not 0 <= active <= expected_active or (state == "ok" and active != expected_active)
            or not math.isfinite(seconds) or seconds <= 0 or math.isnan(error) or error < 0
            or (state == "ok" and (verification != "passed" or error > 1e-10 or method != correct_method))
            or (state == "verification_failed" and (verification != "failed" or error <= 1e-10
                    or method not in (correct_method, "singular")))):
        raise ValueError("Native result does not match the requested trial or protocol")
    return seconds, error if math.isfinite(error) else None, verification, method, actual, active


def memory_issue(entry, impl):
    # Root original + augmented + inverse = 4 dense matrices; MPI also has
    # a second distributed augmented copy. Allow 128 MiB for runtime overhead.
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong) for name in
            ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]

    stats = MemoryStatus()
    stats.length = ctypes.sizeof(stats)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stats)):
        return "Windows GlobalMemoryStatusEx failed; cannot check host memory"
    n = entry["dimension"]
    needed = 8 * n * n * (6 if impl == "MPI" else 4) + 128 * 1024**2
    available = min(stats.avail_phys, stats.avail_page)
    if needed > available:
        return f"Insufficient host memory: need estimated {needed:,} bytes, available {available:,} bytes"
    return None


def measure(entry, impl, workers, repetition, comparison, scalability, metadata, binaries, mpiexec, timeout):
    capability = metadata["capabilities"][impl][str(workers)]
    seconds = error = method = code = actual = active = total = None
    verification = "not_run"
    state, diagnostic = capability["status"], capability["detail"]
    if state == "ok":
        diagnostic = memory_issue(entry, impl)
        if diagnostic:
            state = "memory_limit"
        else:
            start = monotonic()
            state, code, diagnostic = invoke(impl, workers, binaries, mpiexec, timeout,
                                             ["--dataset", entry["absolute_path"]])
            total = monotonic() - start
            if state in ("ok", "verification_failed"):
                try:
                    seconds, error, verification, method, actual, active = parse_result(
                        diagnostic, state, entry, workers, impl)
                except ValueError as why:
                    state, diagnostic = "failed", f"{why}\n{diagnostic}"
    return (entry["dataset_id"], impl, entry["dimension"], entry["size_bytes"], entry["seed"],
            workers if impl in ("Sequential", "OpenMP") else None, workers if impl == "MPI" else None,
            workers if impl == "CUDA" else None, workers, repetition, comparison, scalability,
            seconds, error, verification, method, state, code, timeout, now(), diagnostic.strip(), actual, active, total)


def run(args):
    smoke, entries = read_manifest(args.manifest)
    binaries = {name: (args.bin_dir / (name + (".exe" if os.name == "nt" else ""))).resolve()
                for name in CONFIGS}
    assignment = getattr(args, "assignment", False)
    large_repetitions = (args.large_repetitions or args.repetitions) if assignment else args.repetitions
    mpiexec = shutil.which(args.mpiexec)
    limit = min(cpu_count(), args.max_cpu_workers or cpu_count())
    identity = dict(manifest_sha256=digest(args.manifest), repetitions=args.repetitions,
                    programs={n: digest(p) if p.is_file() else None for n, p in binaries.items()},
                    mpi_launcher_sha256=digest(Path(mpiexec)) if mpiexec else None, cpu_limit=limit,
                    runner_sha256=digest(Path(__file__)), host=platform.node(),
                    assignment=assignment, large_repetitions=large_repetitions)
    start = monotonic()
    args.database.parent.mkdir(parents=True, exist_ok=True)
    with session_lock(args.database), closing(sqlite3.connect(args.database)) as db:
        db.execute("PRAGMA synchronous = FULL")
        db.executescript(SCHEMA)
        stored = db.execute("SELECT metadata FROM session WHERE id=1").fetchone()
        if stored:
            metadata = json.loads(stored[0])
            if metadata["identity"] != identity:
                raise ValueError("Session inputs changed; restore them or choose a new database")
            print(f"Resuming {args.database}", flush=True)
        else:
            if assignment:
                capabilities, fixed = probe(binaries, mpiexec, limit, args.probe_timeout, ASSIGNMENT_CONFIGS, PREFERRED)
            else:
                capabilities, fixed = probe(binaries, mpiexec, limit, args.probe_timeout)
            metadata = dict(identity=identity, environment=environment(), fixed=fixed,
                            capabilities=capabilities, smoke=smoke, manifest=str(args.manifest.resolve()),
                            binaries={n: str(p) for n, p in binaries.items()}, mpi_launcher=mpiexec)
            with db:
                db.execute("INSERT INTO session VALUES (1, ?)", (json.dumps(metadata),))
        print(f"Fixed configurations: {metadata['fixed']}", flush=True)
        completed = set(db.execute("SELECT dataset_id,implementation,workers,repetition FROM executions"))
        plan = list(assignment_experiments(entries, args.repetitions, large_repetitions) if assignment else
                    experiments(entries, metadata["fixed"], smoke, args.repetitions))
        status_counts = Counter(dict(db.execute(
            "SELECT execution_status,count(*) FROM executions GROUP BY execution_status")))
        recorded = len(completed)
        measure_start = monotonic()
        for entry, impl, workers, repetition, comparison, scalability in plan:
            if (entry["dataset_id"], impl, workers, repetition) in completed:
                continue
            row = measure(entry, impl, workers, repetition, comparison, scalability,
                          metadata, binaries, mpiexec, args.timeout)
            with db:
                db.execute("INSERT INTO executions VALUES (" + ",".join("?" for _ in row) + ")", row)
            recorded += 1
            status_counts[row[16]] += 1
            pending = len(plan) - recorded
            eta = (monotonic() - measure_start) / (recorded - len(completed)) * pending
            failed = recorded - status_counts["ok"] - status_counts["unsupported"]
            print(f"{entry['dataset_id']} {impl}/{workers} rep {repetition}: {row[16]} | "
                  f"recorded={recorded}/{len(plan)} pending={pending} failed={failed} "
                  f"unsupported={status_counts['unsupported']} elapsed={monotonic() - start:.0f}s "
                  f"ETA~{eta:.0f}s (rolling average)", flush=True)
        counts = dict(db.execute("SELECT execution_status,count(*) FROM executions GROUP BY execution_status"))
        print(f"{len(completed)} reused; {sum(counts.values())}/{len(plan)} recorded: {counts}")
        return 1 if counts.keys() - {"ok"} else 0


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/full/manifest.json"))
    parser.add_argument("--database", type=Path, required=True, help="new or existing SQLite session file")
    parser.add_argument("--bin-dir", type=Path, default=Path("build/x64/Release"))
    parser.add_argument("--repetitions", type=positive_int, default=3)
    parser.add_argument("--assignment", action="store_true", help="all requested configurations on every dataset")
    parser.add_argument("--large-repetitions", type=positive_int, help="assignment repetitions for N >= 2048")
    parser.add_argument("--timeout", type=positive_int, default=1800, help="per-job wall-clock limit in seconds")
    parser.add_argument("--probe-timeout", type=positive_int, default=30)
    parser.add_argument("--max-cpu-workers", type=positive_int, help="optionally reduce the CPU worker limit")
    parser.add_argument("--mpiexec", default="mpiexec", help="path to the local MS-MPI launcher on Windows")
    args = parser.parse_args()
    if args.large_repetitions and (not args.assignment or args.large_repetitions > args.repetitions):
        parser.error("--large-repetitions requires --assignment and cannot exceed --repetitions")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
        parser.exit(2, f"Benchmark error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Re-run the same command to resume committed trials.\n")


if __name__ == "__main__":
    sys.exit(main())
