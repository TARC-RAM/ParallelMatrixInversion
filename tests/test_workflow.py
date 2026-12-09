import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import benchmark as bench
from generate_datasets import HEADER, MAGIC, generate, suite
from plot_results import plot, summarize


class WorkflowTests(unittest.TestCase):
    def test_suite_and_reproducibility(self):
        self.assertEqual(len(suite()), 100)
        self.assertEqual(len(set(suite())), 100)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = generate(root / "a", smoke=True), generate(root / "b", smoke=True)
            self.assertEqual(a, b)
            self.assertEqual(bench.read_manifest(root / "a/manifest.json")[0], True)
            path = root / "a" / a[0]["path"]
            contents = bytearray(path.read_bytes())
            contents[-1] ^= 1  # Same file length and header, different input.
            path.write_bytes(contents)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                bench.read_manifest(root / "a/manifest.json")

    def test_checked_in_or_generated_full_suite(self):
        manifest = Path("datasets/full/manifest.json")
        if not manifest.exists():
            self.skipTest("generate the full suite first for this disk validation")
        smoke, entries = bench.read_manifest(manifest)
        self.assertFalse(smoke)
        payloads = set()
        for row in entries:
            n = row["dimension"]
            with Path(row["absolute_path"]).open("rb") as stream:
                stream.seek(HEADER.size)
                payloads.add(hashlib.file_digest(stream, "sha256").digest())
            matrix = np.memmap(row["absolute_path"], dtype="<f8", mode="r", offset=HEADER.size, shape=(n, n))
            try:
                for start in range(0, n, 64):
                    rows = matrix[start:start + 64]
                    index = np.arange(len(rows))
                    diagonal = np.abs(rows[index, start + index])
                    self.assertTrue(np.all(np.isfinite(rows)))
                    self.assertTrue(np.all(diagonal > np.abs(rows).sum(axis=1) - diagonal))
                del rows
            finally:
                del matrix
        self.assertEqual(len(payloads), 100)
        self.assertEqual(min(e["size_bytes"] for e in entries), 528)
        self.assertEqual(max(e["size_bytes"] for e in entries), 134217744)
        plan = list(bench.experiments(entries, bench.PREFERRED, False, 3))
        self.assertEqual(sum(row[4] for row in plan), 100 * 4 * 3)
        self.assertEqual(len(plan), 1317)
        self.assertIn((12, True), {(row[2], row[5]) for row in plan if row[1] == "OpenMP"})
        self.assertEqual(len({(row[0]["dataset_id"], *row[1:4]) for row in plan}), len(plan))

    def test_timeout_and_failure(self):
        status, _, _ = bench.execute([sys.executable, "-c", "import time; time.sleep(30)"], 1)
        self.assertEqual(status, "timeout")
        status, code, _ = bench.execute([sys.executable, "-c", "raise SystemExit(2)"], 5)
        self.assertEqual((status, code), ("failed", 2))

    def test_result_protocol(self):
        entry = {"dimension": 320, "seed": 100}
        passed = "PMI_RESULT Release 2 320 100 0.123 1e-13 passed projected16 2"
        self.assertEqual(bench.parse_result(passed, "ok", entry, 2, "OpenMP"),
                         (0.123, 1e-13, "passed", "projected16", 2, 2))
        for malformed in (passed + "\n" + passed, passed.replace("Release", "Debug"),
                          passed.replace("projected16", "full"), passed.replace("0.123", "nan"),
                          passed.replace("320", "319"), passed[:-1] + "1", ""):
            with self.assertRaises(ValueError):
                bench.parse_result(malformed, "ok", entry, 2, "OpenMP")
        self.assertEqual(bench.parse_result("PMI_RESULT Release 2 320 100 0.1 0.001 failed projected16 2",
                                           "verification_failed", entry, 2, "OpenMP")[2], "failed")

    def test_interrupted_session_preserves_success_and_failures(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            generate(root, smoke=True)
            args = bench.argparse.Namespace(manifest=root / "manifest.json", database=root / "run.sqlite3",
                                            bin_dir=root, mpiexec="mpiexec", max_cpu_workers=2,
                                            repetitions=1, probe_timeout=5, timeout=1)
            caps = {impl: {str(n): dict(status="ok" if impl == "Sequential" else "unsupported", detail="")
                           for n in counts} for impl, counts in bench.CONFIGS.items()}
            with patch.object(bench, "probe", return_value=(caps, bench.PREFERRED)) as probe, \
                 patch.object(bench, "environment", return_value={}):
                with patch.object(bench, "invoke", side_effect=[("timeout", None, "timed out"),
                                                               KeyboardInterrupt]) as invoke:
                    with self.assertRaises(KeyboardInterrupt):
                        bench.run(args)
                    self.assertEqual(invoke.call_count, 2)
                with patch.object(bench, "invoke", return_value=("failed", 2, "not an inversion")) as invoke:
                    self.assertEqual(bench.run(args), 1)
                    self.assertEqual(invoke.call_count, 2)  # finished timeout was not rerun
                self.assertEqual(probe.call_count, 1)
            with contextlib.closing(sqlite3.connect(args.database)) as db:
                self.assertEqual(dict(db.execute("SELECT execution_status,count(*) FROM executions "
                                                 "GROUP BY execution_status")),
                                 {"timeout": 1, "failed": 2, "unsupported": 35})
                self.assertEqual(db.execute("SELECT count(seconds) FROM executions").fetchone()[0], 0)

    def test_metrics_use_only_successful_matched_repetitions(self):
        common = dict(dataset_id="tiny", dimension=8, size_bytes=528, seed=1, comparison=1, scalability=1)
        group = [dict(common, implementation=impl, workers=workers, repetition=rep,
                      seconds=t, execution_status=status)
                 for impl, workers, rep, t, status in (
                     ("Sequential", 1, 1, 8, "ok"), ("Sequential", 1, 2, 100, "verification_failed"),
                     ("MPI", 2, 1, 2, "ok"), ("MPI", 2, 2, 4, "ok"), ("OpenMP", 1, 1, 8, "ok"))]
        _, mpi, serial = summarize(group)
        self.assertEqual((mpi["mean_seconds"], mpi["speedup"], mpi["efficiency"], mpi["paired"]), (3, 4, 2, 1))
        self.assertEqual(serial["speedup"], 1)
        self.assertIsNone(serial["efficiency"])

    def test_dataset_plot_keeps_all_100_positions_and_distinct_variants(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            database = root / "run.sqlite3"
            with contextlib.closing(sqlite3.connect(database)) as db, db:
                db.executescript(bench.SCHEMA)
                metadata = dict(smoke=False, fixed=bench.PREFERRED,
                                capabilities={impl: {str(n): {} for n in counts}
                                              for impl, counts in bench.CONFIGS.items()})
                db.execute("INSERT INTO session VALUES (1, ?)", (json.dumps(metadata),))
                for variant, seconds in ((1, 0.01), (2, 0.03)):
                    row = (f"n0008-{variant}", "Sequential", 8, 528, 2103080 + variant,
                           1, None, None, 1, 1, 1, 0, seconds, 0.0, "passed", "full", "ok", 0, 60, "", "", 1, 1, 0.1)
                    db.execute("INSERT INTO executions VALUES (" + ",".join("?" for _ in row) + ")", row)
            with patch("plot_results.chart") as chart:
                plot(database, root / "figures")
            timing = next(call for call in chart.call_args_list if call.args[1] == "time_by_dataset.png")
            labels = timing.kwargs["dataset_labels"]
            self.assertEqual(len(labels), 100)
            self.assertEqual(len(set(labels)), 100)
            self.assertEqual((labels[:2], labels[-1]), (["n0008-1", "n0008-2"], "n4096-1"))
            _, xs, ys = timing.args[5][0]
            self.assertEqual(len(xs), 100)
            self.assertEqual(ys[:2], [0.01, 0.03])
            self.assertTrue(np.isnan(ys[2:]).all())


@unittest.skipUnless(os.environ.get("PMI_NATIVE_TESTS") == "1", "set PMI_NATIVE_TESTS=1 after building Release")
class NativeTests(unittest.TestCase):
    def test_supported_backends_and_binary_input_errors(self):
        directory = Path("build/x64/Release").resolve()
        ext = ".exe" if os.name == "nt" else ""
        binaries = {impl: directory / f"{impl}{ext}" for impl in bench.CONFIGS}
        mpi = shutil.which("mpiexec")
        caps, fixed = bench.probe(binaries, mpi, bench.cpu_count(), 30)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            generate(root, smoke=True)
            _, entries = bench.read_manifest(root / "manifest.json")
            singular = root / "singular.bin"
            singular.write_bytes(HEADER.pack(MAGIC, 2, 1) + bytes(32))
            malformed = root / "malformed.bin"
            malformed.write_bytes(singular.read_bytes()[:-1])
            for impl, counts in caps.items():
                for workers, cap in counts.items():
                    with self.subTest(implementation=impl, workers=workers):
                        self.assertEqual(cap["status"], "ok", cap["detail"])
                        status, _, diagnostic = bench.invoke(impl, int(workers), binaries, mpi, 30, ["--self-test"])
                        self.assertEqual(status, "ok", diagnostic)
                        entry = entries[-1]
                        state, _, diagnostic = bench.invoke(impl, int(workers), binaries, mpi, 30,
                                                             ["--dataset", entry["absolute_path"]])
                        self.assertEqual(state, "ok", diagnostic)
                        self.assertEqual(bench.parse_result(diagnostic, state, entry, int(workers), impl)[4:],
                                         (int(workers), 0 if impl == "CUDA" else int(workers)))
                workers = fixed[impl]
                if counts[str(workers)]["status"] != "ok":
                    continue
                for entry in (entries[0], entries[-1]):
                    state, _, diagnostic = bench.invoke(impl, workers, binaries, mpi, 30,
                                                         ["--dataset", entry["absolute_path"]])
                    self.assertEqual(state, "ok", diagnostic)
                    self.assertEqual(bench.parse_result(diagnostic, state, entry, workers, impl)[2], "passed")
                for path, expected in ((singular, "verification_failed"), (malformed, "failed")):
                    state, _, diagnostic = bench.invoke(impl, workers, binaries, mpi, 30, ["--dataset", str(path)])
                    self.assertEqual(state, expected, diagnostic)

    @unittest.skipUnless(os.name == "nt" and shutil.which("mpiexec"), "requires MS-MPI")
    def test_mpi_launcher_timeout(self):
        command = [shutil.which("mpiexec"), "-timeout", "1", "-n", "2", sys.executable,
                   "-c", "import time; time.sleep(30)"]
        status, _, _ = bench.execute(command, 1, native_mpi=True)
        self.assertEqual(status, "timeout")


if __name__ == "__main__":
    unittest.main()
