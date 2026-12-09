"""Build, test and run the AMCS2103 experiment into the Windows Desktop folder."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from benchmark import session_lock
from generate_datasets import digest, generate

MSBUILD = Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\amd64\MSBuild.exe")
SCRIPTS = ("benchmark.py", "generate_datasets.py", "assignment_report.py", "run_assignment.py", "requirements.txt")


def desktop_folder():
    result = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command",
                                      "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
                                      "[Environment]::GetFolderPath('Desktop')"], encoding="utf-8").strip()
    if not result:
        raise RuntimeError("Windows did not resolve a Desktop directory")
    return Path(result) / "Parallel Matrix Inversion Results - Parallel Release"


def run_command(command, cwd, log, env=None, append=False):
    with log.open("a" if append else "w", encoding="utf-8") as stream:
        stream.write(subprocess.list2cmdline([str(arg) for arg in command]) + "\n")
        stream.flush()
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as child:
            for line in child.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            return child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--msbuild", type=Path, default=MSBUILD)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = (args.output or desktop_folder()).resolve()
    logs = output / "Logs"
    for directory in (logs, output / "Scripts", output / "Benchmark_Data", output / "Graphs/PNG", output / "Graphs/PDF"):
        directory.mkdir(parents=True, exist_ok=True)
    with session_lock(logs / "assignment.sqlite3"):
        status = logs / "status.txt"
        database = logs / "benchmark.sqlite3"
        source = repo / "OpenMP.cpp"
        source_hash = digest(source)
        manifest = repo / "datasets/full/manifest.json"
        hash_log = logs / "OpenMP.sha256.txt"
        if database.exists() and hash_log.is_file() and hash_log.read_text(encoding="ascii").strip() != source_hash:
            raise RuntimeError("OpenMP.cpp has changed; use a new output folder")
        hash_log.write_text(source_hash + "\n", encoding="ascii")
        if not database.exists():
            status.write_text("Rebuilding all Release x64 executables.\n", encoding="utf-8")
            code = run_command([str(args.msbuild), "ParallelMatrixInversion.slnx", "-t:Rebuild", "-m",
                                "-p:Configuration=Release", "-p:Platform=x64"], repo, logs / "build.log")
            if code:
                status.write_text(f"Build failed (exit {code}); see build.log.\n", encoding="utf-8")
                return code
            status.write_text("Validating datasets and Release executables.\n", encoding="utf-8")
            env = dict(os.environ, PMI_NATIVE_TESTS="1")
            code = run_command([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], repo,
                               logs / "tests.log", env)
            if code:
                status.write_text(f"Tests failed (exit {code}); see tests.log.\n", encoding="utf-8")
                return code
            smoke = repo / "datasets/smoke-validation/manifest.json"
            if not smoke.is_file():
                generate(smoke.parent, smoke=True)
            smoke_db = logs / "smoke.sqlite3"
            if smoke_db.exists():
                # An interrupted preflight does not count toward the full journal.
                smoke_db.unlink()
            status.write_text("Running all configurations on the smoke suite.\n", encoding="utf-8")
            code = run_command([sys.executable, "-u", "benchmark.py", "--assignment", "--manifest", str(smoke),
                                "--database", str(smoke_db), "--repetitions", "2", "--timeout", "60"],
                               repo, logs / "smoke.log")
            if code:
                status.write_text(f"Smoke failed (exit {code}); see smoke.log.\n", encoding="utf-8")
                return code
        status.write_text("Benchmark running. Check benchmark.log for durable trial outcomes.\n", encoding="utf-8")
        code = run_command([sys.executable, "-u", "benchmark.py", "--assignment", "--manifest", str(manifest),
                            "--database", str(database), "--repetitions", "5", "--large-repetitions", "3",
                            "--timeout", "1800"], repo, logs / "benchmark.log", append=True)
        end_hash = digest(source)
        (logs / "OpenMP.after.sha256.txt").write_text(end_hash + "\n", encoding="ascii")
        status.write_text(f"Benchmark exited {code}; exporting report.\n", encoding="utf-8")
        for name in SCRIPTS:
            shutil.copy2(repo / name, output / "Scripts" / name)
        shutil.copy2(repo / "README.md", output / "Scripts" / "Project_README.md")
        shutil.copy2(repo / "COMPLETION.md", output / "Scripts" / "COMPLETION.md")
        plot = run_command([sys.executable, "assignment_report.py", "--manifest", str(manifest),
                            "--database", str(database), "--output", str(output)], repo, logs / "report.log")
        status.write_text(f"Benchmark exit: {code}; report exit: {plot}; OpenMP source unchanged: "
                          f"{source_hash == end_hash}. See Benchmark_Summary.md for coverage.\n", encoding="utf-8")
        return code or plot or int(source_hash != end_hash)


if __name__ == "__main__":
    raise SystemExit(main())
