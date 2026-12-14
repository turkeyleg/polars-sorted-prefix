"""Build the experimental Polars wheels, install them in a venv, and verify the engine."""

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    sys.exit("Run this helper with Python 3.11 to 3.14.")

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".prefix-build"
VENV = ROOT / ".venv-prefix"
RUNTIME = ROOT / "py-polars/runtime/polars-runtime-32/Cargo.toml"
BIN = "Scripts" if os.name == "nt" else "bin"
PYTHON = "python.exe" if os.name == "nt" else "python"


def run(*args, env=None):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def environment(folder):
    python = folder / BIN / PYTHON
    marker = folder / ".prefix-wheel-env"
    if not folder.exists():
        folder.mkdir(parents=True)
        marker.write_text(sys.implementation.cache_tag)
    if not marker.is_file() or marker.read_text() != sys.implementation.cache_tag:
        raise SystemExit(f"Use a fresh checkout or move aside the existing {folder}.")
    if (
        not python.is_file()
        or not (folder / BIN / ("pip.exe" if os.name == "nt" else "pip")).is_file()
    ):
        run(sys.executable, "-m", "venv", folder)
    if not (folder / "pyvenv.cfg").is_file():
        raise SystemExit(f"Missing pyvenv.cfg in {folder}.")
    return python


def verify(expected=None):
    import polars as pl
    import polars._plr as native

    print(f"Polars {pl.__version__}, build {native._BUILD_COMMIT}")
    print(f"Runtime: {native.__file__}")
    if expected and native._BUILD_COMMIT != expected:
        raise SystemExit("Loaded a different build from the one just compiled.")
    if "_polars_runtime_32" not in Path(native.__file__).parts:
        raise SystemExit("Another Polars runtime took precedence. Use a clean venv.")

    # Interleaved suffixes, a missing value, and two genuinely ordered dates.
    frame = pl.DataFrame(
        {
            "date": [0, 0, 0, 0, 1, 1, 1, 1],
            "entity": [1, 0, 1, 0, 1, 0, 1, 0],
            "v": [1.0, None, 3.0, 4.0, 5.0, 6.0, None, 8.0],
        }
    )
    keys = ["date", "entity"]
    query = (
        frame.lazy()
        .with_columns(pl.col("date").set_sorted())
        .group_by(keys)
        .agg(pl.col("v").mean(), pl.col("v").count().alias("n"))
    )
    graph = query.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    if "sorted-prefix-group-by" not in graph:
        raise SystemExit(
            "Missing sorted-prefix-group-by. Check the runtime and branch."
        )
    rows = query.collect(engine="streaming").sort(keys).rows()
    if rows != [(0, 0, 4.0, 1), (0, 1, 2.0, 2), (1, 0, 7.0, 2), (1, 1, 5.0, 1)]:
        raise SystemExit(f"Incorrect streaming result: {rows}")
    print("PASS: sorted-prefix-group-by selected, all four groups correct.")


def build(revision, wheels, jobs):
    for command in ("rustup", "cargo"):
        if not shutil.which(command):
            raise SystemExit("Install Rust via rustup and reopen your shell first.")
    channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"][
        "channel"
    ]
    if subprocess.call(
        ["rustup", "which", "--toolchain", channel, "rustc"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ):
        run("rustup", "toolchain", "install", channel, "--profile", "minimal")

    tools = environment(BUILD / "builder")
    run(tools, "-m", "pip", "install", "maturin==1.16.0")
    env = dict(
        os.environ,
        RUSTUP_TOOLCHAIN=channel,
        POLARS_BUILD_COMMIT=revision,
        CARGO_BUILD_JOBS=str(jobs),
        CARGO_PROFILE_FAST_RELEASE_DEBUG="0",
    )
    env["PATH"] = str(tools.parent) + os.pathsep + env["PATH"]
    env["VIRTUAL_ENV"] = str(tools.parent.parent)
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        run(
            tools.parent / ("maturin.exe" if os.name == "nt" else "maturin"),
            "build",
            "--manifest-path",
            RUNTIME,
            "--locked",
            "--profile",
            "fast-release",
            "--interpreter",
            tools,
            "--out",
            temp,
            *(["--compatibility", "linux"] if sys.platform == "linux" else []),
            env=env,
        )
        run(
            tools,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-cache-dir",
            "--wheel-dir",
            temp,
            ROOT / "py-polars",
        )
        wheels.mkdir(parents=True, exist_ok=True)
        for wheel in Path(temp).glob("*.whl"):
            wheel.replace(wheels / wheel.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        default="build",
        choices=["build", "install", "verify"],
        help="build and install (default), reuse local wheels, or test this Python",
    )
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--expected-commit", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.expected_commit)
        return
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if (
        sys.implementation.name != "cpython"
        or sysconfig.get_config_var("Py_GIL_DISABLED")
        or sys.version_info >= (3, 15)
        or sys.maxsize <= 2**32
    ):
        parser.error("Use a standard GIL-enabled CPython 3.11 to 3.14 interpreter.")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    wheels = BUILD / "wheels" / revision / sysconfig.get_platform()
    if args.action == "build":
        build(revision, wheels, args.jobs)
    files = sorted(wheels.glob("*.whl"))
    if len(files) != 2 or not any(
        f.name.startswith("polars_runtime_32-") for f in files
    ):
        raise SystemExit(f"Expected a wheel pair in {wheels}. Run the build first.")
    python = environment(VENV)
    run(python, "-m", "pip", "install", "--no-index", "--force-reinstall", *files)
    run(python, "-m", "pip", "check")
    run(python, Path(__file__).resolve(), "verify", "--expected-commit", revision)
    print(f"Wheels: {wheels}\nUse this Python for your pipeline: {python}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
