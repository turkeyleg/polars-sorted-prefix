# Build the experimental sorted-prefix Polars wheels

Use this branch to run your own Python pipeline directly. You do **not** need
the synthetic data, benchmark adapter, or a separate Polars installation.

## 1. Choose where your pipeline runs

Build in the same OS as the Python process that will run the query. WSL creates
a Linux wheel. For Windows Python use a native Windows build. Use a short local
path, with WSL checkouts under your Linux home directory.

- Use Git, 64-bit CPython 3.11–3.14 (standard
  GIL build, with venv and pip), and [rustup](https://rustup.rs/) on PATH.
  The helper installs the pinned nightly if missing and leaves the default
  Rust toolchain alone.
- **Linux / WSL** needs a C/C++ toolchain and development headers. For Ubuntu
  with a supported system Python, the packages are
  `build-essential pkg-config cmake python3-dev python3-venv`.
- **Native Windows x64** needs Visual Studio Build Tools with Desktop development
  with C++, the Windows SDK, and CMake. Use Developer PowerShell for VS with
  the x64 MSVC rustup toolchain. Reopen the shell after installing tools.
- The first build needs access to the Python and Rust package sources, the
  pinned Rust toolchain and GitHub dependencies. Use your approved package
  mirrors and proxy settings where applicable.

## 2. Build, install and check

Clone once. If you already have this branch checked out, run `git pull --ff-only`
from that checkout instead.

```sh
git clone https://github.com/turkeyleg/polars-sorted-prefix.git polars-prefix
cd polars-prefix
```

**Linux / WSL**

```sh
python3 tools/prefix_wheel.py
.venv-prefix/bin/python /path/to/your_pipeline.py
```

**Native Windows** (use your installed Python minor version)

```powershell
py -3.12 tools\prefix_wheel.py
.\.venv-prefix\Scripts\python.exe C:\path\to\your_pipeline.py
```

The first command builds the locked Rust runtime with the optimized
`fast-release` profile and the matching Python frontend. It installs both
local wheels with the package index disabled into **`.venv-prefix`**, runs
`pip check`, checks the loaded native commit against Git HEAD, and executes
an eight-row streaming query. Look for this line before running your pipeline.

```text
PASS: sorted-prefix-group-by selected, all four groups correct.
```

Use the interpreter printed at the end in your IDE or notebook. Restart any
existing Python process. Install your own pipeline dependencies into that
environment using its `python -m pip install`. Both wheels report **2.1.0**.
A requirements file that pins another version, installs `polars[rt64]` or
`polars[rtcompat]`, or a package manager that re-syncs the environment can
replace or shadow the modified runtime. Recheck after installing dependencies.

## 3. Reuse the wheels or verify a different environment

The commands here use Linux paths. On Windows substitute
`.\.venv-prefix\Scripts\python.exe` for `.venv-prefix/bin/python`.

```sh
# Reinstall the local pair for this commit into .venv-prefix without building.
python3 tools/prefix_wheel.py install

# Test the Python you actually use. This command makes no changes.
.venv-prefix/bin/python tools/prefix_wheel.py verify
```

To use another disposable environment, run these from the checkout with that
environment's Python. Replace `WHEEL_DIR` with the complete directory printed
by the build. Keep production environments separate.

```sh
python -m pip install --no-index --find-links "WHEEL_DIR" --force-reinstall polars==2.1.0 polars-runtime-32==2.1.0
python tools/prefix_wheel.py verify
```

The wheels live in `.prefix-build/wheels/<commit>/<platform>/`. They are
local builds for the build host. Keep the pair together. Rerun the default
build after source changes. The commit identifies HEAD and does not encode
uncommitted edits. No activation or global pip install is needed.

## 4. Check a real query

Put this before collecting your existing LazyFrame `lf`. Run the diagnostic
once, outside timed trials. Keep plans and verbose logs on the work computer.

```python
import polars as pl

plan = lf.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
print("Planned prefix nodes", plan.count("sorted-prefix-group-by"))
with pl.Config(verbose=True):
    result = lf.collect(engine="streaming")
```

- **Zero nodes** means the planner did not select the optimization. Check
  whether the leading grouping key is still known to be sorted immediately
  after joins and concatenations. Check for unsupported reductions or
  `group_by(..., maintain_order=True)`. Never use `set_sorted` to force a plan
  unless the values are genuinely globally ordered.
- **Selected, then switched** shows up on stderr as
  `[sorted-prefix-group-by]: falling back to hash` with a reason. Check group
  sizes, available parallelism and the memory budget.
- **Selected and stayed active** still leaves other stages to measure. Compare
  the same input, thread count, memory budget and final sink on both builds.
  Confirm the outputs match. Watch for repeated joins across output branches.

## Build troubleshooting

- A cold compile can take a while. Retry with `--jobs 2` or `--jobs 1` if
  memory is tight. The default is up to four jobs. Cargo reuses its target cache.
- For missing `ensurepip` on Ubuntu, install the venv package matching your
  Python minor version. For a Windows linker error, check the x64 C++ tools
  and SDK in Developer PowerShell. Close running kernels before reinstalling.
- The helper only manages its own `.prefix-build/builder` and `.venv-prefix`
  environments. Use the same Python minor version on subsequent runs, or
  start from a fresh clone.
