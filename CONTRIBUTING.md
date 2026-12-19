# Contributing

Contributions from both nuclear engineers and control/ML researchers are welcome.
The most valuable ones are:

1. Physics review. If a parameter, equation or simplification is wrong or
   misleading for a PWR, open an issue with a reference. Model credibility comes first.
2. Model extensions. The open roadmap items in the README (a microreactor preset,
   once-through steam generators for the SMR, comparison with published load-follow
   transients), or removing one of the simplifications listed in the paper, such as
   the single rod bank, the missing pressurizer or the quasi-static natural-circulation
   flow.
3. New controllers. LQR or gain-scheduled controllers, axial-offset control, model-based
   or offline RL, and imitation of the PID with safe improvement. The existing
   baselines, including the MPC and the four RL agents, are described in
   [docs/CONTROLLERS.md](docs/CONTROLLERS.md).
4. Benchmark results. Run the protocol in [docs/BENCHMARK.md](docs/BENCHMARK.md)
   and submit `results/<name>.json`.

## Development setup

```bash
git clone https://github.com/IsaMaharramov/Norman-The-Machine
cd Norman-The-Machine
python -m venv .venv
. .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,rl]"
pytest
```

Building the C++ core needs a C++17 compiler: MSVC Build Tools on Windows, gcc or
clang elsewhere. Without one, use the pure-Python backend: pass `backend="python"`. Only
the MPC needs the compiled core.

The C++ code has its own tests, which need CMake but no Python:

```bash
cmake -S . -B build/native -DNORMAN_BUILD_PYTHON=OFF -DNORMAN_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

## Rules for physics changes

- Every equation exists in Python and in C++: the plant in `src/norman/physics/model.py`
  and `cpp/src/reactor.cpp`, the axial core in `axial.py` and `axial.cpp`, and their
  coupling in `plant.py` and `plant.cpp`. Change both. The parity tests fail if they
  disagree.
- The MPC predicts with its own C++ version of the PID and T_avg rod controllers
  (`cpp/src/control.cpp`). A change to `src/norman/control/pid.py` belongs there too.
- Add a verification test against an analytic or published result.
- Update the parameter table and equations in `docs/MODEL.md`.
- If a change moves the baseline numbers, regenerate `results/` and the README table
  in the same pull request.
- The learned baselines were trained on the plant as it was. If a change alters the
  dynamics they see, retrain them from scratch (`norman train`, three seeds each, see
  [docs/CONTROLLERS.md](docs/CONTROLLERS.md)), or say in the pull request that their
  results are now out of date.

## Releasing

1. Set the new version in `pyproject.toml` and in `CITATION.cff` together with
   `date-released`, and give the `Unreleased` section of `CHANGELOG.md` the version
   and the date. `norman.__version__` is read from the package metadata.
2. Publish a GitHub release whose tag is the version with a `v` in front, for example
   `v2.0.0`.

The release starts `.github/workflows/wheels.yml`. It builds wheels for CPython 3.10
to 3.14 on Linux x86_64, Windows and macOS (Intel and Apple silicon) with
cibuildwheel, runs the test suite against every wheel, builds the sdist and checks
that it installs and runs, and uploads everything to PyPI through trusted publishing.
It stops before the upload if the tag does not match the version in `pyproject.toml`.
Started by hand from the Actions tab, it builds and tests without publishing.

Before the first release, register the workflow as a trusted publisher on PyPI
(project `norman-reactor`, workflow `wheels.yml`, environment `pypi`) and create an
environment named `pypi` in the repository settings.
