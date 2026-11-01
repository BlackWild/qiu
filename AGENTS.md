# Notes for agents

Orientation for coding agents working on this monorepo: the commands, how the packages fit together, the conventions that are easy to break, and the known issues. The rules for contributors are in [CONTRIBUTING.md](CONTRIBUTING.md); this file summarizes them and adds what was learned from studying the code. Keep it current: update a section when the code it describes changes, and remove a known issue once it is fixed.

## Commands

```sh
uv sync --all-packages                        # all packages, editable, with all dependency groups
uv run pytest -n auto                         # all tests, including the Python blocks of the docs
uv run pytest packages/qiu-quantum-computing  # the tests of one package
CI=true uv run pytest -n auto                 # like CI: Hypothesis profile `ci`, derandomized
uv run pytest -n auto --cov                   # with coverage, failing under 95%
uv run ruff check .                           # lint, configured in ruff.toml
uv run ruff format --check .                  # also formats the Python blocks of the Markdown
uv run pyright                                # type check of the whole workspace
uv run python docs/build_all.py               # strict documentation build and link check
```

Before committing, pass the checklist of `.github/pull_request_template.md`: the tests, Ruff, pyright, the documentation build, and a changelog entry for each changed published package.

## Environment

- The Python of `.python-version` is 3.11, the oldest supported version; the packages support 3.11 to 3.14, and CI tests all four.
- The full test suite, 556 tests, takes about 2 minutes on 4 cores, mostly Hypothesis. While iterating, test the package at hand.
- Where the network is restricted, the documentation build can fail with `Couldn't load inventory ... 403 Forbidden` for the inventories of `docs/mkdocs.base.yml` (Python, NumPy, SciPy, Qiskit). That is the network, not the documentation; the examples of the documentation still run in the tests, see `docs/tests/test_examples.py`.
- CI pins uv 0.12.18; uv 0.11 syncs the lock file too (`uv sync --all-packages --locked`).

## Packages and their dependencies

Dependencies point from `apps/` to `packages-dev/` to `packages/`, never the other way, and no library imports an app. `qiu-python-encore`, `qiu-signals` and `qiu-classical-simulation` never import Qiskit, QuTiP or another quantum framework.

| Package | Holds | Imports from the workspace |
| --- | --- | --- |
| `qiu-python-encore` | `ExtendedEnum`, enums equal to their raw values | — |
| `qiu-qiskit-encore` | `validated_statevector`, `SynthesisMethod` (`DENSE`, `GATE`, `DECOMPOSED`) | python-encore |
| `qiu-qiskit-aer-encore` | `aer_simulator` on the CPU or a GPU | python-encore |
| `qiu-signals` | axes (`IntegerAxis`, `PhysicalAxis` and its domains), `Signal`, `AlgebraicSignal`, `PolynomialSignal`, `QuadraticSignal` | python-encore |
| `qiu-quantum-computing` | state preparation, `PreparableState`, QFT, uniformly controlled rotations, `phase_propagator` (`direct`, `sample_based`, `sample_based_manual`, `qubit_encoding`) | qiskit-encore, signals |
| `qiu-hamiltonian-simulation` | `time_independent`: evolutions under potentials and kinetic energies, direct or sample-based | quantum-computing, qiskit-encore, signals |
| `qiu-mps-initializer` | `mps_state_preparation`, layers of gates from bond-2 MPS (quimb) | qiskit-encore, quantum-computing (undeclared, see the known issues) |
| `qiu-classical-simulation` | `wave_optics`: lens experiment parameters, the `simulate` loop over a `PropagationBackend`, `ExactBackend`, storage, analysis, CLI | signals |
| `python-pytest-helper` (dev) | `assert_close`, `assert_close_in_norm`, strategies of numbers, axes and signals | signals |
| `qiskit-pytest-helper` (dev) | `assert_equal_states`, `assert_equal_operators`, strategies of states and qubit axes, `run_propagator` on Aer | python-pytest-helper, signals, aer-encore |
| `wave_optics_propagation` (app) | `QiskitBackend`; the paper's simulation and analysis scripts | classical-simulation, hamiltonian-simulation, quantum-computing, qiskit-encore, signals |
| `wave_optics_propagation_qutip` (app) | `QutipBackend` | classical-simulation, signals |

`scripts/cluster/` holds the SLURM jobs running `apps/wave_optics_propagation/scripts/simulate.py`; runs are stored in `.result/` and figures in `.output/`, both ignored by git. The analysis scripts need stored runs and a LaTeX installation.

A new package touches more than its directory: the root `README.md`, `docs/landing/index.md`, the `SECTIONS` of `docs/gen_pages.py` (whose check fails the documentation build otherwise), a `publish-<package>.yml` workflow for published ones, and `uv lock`. See CONTRIBUTING.md, "Adding a package".

## Conventions of the domain that are easy to get wrong

- **Bit order.** Little-endian, as in Qiskit statevectors: the basis state `|k>` holds the sample at array position `k`. In the two-register circuits of the phase protocol, qubits `0..n-1` are the register `psi` and `n..2n-1` the register `phi`, so the amplitudes with `phi` in `|0...0>` come first. Site `i` of an MPS is the qubit `n - 1 - i`.
- **Global phase counts.** State preparations are exact including the global phase, and the tests compare states and operators with Qiskit's equality, global phase included. Do not weaken a test to a comparison up to phase.
- **Fourier transforms.** Qiskit's QFT is `numpy.fft.ifft(psi, norm="ortho")` and its inverse `numpy.fft.fft(psi, norm="ortho")`. Going from position to momentum amplitudes is therefore the inverse QFT (`time_independent.fourier.to_momentum_basis`).
- **Index orderings.** `NATURAL` is `0..N-1`; `FFT` is the order of `numpy.fft.fftfreq`, two's complement on qubits; `CENTERED` is the `fftshift` order, two's complement with the most significant bit flipped, which the direct phase circuits wrap in `X` gates. `from_position_axis` gives conjugate axes in the `FFT` ordering unless `keep_ordering=True`. Momentum-domain evolutions require a Fourier domain axis in the `FFT` ordering.
- **Axes and signals.** Axes are equal if their defining attributes are (size, ordering, and period and domain for physical axes); signals combine only on equal axes. Circuits use `PolynomialSignal.effective_alpha`, the coefficient in the integer indices, `alpha * period**power`. Direct phase circuits exist for powers 0 to 3, and their class attribute is `exponent`, since `power` would shadow `QuantumCircuit.power`.
- **The sample-based phase protocol.** The signal `f` must be real, of one sign, not vanishing, on `2**n` samples. It is split into `alpha`, the **sum** of its samples, and the state `phi = sqrt(f / alpha)`; `alpha` is sliced into `ceil(|alpha| / max_delta)` equal deltas. A successful cycle maps `psi_j` to `psi_j (1 + (e^(i delta) - 1) |phi_j|^2)`, i.e. `e^(i delta |phi_j|^2) psi_j` up to `O(delta^2)`. The number of cycles thus grows with the number of samples a signal is spread over, not only with its largest phase.
- **Signs of the evolutions.** They apply `e^(i f)` with `f = -t V / hbar` or `f = -t T / hbar`.
- **Synthesis methods.** `GATE` is the default. Qiskit's `StatePreparation` synthesis prepares wrong states for some inputs (qiskit 2.2 to 2.5) when NumPy's LAPACK is Apple's Accelerate; `DECOMPOSED` (Möttönen) and `DENSE` (Householder) are this repository's own exact syntheses. `QiskitBackend` uses `DENSE`.
- **`ExtendedEnum`.** Members equal their raw values and the members of other enums with the same value, and hash like their value. Functions accept raw values, e.g. `"dense"`, and normalize them, e.g. `SynthesisMethod(method)`.
- **Frozen dataclasses with `cached_property`.** `PreparableState` and `ExperimentParameters` cache their derived values per instance. `dataclasses.replace` on `ExperimentParameters` keeps its `uuid`, and `save_experiment` never overwrites a run, so give a copy a new `uuid`.
- **Lens experiment units.** `cli.py` scales all lengths but the wavelength by `LENGTH_SCALE = 1e-3`.

## Rules for changes

From CONTRIBUTING.md, in short:

- Google-style docstrings for every module, class and public function, with `Args:`, `Returns:` and `Raises:` where applicable. Ruff checks them with the rules `D` and selected `DOC` rules, e.g. a documented exception must be raised in the function; an exception raised by a callee is documented with `# noqa: DOC502`, as in `wave_optics/storage.py`. The API reference of the documentation is generated from them.
- Annotate all types: accept `npt.ArrayLike` (or `Statevector | npt.ArrayLike`), return precise types. pyright, in `standard` mode, stays at 0 errors.
- Choices between implementations are enums handled exhaustively: a branch per member, `NotImplementedError` for unknown ones.
- No hidden constants: tolerances are arguments or follow the standard of the library, e.g. Qiskit's `Statevector` equality.
- Tests live in `tests/<import_name>/test_<module>.py`, a class per unit with a docstring, property-based with the shared Hypothesis strategies. Floating-point results are compared only with `assert_close`, `assert_close_in_norm`, `assert_equal_states` and `assert_equal_operators`, never with a tolerance chosen per test; approximations are tested against bounds derived from the approximation.
- A package's tests may only use its declared dependencies and its own `test` group, since the publish workflows test each package in an environment of only those. A module of `src` importing another package needs it in `dependencies`, not only in the `test` group.
- Every `python` block of the READMEs and of `docs/*.md` runs as a test: keep each self-contained and asserting what it claims, or mark it with a preceding `<!-- no-test -->`. Links between packages point to the other package's Markdown, e.g. `../qiu-signals/index.md`; API objects are linked by identifier, e.g. `` [`Signal`][qiu_signals.signal.Signal] ``; links in READMEs are absolute GitHub URLs, so that they work on PyPI.
- Imports in `__init__.py` files are not sorted, to avoid circular imports, and the files hold the package docstring.
- Scripts of the apps are `# %%` Python files, not notebooks.
- Each changed published package gets an entry under `## [Unreleased]` of its `CHANGELOG.md`. Merging a version bump to `master` publishes the package to PyPI; without a bump nothing is released. A package is published after the workspace packages it depends on, if needed by rerunning its workflow by hand.

## Known issues

Found on 2026-11-01, at commit `775401a`. Remove an entry once it is fixed.

1. **`qiu-mps-initializer` misses a runtime dependency, also in its release on PyPI.** `src/qiu_mps_initializer/state_preparation.py` imports `qiu_quantum_computing.state_preparation`, but `packages/qiu-mps-initializer/pyproject.toml` lists `qiu-quantum-computing` only in its `test` group, and so does the metadata of 0.3.0 on PyPI. Verified: after `pip install qiu-mps-initializer` in a clean environment, `import qiu_mps_initializer.state_preparation` raises `ModuleNotFoundError`. The fix is to add the dependency and release 0.3.1. The publish action, `.github/actions/publish-package/action.yml`, missed it because its tests install the `test` group; importing every module in an environment of only the runtime dependencies would catch such cases.
2. **The arithmetic of the phase protocol exists three times:** `qiu_quantum_computing.phase_propagator.sample_based` (`sample_based_decomposition`, `slice_alpha_to_deltas_evenly`), `qiu_classical_simulation.wave_optics.phase_protocol` (`decompose`, `slice_phase`, `ideal_cycles`) and `qiskit_pytest_helper.propagation.exact_cycles`. The classical package may not import the quantum one; a framework-independent home, e.g. `qiu-signals`, could hold it once. Until then, a change to one copy must be made to all.
3. **The simulations are slower than they need to be.**
   - The deltas of a signal are all equal, so `N` successful cycles are one elementwise power: `psi * c**N` with `c = 1 + (e^(i delta) - 1) |phi|^2`, normalized, with the total success probability `||psi * c**N||^2` for a normalized `psi`. Checked against `ideal_cycles`: equal to 1.7e-16, about 30 times faster for one lens slice.
   - The experiment of the paper (`--max-delta=0.01 --reverse-order`, 7 qubits, 10000 slices) takes 794013 cycles in the lens. `QiskitBackend` took about 12 ms per cycle (measured while other tests ran), about 2.6 h for the lens alone. Its successful cycle is the same linear map each time and could be computed once from the circuits; whether the backend must instead simulate the circuits gate by gate is a question for the maintainer.
   - `uniformly_controlled_rotation` builds the dense Walsh-Hadamard matrix of `2**k` angles with Python loops, `O(4**k)`; a fast Walsh-Hadamard transform takes `O(k 2**k)`. `decomposed_state_preparation` calls it with up to `2**(n-1)` angles.
   - `mps_state_preparation` evolves the residual by `Operator(layer).adjoint()`, a dense matrix of `4**n` entries per layer; evolving by `layer.inverse()` avoids it.
4. **Smaller ones.**
   - `QuadraticSignalSampleBasedPhasePropagator` accepts any signal of one sign, not only quadratic ones; renaming it changes the API.
   - `wave_optics.simulation.has_phase` relies on the default `atol=1e-8` of `np.isclose`, a hidden constant.
   - The composite strategies of `qiskit_pytest_helper.hypothesis_strategies` lack type annotations, and `qiskit_pytest_helper.constants.MAX_NUM_OF_CYCLES` has a TODO to derive its bound.
   - `qiu-quantum-simulation` of ROADMAP.md is planned, without a directory yet.

## Baseline

At commit `775401a`: Ruff and its format check pass, pyright reports 0 errors, and 556 tests pass with 99.03% coverage on Python 3.11. The strict documentation build was not verified in the restricted network of that session.
