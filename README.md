# qrq: quantum range queries over space-time data

qrq is a small research package that asks a precise question: for a closed
space-time box query over a static index of point records, when does a
coherent (quantum) filtering route need fewer priced resources than the best
exact classical route on the same index?

The records can come from any domain: vehicle and pedestrian trajectories,
ocean drifters, wildlife tracking collars, mobile sensor campaigns or places
of interest. Sources may be grouped by any user-defined label (a region, a
campaign, a fleet, ...), and qrq reports results per source and per group.

For every window it

1. builds three static bulk-loaded indexes over the same records
   (`packed_rtree`, `tb_tree`, `kd_tree`, fan-out 4) with a compiled C++
   backend;
2. extracts a matched access plan: the first-witness frontier used by the
   quantum route and two exact classical traversals;
3. counts the resources of five matched-output routes (`QRQ_FW`, `C_BLOCK`,
   `C_ENUM`, `C_TABLE_BLOCK`, `C_TABLE_ENUM`);
4. prices them with an explicit price table and reports the envelope
   `Q` (best quantum), `C` (best classical) and `D = log2(Q / C)`.

qrq is a resource-accounting model with explicitly priced oracles. It does not
simulate large-scale quantum circuits, does not measure hardware run time and
does not claim a hardware speed-up.

![Accounting flow](docs/images/accounting.png)

Point records are indexed three ways. Quantum filtering and the classical
routes are priced on the same index, and the envelope keeps the cheaper
quantum cost and the cheaper classical cost.

![Method overview](docs/images/method_overview.png)

The trajectory construction reads a space-time window through one tree. The
classical walk pays one I/O per visited node. The quantum route scans the
physical slots of a node, including empty padding slots, and post-selects the
matching records. Both routes return the same result set.

## Install

Requirements: Python >= 3.10, a C++17 compiler, CMake >= 3.15.
The PyPI distribution name is **`qrange`**, while the Python import module is **`qrq`**:

```bash
pip install qrange       # installs from PyPI (import as `import qrq`)
pip install .            # builds qrq._qrq_matched and qrq._qrq_semantic from source
pip install ".[test]"    # adds pytest and pandas
```

If the build tools are already present in the environment, `pip install
--no-build-isolation .` avoids downloading them.

## Quick example (synthetic data)

```python
import numpy as np
import qrq

rng = np.random.default_rng(7)
n = 20000
points = qrq.make_points(
    x=rng.normal(5000, 1500, n),
    y=rng.normal(5000, 1500, n),
    t=rng.uniform(0, 86400, n),
    entity=rng.integers(0, 200, n),
)

indexes = {kind: qrq.SpatioTemporalIndex.build(points, kind=kind) for kind in qrq.TREE_KINDS}
grid = qrq.WindowGrid(widths=(500, 1000, 2000), durations=(900, 3600, 21600),
                      centres=(43200,), anchor_step=3000.0)

for window in qrq.register_windows(cx=5000.0, cy=5000.0, grid=grid):
    if window.anchor_index != (1, 1):
        continue
    result = qrq.evaluate_window(indexes, window.box, qrq.L1, verify=True)
    if result.k:
        print(window.query_id, result.k, round(result.D, 3), result.quantum_tree,
              result.classical_tree, result.classical_route)
```

`verify=True` checks the index answer size against a brute-force count.

## Cost model in one paragraph

Each route has a classical resource vector (node reads, slot scans, exact
geometry tests, preparation metadata) and a quantum resource vector
(preparation gates, coherent record lookups, coherent geometry tests,
measurements, rank-register resets). With classical geometry price `g_c`,
lookup price `L`, coherent geometry price `g_q`, weight `lambda` and repeats
`r`, a route costs `classical + lambda * r * quantum`. For the quantum route
on a non-empty window this separates into

    Q = P + (M / K) H

where `M` is the candidate domain prepared at the first-witness frontier,
`K = k` the exact answer size, `M / K` the expected number of trials,
`H = lambda r (G + 2L + g_q + 1 + b)` the cost of one trial (`G` preparation
gates, `b` rank bits) and `P` the trial-independent prefix (frontier
discovery and metadata plus `lambda r (2L - b)`). The main published scenario
`L1` uses `g_c = 1, L = 100, g_q = 10000, lambda = 1, r = 1`.
`Q` is the minimum quantum cost over the three indexes, `C` the minimum over
the three indexes and the four classical routes. `D < 0` means the quantum
route is cheaper. See `docs/interfaces.md` for every interface.

## Sensitivity and task analyses

* **Amplitude amplification in the envelope.** `evaluate_window(...,
  amplified=True)` and `qrq.ledger.reproduce(..., amplified=True)` also admit
  unknown-K amplitude amplification (`QRQ_AA`, `qrq.amplitude`) on the
  quantum tree selected by the first-witness costs, `Q = min(Q_FW, Q_AA)`,
  as in the published sensitivity analysis.
* **Exact price sweep (`qrq.sweep`).** Re-prices the per-tree endpoints of a
  fixed cohort over a grid of coherent lookup and coherent geometry prices,
  reselects both tree minima at every point and summarises lower windows,
  median `Q/C`, forward and reverse pairs and their change relative to `L1`,
  pooled, per source and per group.
Comparing reconstruction tasks, and reproducing one study's published
tables, belongs to a study package that depends on qrq rather than to qrq
itself.

```python
from qrq import sweep
from qrq.ledger import reproduce

cohort = sweep.cohort_from_reproduction(reproduce("/path/to/evidence"))
tables = sweep.sweep(cohort, sweep.price_grid())   # 45 points, L1 first
```

## Semantic trees and reversible predicate circuits (0.3.0)

Version 0.3.0 extends the core with a compiled semantic trajectory backend
(`qrq.SemanticTrajectoryTree3D` and `qrq.SemanticTrajectoryTree4D`) and
constant-folded reversible Boolean predicate circuits (`qrq.semantic_circuits`):

```python
import numpy as np
import qrq

# Synthesize a reversible category-interval disjunction oracle in {X, CX, CCX}
circ = qrq.interval_set_circuit(cat_bits=8, intervals=[(1, 3), (10, 12)])
print(circ["qubits"], circ["ancillas"], circ["counts"])

# Build 3-D summary-pruned and native 4-D semantic trajectory indexes
n = 1024
rng = np.random.default_rng(42)
starts = rng.uniform(0.0, 0.9, size=(n, 3))
ends = np.clip(starts + rng.uniform(0.0, 0.05, size=(n, 3)), 0.0, 1.0)
trajs = np.arange(n, dtype=np.int64) // 4
cats = rng.integers(0, 16, size=n, dtype=np.int32)
emb = rng.integers(-8, 8, size=(n, 16), dtype=np.int16)

tree3d = qrq.SemanticTrajectoryTree3D(starts, ends, trajs, cats, emb, 4, "packed_rtree")
tree4d = qrq.SemanticTrajectoryTree4D(starts, ends, trajs, cats, emb, 4, "packed_rtree")
res = tree3d.query_category(0.1, 0.6, 0.1, 0.6, 0.1, 0.6, [(1, 3)], mode="sum", verify=True)
print(res["k_S"], res["classical_io"], res["scan_slots"], res["internal_witness"])
```

## Ecosystem and specifications

qrq is the shared core for quantum range queries over spatio-temporal and
semantic records from any domain: mobility traces, ocean drifters, wildlife
tracks, places and their descriptions. Version 0.2.0 (`qrange==0.2.0`) remains
the frozen spatio-temporal reference release, while 0.3.0 (`qrange==0.3.0`)
adds the 3-D/4-D semantic trajectory backend and reversible semantic predicate
circuits:

* `docs/specs/records.md`: point records (implemented) and place (POI)
  records with per-row licences, sidecars and dataset manifests;
* `docs/specs/semantic.md`: interval, embedding-similarity and circuit
  predicates, and how they enter `Q = P + (M/K) H` and the ledgers;
* `docs/specs/plugins.md`: entry-point groups for datasets, encoders,
  indexes, routes and price tables, with conformance rules.

The release plan is in `docs/roadmap.md`; contribution rules are in
`CONTRIBUTING.md` and changes in `CHANGELOG.md`.

## Reproducibility

* The 3-D C++ backend (`cpp/trajectory_trees_3d.cpp`) and the core Python
  resource code are vendored from the reference implementation with unchanged
  algorithms. Every vendored file, its original SHA-256 and every edit are
  listed in `provenance/vendored_sources.json`; the test suite checks these
  hashes.
* The synthetic test suite runs anywhere and needs no study data. Reproducing
  a published study is the job of a separate package that depends on a pinned
  qrq version and reads that study's evidence.

## Repository layout

    cpp/                  C++17 backends (_qrq_matched and _qrq_semantic)
    src/qrq/              Python package and reversible semantic circuits
    src/qrq/_vendor/      vendored reference modules
    src/qrq/semantic/     semantic indexes, encoders and circuit exports
    provenance/           vendored-source manifest
    docs/                 interfaces and roadmap
    docs/specs/           draft specifications: records, semantic predicates, plugins
    tests/                synthetic tests

## License

MIT, see `LICENSE`. Citation metadata is in `CITATION.cff`.
