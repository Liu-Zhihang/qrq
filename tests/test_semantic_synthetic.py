"""Synthetic unit tests for semantic reversible circuits and 3D/4D semantic tree correctness."""
from __future__ import annotations

import itertools
import numpy as np
import pytest

import qrq
from qrq._qrq_semantic import SemanticTrajectoryTree3D, SemanticTrajectoryTree4D
from qrq.semantic import (
    SemanticTrajectoryTree3D as PublicTree3D,
    SemanticTrajectoryTree4D as PublicTree4D,
)
from qrq.semantic_circuits import (
    interval_set_circuit,
    pack_offset_embeddings,
    signed_embedding_ball_circuit,
    verify_circuit_on_samples,
)


def test_public_semantic_exports_and_version():
    assert qrq.__version__ == "0.3.0"
    assert qrq.SemanticTrajectoryTree3D is SemanticTrajectoryTree3D
    assert qrq.SemanticTrajectoryTree4D is SemanticTrajectoryTree4D
    assert PublicTree3D is SemanticTrajectoryTree3D
    assert PublicTree4D is SemanticTrajectoryTree4D
    assert qrq.interval_set_circuit is interval_set_circuit
    assert qrq.signed_embedding_ball_circuit is signed_embedding_ball_circuit


def make_synthetic_dataset(n: int = 512, dim: int = 16, bits: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.0, 0.9, size=(n, 3))
    dp = rng.uniform(0.0, 0.08, size=(n, 3))
    p1 = np.clip(p0 + dp, 0.0, 1.0)
    # Place trajectory IDs in small blocks so TB-tree groups nicely
    trajs = np.arange(n, dtype=np.int64) // 4
    cats = rng.integers(0, 11, size=n, dtype=np.int32)
    half = 1 << (bits - 1)
    emb = rng.integers(-half, half, size=(n, dim), dtype=np.int16)
    return p0, p1, trajs, cats, emb


def make_synthetic_queries(m: int = 1000, seed: int = 123):
    rng = np.random.default_rng(seed)
    qs = np.zeros((m, 6), dtype=np.float64)
    for i in range(m):
        for axis in range(3):
            w = float(rng.uniform(0.08, 0.45))
            lo = float(rng.uniform(0.0, 1.0 - w))
            qs[i, 2 * axis] = lo
            qs[i, 2 * axis + 1] = lo + w
    return qs


def test_interval_set_circuit_exhaustive():
    cat_bits = 4
    n_states = 1 << cat_bits
    packed = list(range(n_states))
    for intervals in ([(0, 0)], [(0, 2), (5, 5)], [(1, 1), (3, 4), (6, 8), (10, 10)]):
        circ = interval_set_circuit(cat_bits=cat_bits, intervals=intervals)
        expected = [1 if any(lo <= s <= hi for lo, hi in intervals) else 0 for s in range(n_states)]
        res = verify_circuit_on_samples(circ, packed, expected)
        assert res["all_ancillas_clean"]
        assert res["exact_truth_match"]


def test_signed_embedding_circuit_exhaustive_small():
    # Exhaustive check for d <= 2, b <= 3 (all negative, positive, and zero components)
    rng = np.random.default_rng(7)
    for d in (1, 2):
        for b in (2, 3):
            half = 1 << (b - 1)
            hi = half - 1
            all_v = list(itertools.product(range(-half, hi + 1), repeat=d))
            packed = [pack_offset_embeddings(v, b) for v in all_v]
            # Test mixed-sign query vectors + extreme thresholds
            for _ in range(8):
                q = [int(x) for x in rng.integers(-half, hi + 1, size=d)]
                dots = [sum(v[j] * q[j] for j in range(d)) for v in all_v]
                tau = int(rng.integers(min(dots) - 2, max(dots) + 3))
                circ = signed_embedding_ball_circuit(dim=d, emb_bits=b, query_vec=q, threshold=tau)
                expected = [1 if dot >= tau else 0 for dot in dots]
                res = verify_circuit_on_samples(circ, packed, expected)
                assert res["all_ancillas_clean"]
                assert res["exact_truth_match"]


def test_signed_embedding_circuit_random_10k():
    # Verify d=16, b=4 on 10,000 random signed vectors (bit-sliced in batches)
    rng = np.random.default_rng(2026)
    dim, bits, n_samples = 16, 4, 10000
    half = 1 << (bits - 1)
    q = rng.integers(-half, half, size=dim, dtype=np.int64).tolist()
    vecs = rng.integers(-half, half, size=(n_samples, dim), dtype=np.int64)
    dots = vecs @ np.asarray(q, dtype=np.int64)
    tau = int(np.quantile(dots, 0.90))

    circ = signed_embedding_ball_circuit(dim=dim, emb_bits=bits, query_vec=q, threshold=tau)
    assert circ["counts"]["total_logical_gates"] > 0

    packed = [pack_offset_embeddings(v, bits) for v in vecs]
    expected = [1 if int(dot) >= tau else 0 for dot in dots]
    # Run in chunks of 1,000 lanes (500 f0 + 500 f1) for fast bit-sliced simulation
    for start in range(0, n_samples, 500):
        res = verify_circuit_on_samples(circ, packed[start : start + 500], expected[start : start + 500])
        assert res["all_ancillas_clean"]
        assert res["exact_truth_match"]


def test_synthetic_trees_brute_coverage_witnesses():
    starts, ends, trajs, cats, emb = make_synthetic_dataset(n=512, dim=16, bits=4, seed=42)
    queries = make_synthetic_queries(m=100, seed=99)
    qvec = np.array([2, -3, 1, -4, 3, -2, 0, 5, -1, 4, -2, 3, 1, -5, 2, -1], dtype=np.int16)
    dots = emb.astype(np.int64) @ qvec.astype(np.int64)
    tau = int(np.quantile(dots, 0.85))
    ivs = [(0, 2), (6, 7)]

    for tree_type, fanout in [("packed_rtree", 4), ("tb_tree", 4), ("kd_tree", 2)]:
        t3 = SemanticTrajectoryTree3D(starts, ends, trajs, cats, emb, fanout, tree_type)
        t4 = SemanticTrajectoryTree4D(starts, ends, trajs, cats, emb, fanout, tree_type)
        assert t4.verify_contains_all_records_once()

        for q in queries:
            xmin, xmax, ymin, ymax, tmin, tmax = map(float, q)
            for mode in ("plain", "sum"):
                r_cat = dict(t3.query_category(xmin, xmax, ymin, ymax, tmin, tmax, ivs, mode, True))
                assert r_cat["brute_matches_kS"]
                assert r_cat["candidate_covers_answers"]
                assert r_cat["witness_subtrees_valid"]

                r_emb = dict(t3.query_embedding(xmin, xmax, ymin, ymax, tmin, tmax, qvec, tau, mode, True))
                assert r_emb["brute_matches_kS"]
                assert r_emb["candidate_covers_answers"]
                assert r_emb["witness_subtrees_valid"]

                r_hyb = dict(t3.query_hybrid(xmin, xmax, ymin, ymax, tmin, tmax, ivs, qvec, tau, mode, True))
                assert r_hyb["brute_matches_kS"]
                assert r_hyb["candidate_covers_answers"]
                assert r_hyb["witness_subtrees_valid"]

            r_4d = dict(t4.query_category_4d(xmin, xmax, ymin, ymax, tmin, tmax, ivs, True))
            assert r_4d["brute_matches_kS"]
            assert r_4d["candidate_covers_answers"]
            assert r_4d["witness_subtrees_valid"]

            r_h4 = dict(t4.query_hybrid_4d(xmin, xmax, ymin, ymax, tmin, tmax, ivs, qvec, tau, True))
            assert r_h4["brute_matches_kS"]
            assert r_h4["candidate_covers_answers"]

        b_h4 = t4.batch_query_hybrid_4d(queries, ivs, qvec, tau, 4)
        for i_q, q in enumerate(queries):
            r_s = dict(t4.query_hybrid_4d(*map(float, q), ivs, qvec, tau, False))
            assert int(b_h4["k_S"][i_q]) == int(r_s["k_S"])
            assert int(b_h4["classical_io"][i_q]) == int(r_s["classical_io"])
            assert int(b_h4["scan_slots"][i_q]) == int(r_s["scan_slots"])


@pytest.mark.parametrize("max_cat", [10, 215])
def test_batch_multi_category_bit_exact_equivalence(max_cat: int):
    """Verify bit-exact equivalence of multi-predicate DP batch methods vs scalar/single-pred references."""
    n = 513  # non-power-of-two -> exercises padding (!entry.valid) leaf slots
    rng = np.random.default_rng(1000 + max_cat)
    p0 = rng.uniform(0.05, 0.85, size=(n, 3))
    dp = rng.uniform(0.0, 0.12, size=(n, 3))
    p1 = np.clip(p0 + dp, 0.0, 1.0)
    trajs = np.arange(n, dtype=np.int64) // 4
    cats = rng.integers(0, max_cat + 1, size=n, dtype=np.int32)
    empty_emb = np.empty((n, 0), dtype=np.int16)

    # 200 queries mixing normal boxes, giant boxes (contains3(qb, root)), and tiny boxes (k_S == 0)
    qs = np.zeros((200, 6), dtype=np.float64)
    qs[:160] = make_synthetic_queries(m=160, seed=2026 + max_cat)
    for idx in range(160, 180):
        qs[idx] = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    for idx in range(180, 200):
        lo = rng.uniform(0.1, 0.9, size=3)
        qs[idx] = [lo[0], lo[0] + 1e-6, lo[1], lo[1] + 1e-6, lo[2], lo[2] + 1e-6]

    preds = [
        [],
        [(0, 0)],
        [(0, 2)],
        [(max_cat // 2, max_cat // 2 + 5)],
        [(0, 1), (4, 5)],
        [(0, 0), (3, 3), (7, 7)],
        [(1, 2), (5, 5), (8, 9), (max_cat - 1, max_cat)],
        [(0, 0), (2, 2), (4, 4), (6, 6), (8, 8), (max_cat - 2, max_cat)],
    ]

    cols_plain = [
        "k_geo", "k_S", "classical_io", "classical_semantic_tests",
        "scan_slots", "frontier_nodes", "w", "h", "internal_witness",
    ]
    cols_sub = [
        "k_S", "classical_io", "classical_semantic_tests",
        "scan_slots", "frontier_nodes", "w", "h", "internal_witness",
    ]

    for tree_type, fanout in [("packed_rtree", 4), ("tb_tree", 4), ("kd_tree", 2)]:
        t3 = SemanticTrajectoryTree3D(p0, p1, trajs, cats, empty_emb, fanout, tree_type)
        t4 = SemanticTrajectoryTree4D(p0, p1, trajs, cats, empty_emb, fanout, tree_type)

        multi_p = t3.batch_query_category_multi_plain(qs, preds, 4)
        multi_s = t3.batch_query_category_multi_sum(qs, preds, 4)
        multi_4 = t4.batch_query_category_multi_4d(qs, preds, 4)
        assert len(multi_p) == len(preds)
        assert len(multi_s) == len(preds)
        assert len(multi_4) == len(preds)

        for p_idx, ivs in enumerate(preds):
            ref_s = t3.batch_query_category(qs, ivs, "sum", False, 4)
            ref_4 = t4.batch_query_category_4d(qs, ivs, 4)
            for col in cols_sub:
                assert np.array_equal(multi_s[p_idx][col], ref_s[col]), f"sum mismatch {tree_type} p={p_idx} col={col}"
                assert np.array_equal(multi_4[p_idx][col], ref_4[col]), f"4d mismatch {tree_type} p={p_idx} col={col}"

            # Compare multi_plain against scalar query_category(..., mode="plain") on every query
            rp = multi_p[p_idx]
            for i_q, q in enumerate(qs):
                ref_q = t3.query_category(float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4]), float(q[5]), ivs, "plain", False)
                for col in cols_plain:
                    got_val = int(rp[col][i_q])
                    exp_val = int(ref_q[col])
                    assert got_val == exp_val, (
                        f"plain mismatch {tree_type} max_cat={max_cat} p={p_idx} q={i_q} col={col}: got={got_val} exp={exp_val}"
                    )
