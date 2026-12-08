"""Semantic range-query indexes, encoders, and reversible predicate circuits.

This sub-package provides:

* Compiled C++ semantic trajectory indexes (:class:`SemanticTrajectoryTree3D`
  with node-level category bitmask summaries, internal existence witnesses, and
  quantized embedding envelopes; and native 4-D :class:`SemanticTrajectoryTree4D`
  for ``(x, y, t, category)`` indexing across ``packed_rtree``, ``tb_tree``,
  and ``kd_tree``);
* Constant-folded reversible semantic predicate circuits lowered to exact
  ``{X, CX, CCX}`` with ancilla uncomputation (:func:`interval_set_circuit`,
  :func:`signed_embedding_ball_circuit`, and bit-sliced truth-table/ancilla
  verification helpers);
* Lightweight Python protocols and encoders (:class:`SemanticEncoder`,
  :class:`CategoricalIntervalEncoder`, and :class:`SemanticBox`).
"""
from ..semantic_circuits import (
    BooleanBuilder,
    execute_lanes,
    gate_counts,
    interval_set_circuit,
    pack_offset_embeddings,
    signed_embedding_ball_circuit,
    unpack_lanes,
    verify_circuit_on_samples,
)
from .box import SemanticBox
from .categorical import CategoricalIntervalEncoder
from .protocols import SemanticEncoder

_SEMANTIC_BACKEND_ATTRS = ("SemanticTrajectoryTree3D", "SemanticTrajectoryTree4D")


def __getattr__(name: str):
    if name in _SEMANTIC_BACKEND_ATTRS:
        try:
            from .. import _qrq_semantic
        except ImportError as exc:
            raise ImportError(
                "qrq._qrq_semantic is not built; install qrange/qrq with a C++17 toolchain ('pip install .')."
            ) from exc
        return getattr(_qrq_semantic, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BooleanBuilder",
    "CategoricalIntervalEncoder",
    "SemanticBox",
    "SemanticEncoder",
    "SemanticTrajectoryTree3D",
    "SemanticTrajectoryTree4D",
    "execute_lanes",
    "gate_counts",
    "interval_set_circuit",
    "pack_offset_embeddings",
    "signed_embedding_ball_circuit",
    "unpack_lanes",
    "verify_circuit_on_samples",
]
