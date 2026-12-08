"""Reversible semantic predicate circuits lowered to exact {X, CX, CCX} with ancilla uncomputation.

Implements constant-folded reversible circuits for semantic range predicates:
  - interval_set_circuit: r-interval closed disjunction [lo_m, hi_m] for DFS category taxonomy codes.
  - signed_embedding_ball_circuit: signed quantized inner-product threshold circuit sum_j v_j * q_j >= tau,
    using offset binary representation u_j = v_j + 2^(b-1) and bitwise negation for negative q_j
    (never truncating negative components to zero).
  - Bit-sliced verification helpers (execute_lanes, unpack_lanes, verify_circuit_on_samples).
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

ZERO, ONE = -1, -2
GATE_KEYS = ("X", "CX", "CCX", "H", "RY", "Z", "MEASURE")


def gate_counts(gates: Sequence[Tuple]) -> Dict[str, int]:
    count = Counter(g[0] for g in gates)
    res = {key: int(count[key]) for key in GATE_KEYS}
    res["total_logical_gates"] = sum(res[k] for k in ("X", "CX", "CCX", "H", "RY", "Z"))
    return res


def const_bits(value: int, width: int) -> List[int]:
    if value < 0 or value >= (1 << width):
        raise ValueError(f"Constant {value} out of range for {width} bits")
    return [ONE if ((value >> b) & 1) else ZERO for b in range(width)]


class BooleanBuilder:
    """Fresh-wire XOR/AND network lowered to X, CX and exact Toffoli (CCX) with constant folding."""

    def __init__(self, inputs: int):
        self.inputs = inputs
        self.width = inputs
        self.gates: List[Tuple] = []
        self.cache: Dict[Tuple, int] = {}

    def node(self, key: Tuple, controls: Sequence[Tuple[str, Tuple[int, ...]]]) -> int:
        if key in self.cache:
            return self.cache[key]
        wire = self.width
        self.width += 1
        for op, cs in controls:
            self.gates.append((op, *cs, wire))
        self.cache[key] = wire
        return wire

    def neg(self, a: int) -> int:
        if a == ZERO:
            return ONE
        if a == ONE:
            return ZERO
        return self.node(("not", a), [("X", ()), ("CX", (a,))])

    def xor(self, a: int, b: int) -> int:
        if a == b:
            return ZERO
        if a == ZERO:
            return b
        if b == ZERO:
            return a
        if a == ONE:
            return self.neg(b)
        if b == ONE:
            return self.neg(a)
        a, b = sorted((a, b))
        return self.node(("xor", a, b), [("CX", (a,)), ("CX", (b,))])

    def land(self, a: int, b: int) -> int:
        if a == ZERO or b == ZERO:
            return ZERO
        if a == ONE:
            return b
        if b == ONE or a == b:
            return a
        a, b = sorted((a, b))
        return self.node(("and", a, b), [("CCX", (a, b))])

    def lor(self, a: int, b: int) -> int:
        return self.xor(self.xor(a, b), self.land(a, b))

    def all(self, bits: Sequence[int]) -> int:
        result = ONE
        for b in bits:
            result = self.land(result, b)
        return result

    def any(self, bits: Sequence[int]) -> int:
        result = ZERO
        for b in bits:
            result = self.lor(result, b)
        return result

    def add_with_carry(self, a: Sequence[int], b: Sequence[int], carry: int = ZERO) -> List[int]:
        """Unsigned addition of arbitrary-width bit vectors, returning max(len(a), len(b)) + 1 bits."""
        w = max(len(a), len(b))
        pa = list(a) + [ZERO] * (w - len(a))
        pb = list(b) + [ZERO] * (w - len(b))
        output: List[int] = []
        for x, y in zip(pa, pb):
            xy = self.xor(x, y)
            output.append(self.xor(xy, carry))
            carry = self.xor(self.land(x, y), self.land(xy, carry))
        output.append(carry)
        while len(output) > 1 and output[-1] == ZERO:
            output.pop()
        return output

    def balanced_sum(self, terms: Sequence[Sequence[int]]) -> List[int]:
        """Balanced binary adder tree reduction for minimum bit-width growth and gate count."""
        if not terms:
            return [ZERO]
        layer = [list(t) for t in terms]
        while len(layer) > 1:
            next_layer: List[List[int]] = []
            for i in range(0, len(layer), 2):
                if i + 1 < len(layer):
                    next_layer.append(self.add_with_carry(layer[i], layer[i + 1]))
                else:
                    next_layer.append(layer[i])
            layer = next_layer
        return layer[0]

    def unsigned_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        """Unsigned multiplication a * b. Folds to controlled shifted additions when b is constant."""
        partials: List[List[int]] = []
        for j, bit in enumerate(b):
            if bit == ZERO:
                continue
            row = [ZERO] * j + [self.land(v, bit) for v in a]
            partials.append(row)
        if not partials:
            return [ZERO]
        return self.balanced_sum(partials)

    def ule(self, a: Sequence[int], b: Sequence[int]) -> int:
        """Unsigned comparison a <= b across arbitrary bit widths."""
        w = max(len(a), len(b))
        pa = list(a) + [ZERO] * (w - len(a))
        pb = list(b) + [ZERO] * (w - len(b))
        less, equal = ZERO, ONE
        for x, y in zip(pa, pb):
            same = self.neg(self.xor(x, y))
            less = self.lor(self.land(self.neg(x), y), self.land(same, less))
            equal = self.land(equal, same)
        return self.lor(less, equal)

    def clean_copy(self, result: int, target: int) -> List[Tuple]:
        body = self.gates.copy()
        if result == ZERO:
            copy: List[Tuple] = []
        elif result == ONE:
            copy = [("X", target)]
        else:
            copy = [("CX", result, target)]
        return body + copy + list(reversed(body))


def execute_lanes(gates: Sequence[Tuple], qubits: int, states: Sequence[int]) -> List[int]:
    """Exact reversible gate simulation on arbitrary integer basis labels, bit-sliced."""
    if not states:
        raise ValueError("empty basis batch")
    lane_count = len(states)
    if any(v < 0 or v.bit_length() > qubits for v in states):
        raise ValueError("basis outside allocated register")
    mask = (1 << lane_count) - 1
    wires = [0] * qubits
    active = max((v.bit_length() for v in states), default=0)
    for bit in range(active):
        flags = np.fromiter(((s >> bit) & 1 for s in states), dtype=np.uint8, count=lane_count)
        wires[bit] = int.from_bytes(np.packbits(flags, bitorder="little").tobytes(), "little")
    for gate in gates:
        op, *indices = gate
        target = indices[-1]
        if op == "X":
            wires[target] ^= mask
        elif op == "CX":
            wires[target] ^= wires[indices[0]]
        elif op == "CCX":
            wires[target] ^= wires[indices[0]] & wires[indices[1]]
        else:
            raise ValueError(f"Unsupported non-Boolean gate {op}")
    return wires


def unpack_lanes(wires: Sequence[int], count: int) -> List[int]:
    out = [0] * count
    for bit, lane in enumerate(wires):
        if not lane:
            continue
        packed = lane.to_bytes((count + 7) // 8, "little")
        flags = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[:count]
        for i in np.flatnonzero(flags):
            out[int(i)] |= 1 << bit
    return out


def interval_set_circuit(
    cat_bits: int,
    intervals: Sequence[Tuple[int, int]],
    constant_compiled: bool = True,
) -> Dict:
    """Synthesizes a constant-folded reversible circuit testing s in U_{m=1}^r [lo_m, hi_m]."""
    r = max(1, len(intervals))
    if constant_compiled:
        inputs = cat_bits + 2
        b = BooleanBuilder(inputs)
        s_wires = list(range(cat_bits))
        valid, flag = inputs - 2, inputs - 1
        interval_hits = []
        for lo, hi in intervals:
            lo_w = const_bits(int(lo), cat_bits)
            hi_w = const_bits(int(hi), cat_bits)
            interval_hits.append(b.land(b.ule(lo_w, s_wires), b.ule(s_wires, hi_w)))
    else:
        inputs = cat_bits * (1 + 2 * r) + 2
        b = BooleanBuilder(inputs)
        s_wires = list(range(cat_bits))
        valid, flag = inputs - 2, inputs - 1
        interval_hits = []
        for m in range(r):
            base = cat_bits * (1 + 2 * m)
            lo_w = list(range(base, base + cat_bits))
            hi_w = list(range(base + cat_bits, base + 2 * cat_bits))
            interval_hits.append(b.land(b.ule(lo_w, s_wires), b.ule(s_wires, hi_w)))

    cond = b.land(valid, b.any(interval_hits)) if interval_hits else ZERO
    gates = b.clean_copy(cond, flag)
    return dict(
        oracle_kind="interval_set",
        cat_bits=cat_bits,
        num_intervals=len(intervals),
        constant_compiled=constant_compiled,
        inputs=inputs,
        qubits=b.width,
        ancillas=b.width - inputs,
        valid=valid,
        flag=flag,
        gates=gates,
        counts=gate_counts(gates),
    )


def signed_embedding_ball_circuit(
    dim: int,
    emb_bits: int,
    query_vec: Sequence[int],
    threshold: int,
) -> Dict:
    """Constant-folded signed quantized inner-product circuit: sum_j v_j * q_j >= threshold.

    Signed components v_j, q_j in [-2^(b-1), 2^(b-1) - 1] (no zero truncation!).
    Record register stores offset-binary u_j = v_j + 2^(b-1) in [0, 2^b - 1].
    Using identity for negative q_j = -|q_j|:
        v_j * q_j = (2^(b-1) - u_j) * |q_j|
                  = ((2^b - 1 - u_j) - (2^(b-1) - 1)) * |q_j|
        where (2^b - 1 - u_j) is exact bitwise negation `~u_j` (no borrow/carry needed!).
    Summing over all j:
        sum_j (m_j * |q_j|) >= tau + 2^(b-1)*sum_{q_j>=0} q_j + (2^(b-1)-1)*sum_{q_j<0} |q_j|
    where m_j = u_j if q_j >= 0 else ~u_j.
    Notice:
        u_j * |q_j| has v_j*q_j = u_j*q_j - 2^(b-1)*q_j.
        ~u_j * |q_j| = (2^b - 1 - u_j)*(-q_j) = (-q_j)*(2^(b-1) - 1) - q_j*(u_j - 2^(b-1)) = |q_j|*(2^(b-1)-1) + v_j*q_j!
    Therefore:
        sum_j m_j * |q_j| = sum_j v_j*q_j + 2^(b-1)*sum_{q_j>=0} q_j + (2^(b-1)-1)*sum_{q_j<0} |q_j|.
    Every term m_j * |q_j| >= 0 is strictly unsigned, enabling pure positive balanced addition!
    """
    if emb_bits < 2:
        raise ValueError("signed b-bit representation requires emb_bits >= 2")
    if len(query_vec) != dim:
        raise ValueError("query_vec length must equal dim")

    half = 1 << (emb_bits - 1)
    max_u = (1 << emb_bits) - 1
    inputs = dim * emb_bits + 2
    b = BooleanBuilder(inputs)
    valid, flag = inputs - 2, inputs - 1

    shift_const = 0
    max_unsigned_sum = 0
    products: List[List[int]] = []

    for j in range(dim):
        qj = int(query_vec[j])
        if qj < -half or qj > max_u - half:
            raise ValueError(f"query component q[{j}]={qj} out of signed {emb_bits}-bit range [{-half}, {max_u - half}]")
        if qj == 0:
            continue
        r_wires = list(range(j * emb_bits, (j + 1) * emb_bits))
        if qj > 0:
            mag = qj
            shift_const += half * mag
            eff_wires = r_wires
        else:
            mag = -qj
            shift_const += (half - 1) * mag
            eff_wires = [b.neg(w) for w in r_wires]
        max_unsigned_sum += max_u * mag
        products.append(b.unsigned_mul(eff_wires, const_bits(mag, emb_bits)))

    eff_thresh = int(threshold) + shift_const
    if eff_thresh <= 0:
        hit = ONE
    elif eff_thresh > max_unsigned_sum:
        hit = ZERO
    else:
        dot_sum = b.balanced_sum(products)
        t_bits = max(len(dot_sum), eff_thresh.bit_length())
        t_wires = const_bits(eff_thresh, t_bits)
        hit = b.ule(t_wires, dot_sum)

    cond = b.land(valid, hit)
    gates = b.clean_copy(cond, flag)
    return dict(
        oracle_kind="signed_embedding_ball",
        dim=dim,
        emb_bits=emb_bits,
        threshold=int(threshold),
        eff_threshold=eff_thresh,
        constant_compiled=True,
        inputs=inputs,
        qubits=b.width,
        ancillas=b.width - inputs,
        valid=valid,
        flag=flag,
        gates=gates,
        counts=gate_counts(gates),
    )


def pack_offset_embeddings(vec_row: Sequence[int], emb_bits: int) -> int:
    """Pack a single signed integer vector v into unsigned offset-binary integer for bit-sliced verification."""
    half = 1 << (emb_bits - 1)
    mask = (1 << emb_bits) - 1
    packed = 0
    for j, v in enumerate(vec_row):
        u = int(v) + half
        if u < 0 or u > mask:
            raise ValueError(f"value {v} out of signed {emb_bits}-bit range")
        packed |= u << (j * emb_bits)
    return packed


def verify_circuit_on_samples(
    circuit: Dict,
    packed_inputs: Sequence[int],
    expected_flags: Sequence[int],
) -> Dict:
    """Bit-sliced simulation verifying exact truth-table agreement and 100% clean ancilla reset."""
    valid_wire = circuit["valid"]
    flag_wire = circuit["flag"]
    qubits = circuit["qubits"]

    states_f0 = [val | (1 << valid_wire) for val in packed_inputs]
    states_f1 = [val | (1 << valid_wire) | (1 << flag_wire) for val in packed_inputs]
    all_states = states_f0 + states_f1

    wires = execute_lanes(circuit["gates"], qubits, all_states)
    outputs = unpack_lanes(wires, len(all_states))

    n = len(packed_inputs)
    for idx, (inp, out) in enumerate(zip(all_states, outputs)):
        diff = (inp ^ out) & ~(1 << flag_wire)
        if diff != 0:
            raise AssertionError(f"Dirty ancilla or corrupted input at sample {idx}: diff={bin(diff)}")
        exp = expected_flags[idx % n]
        init_f = 0 if idx < n else 1
        actual_f = (out >> flag_wire) & 1
        if actual_f != (init_f ^ exp):
            raise AssertionError(
                f"Flag mismatch at sample {idx}: expected {init_f ^ exp}, got {actual_f}"
            )
    return dict(
        verified_samples=len(all_states),
        all_ancillas_clean=True,
        exact_truth_match=True,
    )
