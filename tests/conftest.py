"""Shared fixtures: a tiny streaming step graph with the exporter's exact I/O contract, built in memory.

`step_graph()` returns ONNX bytes (zero committed binaries) of a causal, stateful 10 ms step at 16 kHz:
    frame = [pcm_tail | pcm] (400 samples) -> tanh(frame @ W1) -> causal 4-tap conv over `conv_cache`
    -> gru_h' = tanh(conv @ W2 + gru_h @ U) -> probs = sigmoid(gru_h' @ W3 + b)
with outputs `probs`, `pcm_tail_out`, `conv_cache_out`, `gru_h_out` and the `isocue.*` metadata the exporter writes.
Keyword arguments break one part of the contract at a time for the fail-closed tests.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

SR, HOP, TAIL, CH, CTX, HID = 16000, 160, 240, 4, 3, 8
HEADS = ("stress", "laugh", "filler")
META = {
    "isocue.sample_rate": "16000",
    "isocue.hop_samples": "160",
    "isocue.step_us": "10000",
    "isocue.lookahead_us": "0",
    "isocue.outputs": ",".join(HEADS),
    "isocue.state": "pcm_tail,conv_cache,gru_h",
    "isocue.producer_id": "voice.rcs_expressive.v1",
    "isocue.weights_sha256": "sha256:" + "ab" * 32,
}


@functools.cache
def _step_graph(
    heads: tuple[str, ...], meta: tuple[tuple[str, str], ...], pcm_dim: Any, out_names: tuple[str, ...]
) -> bytes:
    rng = np.random.default_rng(1234)

    def const(name: str, array: np.ndarray) -> onnx.TensorProto:
        return numpy_helper.from_array(np.asarray(array), name)

    inits = [
        const("W1", rng.normal(0.0, 0.15, (TAIL + HOP, CH)).astype(np.float32)),
        const("K", rng.normal(0.0, 0.5, (1, CH, CTX + 1)).astype(np.float32)),
        const("W2", rng.normal(0.0, 0.8, (CH, HID)).astype(np.float32)),
        const("U", rng.normal(0.0, 0.4, (HID, HID)).astype(np.float32)),
        const("W3", rng.normal(0.0, 1.5, (HID, len(heads))).astype(np.float32)),
        const("b", rng.normal(0.0, 0.5, (len(heads),)).astype(np.float32)),
        const("tail_start", np.array([HOP], np.int64)),
        const("tail_end", np.array([TAIL + HOP], np.int64)),
        const("ctx_start", np.array([1], np.int64)),
        const("ctx_end", np.array([CTX + 1], np.int64)),
        const("ax1", np.array([1], np.int64)),
        const("ax2", np.array([2], np.int64)),
    ]
    probs, tail_out, cache_out, h_out = out_names
    nodes = [
        helper.make_node("Concat", ["pcm_tail", "pcm"], ["frame"], axis=1),
        helper.make_node("Slice", ["frame", "tail_start", "tail_end", "ax1"], [tail_out]),
        helper.make_node("MatMul", ["frame", "W1"], ["proj"]),
        helper.make_node("Tanh", ["proj"], ["feat"]),
        helper.make_node("Unsqueeze", ["feat", "ax2"], ["feat3"]),
        helper.make_node("Concat", ["conv_cache", "feat3"], ["window"], axis=2),
        helper.make_node("Slice", ["window", "ctx_start", "ctx_end", "ax2"], [cache_out]),
        helper.make_node("Mul", ["window", "K"], ["weighted"]),
        helper.make_node("ReduceSum", ["weighted", "ax2"], ["conv"], keepdims=0),
        helper.make_node("MatMul", ["conv", "W2"], ["xin"]),
        helper.make_node("MatMul", ["gru_h", "U"], ["hin"]),
        helper.make_node("Add", ["xin", "hin"], ["pre"]),
        helper.make_node("Tanh", ["pre"], [h_out]),
        helper.make_node("MatMul", [h_out, "W3"], ["lin"]),
        helper.make_node("Add", ["lin", "b"], ["logits"]),
        helper.make_node("Sigmoid", ["logits"], [probs]),
    ]
    graph = helper.make_graph(
        nodes,
        "isocue_test_step",
        [
            helper.make_tensor_value_info("pcm", TensorProto.FLOAT, [1, pcm_dim]),
            helper.make_tensor_value_info("pcm_tail", TensorProto.FLOAT, [1, TAIL]),
            helper.make_tensor_value_info("conv_cache", TensorProto.FLOAT, [1, CH, CTX]),
            helper.make_tensor_value_info("gru_h", TensorProto.FLOAT, [1, HID]),
        ],
        [
            helper.make_tensor_value_info(probs, TensorProto.FLOAT, [1, len(heads)]),
            helper.make_tensor_value_info(tail_out, TensorProto.FLOAT, [1, TAIL]),
            helper.make_tensor_value_info(cache_out, TensorProto.FLOAT, [1, CH, CTX]),
            helper.make_tensor_value_info(h_out, TensorProto.FLOAT, [1, HID]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)
    for key, value in meta:
        model.metadata_props.add(key=key, value=value)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def step_graph(
    *,
    heads: tuple[str, ...] = HEADS,
    meta: dict[str, str | None] | None = None,
    pcm_dim: Any = HOP,
    out_names: tuple[str, ...] = ("probs", "pcm_tail_out", "conv_cache_out", "gru_h_out"),
) -> bytes:
    """ONNX bytes of the test step graph; `meta` overrides (a None value drops the key)."""
    merged = {**META, "isocue.outputs": ",".join(heads), **(meta or {})}
    items = tuple((k, v) for k, v in merged.items() if v is not None)
    return _step_graph(tuple(heads), items, pcm_dim, out_names)


def session_of(model: bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


@pytest.fixture(scope="session")
def rcs_session() -> ort.InferenceSession:
    return session_of(step_graph())


def harmonic(f0: float, seconds: float, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(round(seconds * sr)) / sr
    return (amp / 2 * sum(np.sin(2 * np.pi * k * f0 * t + 0.3 * k) / k for k in range(1, 11))).astype(np.float32)


def speechlike(sr: int = SR) -> np.ndarray:
    """1.75 s of voiced segments, pauses and a burst of noise (deterministic)."""
    noise = (0.05 * np.random.default_rng(0).standard_normal(sr // 4)).astype(np.float32)
    gap = np.zeros(sr // 10, dtype=np.float32)
    return np.concatenate(
        [np.zeros(sr * 3 // 10, np.float32), harmonic(140, 0.6, sr), gap, harmonic(190, 0.5, sr), noise]
    )
