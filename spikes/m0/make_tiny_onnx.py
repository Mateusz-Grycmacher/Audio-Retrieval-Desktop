"""Writes out/smoke/tiny.onnx (8x8 MatMul) for the smoke app, so the app needs no `onnx`."""

from _common import OUT
from onnx import TensorProto, helper, save

g = helper.make_graph(
    [helper.make_node("MatMul", ["a", "b"], ["c"])],
    "mm",
    [helper.make_tensor_value_info(n, TensorProto.FLOAT, [8, 8]) for n in ("a", "b")],
    [helper.make_tensor_value_info("c", TensorProto.FLOAT, [8, 8])],
)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
m.ir_version = 10
(OUT / "smoke").mkdir(parents=True, exist_ok=True)
save(m, str(OUT / "smoke" / "tiny.onnx"))
