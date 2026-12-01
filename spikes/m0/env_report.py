"""S1: GPU/driver report and CUDA from pip wheels for CTranslate2 and ONNX Runtime."""

from __future__ import annotations

import platform

from _common import preload_cuda, save


def nvml_info() -> dict:
    import pynvml

    pynvml.nvmlInit()
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        cuda = pynvml.nvmlSystemGetCudaDriverVersion_v2()
        return {
            "gpu": pynvml.nvmlDeviceGetName(h),
            "driver": pynvml.nvmlSystemGetDriverVersion(),
            "driver_max_cuda": f"{cuda // 1000}.{cuda % 1000 // 10}",
            "vram_total_mb": mem.total // 2**20,
            "vram_free_mb": mem.free // 2**20,
        }
    finally:
        pynvml.nvmlShutdown()


def ct2_info() -> dict:
    import ctranslate2

    return {
        "version": ctranslate2.__version__,
        "cuda_devices": ctranslate2.get_cuda_device_count(),
        "cuda_compute_types": sorted(ctranslate2.get_supported_compute_types("cuda")),
    }


def ort_info() -> dict:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    # Tiny MatMul model to prove that the CUDA EP really runs, not just that it is listed.
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "b"], ["c"])],
        "mm",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [64, 64]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [64, 64]),
        ],
        [helper.make_tensor_value_info("c", TensorProto.FLOAT, [64, 64])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    sess = ort.InferenceSession(
        onnx._serialize(model) if hasattr(onnx, "_serialize") else model.SerializeToString(),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    a = np.ones((64, 64), dtype=np.float32)
    out = sess.run(None, {"a": a, "b": a})[0]
    return {
        "version": ort.__version__,
        "available": ort.get_available_providers(),
        "session_providers": sess.get_providers(),
        "matmul_ok": bool(out[0, 0] == 64.0),
    }


def main() -> None:
    report: dict = {"python": platform.python_version(), "os": platform.platform()}
    report["nvml"] = nvml_info()
    report["preloaded_libs"] = len(preload_cuda())
    for key, fn in (("ctranslate2", ct2_info), ("onnxruntime", ort_info)):
        try:
            report[key] = fn()
        except Exception as exc:  # spike: record the failure instead of stopping
            report[key] = {"error": repr(exc)}
    save("env_report", report)


if __name__ == "__main__":
    main()
