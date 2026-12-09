"""Cost of the two models of the app: parameters, multiply-accumulate operations, file size, CPU time and memory.

    python -m domainshift.benchmark --model_dir mobile/assets/model --out result/benchmark

Time and memory are measured with ONNX Runtime on the CPU of the machine that runs the command (not on a phone). Every
model is measured in a fresh process, so the memory of one does not hide in the other.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MODELS = {"gate": ("gate.onnx", "lesion_probability"), "classifier": ("skin_lesion.onnx", "probabilities")}
PHOTO = (4032, 3024)  # a 12-megapixel phone photo, for the preprocessing time


# ------------------------------------------------------------------------------------------- complexity
def count_parameters(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def count_macs(module, size: int = 224) -> int:
    """Multiply-accumulate operations of one forward pass, counted over the convolution and linear layers."""
    import torch
    import torch.nn as nn
    total = [0]

    def conv(m, _, out):
        kh, kw = m.kernel_size
        total[0] += out.shape[-2] * out.shape[-1] * m.out_channels * kh * kw * m.in_channels // m.groups

    def linear(m, _, out):
        total[0] += m.in_features * m.out_features

    hooks = [m.register_forward_hook(conv if isinstance(m, nn.Conv2d) else linear)
             for m in module.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        with torch.no_grad():
            module.eval()(torch.zeros(1, 3, size, size))
    finally:
        for h in hooks:
            h.remove()
    return int(total[0])


def complexity() -> dict:
    from .gate import GateNet
    from .models import Classifier
    nets = {"gate": GateNet(pretrained=False), "classifier": Classifier("efficientnet_b0", 6, pretrained=False)}
    return {name: {"parameters": count_parameters(net), "macs": count_macs(net)} for name, net in nets.items()}


# ------------------------------------------------------------------------------------------- memory and time
def memory_mb() -> tuple[float, float]:
    """(current, peak) resident memory of this process in MiB."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak", "current", "qpp", "qp", "qpnp", "qnp", "page", "peak_page")]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.current / 2 ** 20, counters.peak / 2 ** 20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 20 if sys.platform == "darwin" else 1024)
    return peak, peak


def measure(model_path: str, output: str, runs: int = 30) -> dict:
    """Load one ONNX model and time it (called in a process of its own)."""
    import onnxruntime as ort
    before = memory_mb()[0]
    t0 = time.perf_counter()
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    load_ms = 1000 * (time.perf_counter() - t0)
    pixels = np.random.default_rng(0).integers(0, 256, (1, 256, 256, 3), dtype=np.uint8)
    session.run([output], {"pixels": pixels})  # the first run includes one-off setup
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run([output], {"pixels": pixels})
        times.append(1000 * (time.perf_counter() - t0))
    after, peak = memory_mb()
    return {"load_ms": load_ms, "median_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90)),
            "runs": runs, "memory_added_mb": after - before, "process_peak_mb": peak}


def preprocessing_ms(runs: int = 7) -> float:
    """Decode, centre-crop and resize a 12-megapixel JPEG as the training cache does (prepare.py)."""
    from PIL import Image

    from .prepare import _load_resize
    rng = np.random.default_rng(0)
    w, h = PHOTO
    low = rng.integers(60, 200, (h // 32, w // 32, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "photo.jpg")
        Image.fromarray(low).resize((w, h), Image.BICUBIC).save(path, quality=90)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _load_resize((path, 256))
            times.append(1000 * (time.perf_counter() - t0))
    return float(np.median(times))


# ------------------------------------------------------------------------------------------- environment
def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return " ".join(winreg.QueryValueEx(key, "ProcessorNameString")[0].split())
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment() -> dict:
    import onnxruntime
    import PIL
    return {"cpu": cpu_name(), "logical_cores": os.cpu_count(), "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), "onnxruntime": onnxruntime.__version__, "numpy": np.__version__,
            "pillow": PIL.__version__}


def run(model_dir, out_dir, apk: str | None = None) -> dict:
    model_dir = Path(model_dir)
    result = {"environment": environment(), "models": complexity()}
    root = Path(__file__).resolve().parent.parent
    for name, (file, output) in MODELS.items():
        path = (model_dir / file).resolve()
        child = subprocess.run([sys.executable, "-m", "domainshift.benchmark", "--measure", str(path), output],
                               cwd=root, capture_output=True, text=True, check=True)
        result["models"][name].update(json.loads(child.stdout.strip().splitlines()[-1]))
        result["models"][name]["file_mb"] = path.stat().st_size / 1e6
    result["preprocessing_ms"] = preprocessing_ms()
    result["preprocessing_photo"] = list(PHOTO)
    if apk and Path(apk).exists():
        result["apk_mb"] = Path(apk).stat().st_size / 1e6
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default="mobile/assets/model")
    ap.add_argument("--apk", default="release/skin-lesion-classifier-arm64-v8a.apk")
    ap.add_argument("--out", default="result/benchmark")
    ap.add_argument("--measure", nargs=2, metavar=("MODEL", "OUTPUT"), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.measure:
        print(json.dumps(measure(*args.measure)))
        return
    r = run(args.model_dir, args.out, args.apk)
    for name, m in r["models"].items():
        print(f"{name:10s} {m['parameters'] / 1e6:5.2f} M parameters, {m['macs'] / 1e6:6.1f} M MACs, "
              f"{m['file_mb']:5.1f} MB, {m['median_ms']:6.1f} ms, +{m['memory_added_mb']:.0f} MB memory")
    print(f"preprocessing of a {PHOTO[0]}x{PHOTO[1]} JPEG: {r['preprocessing_ms']:.0f} ms")


if __name__ == "__main__":
    main()
