"""Time the OCR feature step (RapidOCR PP-OCRv4, the features.py call) on N images, single process, CPU or GPU engine.
Prints the providers the ONNX sessions ACTUALLY run on (get_available_providers() can list CUDA while the CUDA
libraries are missing, and onnxruntime then silently falls back to the CPU).
CPU/GPU throughput with several processes: `GALAXUS_OCR_CUDA=1 python -m src.features --parts dev --limit N --workers K`.
usage (from the code root): python hf/ocr_bench.py <images_dir> [N] [--cuda]"""
import os, sys, time
sys.path.insert(0, os.getcwd())
from PIL import Image
from src import features as F


def sessions(obj, depth=0, seen=None):
    """The onnxruntime InferenceSessions inside a RapidOCR engine (det/cls/rec), found by walking attributes."""
    import onnxruntime as ort
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth > 4: return []
    seen.add(id(obj))
    if isinstance(obj, ort.InferenceSession): return [obj]
    out = []
    for v in getattr(obj, "__dict__", {}).values(): out += sessions(v, depth + 1, seen)
    return out


d, n, cuda = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 200, "--cuda" in sys.argv
print("onnxruntime CUDA provider listed:", F.ocr_cuda_available(), "| requested cuda:", cuda, flush=True)
eng = F.get_ocr_engine(threads=os.cpu_count() or 1, use_cuda=cuda)
prov = [s.get_providers()[0] for s in sessions(eng)]
print("OCR sessions actually run on:", prov, flush=True)
files = sorted(os.listdir(d))[:n]
load = lambda f: Image.open(os.path.join(d, f)).convert("RGB")
for f in files[:3]: F.ocr_stats(load(f), eng)  # warm-up
t = time.time()
for f in files: F.ocr_stats(load(f), eng)
w = time.time() - t
dev = "GPU" if prov and all(p == "CUDAExecutionProvider" for p in prov) else "CPU" if prov else "?"
print(f"OCR {dev} (sessions on {sorted(set(prov))}) single process: {len(files)} images in {w:.1f}s = {len(files) / w:.2f} img/s", flush=True)
