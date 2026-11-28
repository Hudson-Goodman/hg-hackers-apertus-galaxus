"""Live scoring endpoint, started by `train.py --serve PORT --load RUN ...` with the model already loaded (same weights,
prompt formatter, Orient V2 cue and pointer head as --predict). Every image is scored from scratch: CV stats + GPU OCR
(src.features.extract_features, exactly what features_<part>.parquet holds), Orient Anything V2 live, then one Apertus
forward pass. Nothing is cached between calls; the image only touches /tmp for the duration of the call.

  POST /predict   either multipart (image=<file>, optional text fields product_title, brand, product_type, category,
                  subcategory) or a raw image body (Content-Type image/*; context as query parameters)
                  -> {"answers": {dim: {answer, confidence, entropy, entropy_norm, unsure, top, probabilities}}, "ms": {...}, ...}
  GET  /health    {"ok", "gpu", "classes": {dim: [class, ...]}, "frames_scored"}
OCR and the model hold separate locks: with 2 requests in flight, image k+1 is OCR'd while image k is in the model."""
import io, os, threading, time, uuid
from pathlib import Path

import torch
from PIL import Image

CTX = ("product_title", "brand", "product_type", "category", "subcategory")


def run(g):
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    import explain as EX
    P, a, option_scores, log = g["P"], g["a"], g["option_scores"], g["log"]
    F = P.CONTEXT_FN.F  # src.features: the run's formatter must be "full"
    assert F is not None, "serve needs src.features (formatter 'full')"
    engine = F.get_ocr_engine(threads=0, use_cuda=True)
    tp = os.environ.get("TEMPS", ""); temps = EX.load_temps(tp) if tp and Path(tp).exists() else {}
    log(f"serve: OCR on CUDA {F.ocr_cuda_available()}, temperatures {temps or 'none (T=1)'}")
    tmp = Path("/tmp/live_frames"); tmp.mkdir(parents=True, exist_ok=True)
    ocr_lock, model_lock, stats = threading.Lock(), threading.Lock(), {"n": 0, "t0": time.time()}
    app = FastAPI(title="Apertus Galaxus live classifier")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def score(data: bytes, ctx: dict):
        t0 = time.perf_counter(); fid = "live-" + uuid.uuid4().hex[:12]; path = tmp / f"{fid}.png"
        im = Image.open(io.BytesIO(data)); im.load(); im.save(path)  # lossless: the CV stats / alpha see the image as sent
        t1 = time.perf_counter()
        try:
            with ocr_lock: feats = F.extract_features(str(path), with_ocr=True, engine=engine)
            t2 = time.perf_counter()
            row = {"image_id": fid, "image_path": str(path), **{k: str(ctx.get(k) or "") for k in CTX}}
            P.CONTEXT_FN.table[fid] = feats
            with model_lock, torch.no_grad():
                torch.cuda.synchronize(); t3 = time.perf_counter()
                lg = option_scores(row); torch.cuda.synchronize(); t4 = time.perf_counter()
        finally:
            P.CONTEXT_FN.table.pop(fid, None); path.unlink(missing_ok=True)
        ans = EX.answer(fid, P.DIMS, P.classes, {d: lg[j].float().cpu().numpy() for j, d in enumerate(P.DIMS)}, temps)["answers"]
        for x in ans.values(): x["unsure"] = x["entropy_norm"] >= 0.5
        stats["n"] += 1
        return {"answers": ans, "image_size": list(im.size), "temperature_scaled": bool(temps),
                "ms": {"decode": round(1000 * (t1 - t0)), "cv_ocr": round(1000 * (t2 - t1)), "queue": round(1000 * (t3 - t2)),
                       "orient_v2_and_apertus": round(1000 * (t4 - t3)), "total": round(1000 * (t4 - t0))},
                "ocr": {"boxes": int(feats.get("ocr_box_count") or 0), "text": str(feats.get("ocr_text") or "")[:300]}}

    @app.get("/")
    def index(): return {"usage": "POST /predict with multipart field 'image' (or a raw image/* body); GET /health"}

    @app.get("/health")
    def health(): return {"ok": True, "gpu": torch.cuda.get_device_name(0), "frames_scored": stats["n"],
                          "uptime_s": round(time.time() - stats["t0"]), "classes": {d: P.classes(d) for d in P.DIMS}}

    @app.post("/predict")
    async def predict(request: Request):
        try:
            ct = request.headers.get("content-type", "")
            if ct.startswith("multipart/"):
                form = await request.form(); up = form.get("image") or form.get("frame") or form.get("file")
                if up is None: return JSONResponse({"error": "multipart field 'image' missing"}, status_code=400)
                data, ctx = await up.read(), {k: form.get(k) for k in CTX}
            else:
                data, ctx = await request.body(), {k: request.query_params.get(k) for k in CTX}
            if not data: return JSONResponse({"error": "empty image"}, status_code=400)
            import anyio
            return await anyio.to_thread.run_sync(score, data, ctx)  # off the event loop: OCR of one call overlaps the model of another
        except Exception as e:
            log("serve: request failed", repr(e)[:300]); return JSONResponse({"error": repr(e)[:300]}, status_code=500)

    try:  # warm-up: CUDA kernels and the OCR session initialise here, not on the first real call
        buf = io.BytesIO(); Image.new("RGB", (640, 480), "white").save(buf, "PNG")
        log(f"serve: warm-up ok {score(buf.getvalue(), {'product_title': 'warm-up'})['ms']}")
    except Exception as e: log("serve: warm-up failed", repr(e)[:300])
    log(f"serve: listening on 0.0.0.0:{a.serve}")
    uvicorn.run(app, host="0.0.0.0", port=a.serve, log_level="warning")
