"""Test the live Space on N dev images: latency, 2-in-flight throughput, and agreement with the batch run pdev6.
usage: HF_TOKEN=... python live_test.py dev.csv dev_images dev_pred.csv N"""
import csv, json, os, sys, time, concurrent.futures as cf
import requests

URL = "https://ogno-galaxus-live.hf.space"
H = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
devcsv, imgdir, predcsv, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = list(csv.DictReader(open(devcsv, encoding="utf-8")))[:n]
ref = {r["image_id"]: r for r in csv.DictReader(open(predcsv))}
print("health:", json.dumps(requests.get(URL + "/health", headers=H, timeout=60).json())[:300])

def call(r):
    p = os.path.join(imgdir, os.path.basename(r["image_path"])); t = time.time()
    data = {k: r.get(k, "") for k in ("product_title", "brand", "product_type", "category", "subcategory")}
    j = requests.post(URL + "/predict", headers=H, files={"image": open(p, "rb")}, data=data, timeout=120).json()
    return r, j, time.time() - t

out = [call(r) for r in rows[:3]]  # sequential: per-call latency
print("example response (first image):", json.dumps(out[0][1])[:1200])
t0 = time.time()
with cf.ThreadPoolExecutor(2) as ex: out += list(ex.map(call, rows[3:]))
el = time.time() - t0
lat = [x[2] for x in out[:3]]; ms = [x[1].get("ms", {}) for x in out if "ms" in x[1]]
print(f"sequential latency (client, incl. upload): {[round(x, 2) for x in lat]} s")
print(f"2 in flight: {len(rows) - 3} images in {el:.1f}s = {(len(rows) - 3) / el:.2f} img/s")
print("server ms (median):", {k: sorted(m[k] for m in ms)[len(ms) // 2] for k in ms[0]})
errs = [x for x in out if "error" in x[1]]; print("errors:", len(errs), [e[1] for e in errs[:2]])
dims = ["subject", "background", "perspective", "individuals", "text_classification", "text_language"]
ok = [x for x in out if "answers" in x[1] and x[0]["image_id"] in ref]
agree = {d: sum(x[1]["answers"][d]["answer"] == ref[x[0]["image_id"]][d] for x in ok) / max(1, len(ok)) for d in dims}
print(f"label agreement with batch run pdev6 on {len(ok)} images:", {d: round(v, 3) for d, v in agree.items()})
