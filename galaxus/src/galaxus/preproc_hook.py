"""Opt-in bridges to jev-pipeline-preproc for train.py: Phase D features in the prompt (--features_parquet), mirror
augmentation (--mirror_aug) and the shared logits contract (save_logits). Nothing runs unless train.py asks.

Features use src.features.format_user_prompt when importable (repo root after the merge, or $GALAXUS_PREPROC_REPO =
a jev-pipeline-preproc checkout), else the self-contained "lite" formatter below (same catalog and image-facts lines,
plain OCR line, no language hint: unfiltered Lingua over-predicts on garbled OCR). The choice is saved as
<out>/features_formatter.txt and reused on --load, so a model never predicts with prompts it was not trained on."""
import json, os, sys
from pathlib import Path
import numpy as np

MIRROR = {"front_angle_left": "front_angle_right", "back_angle_left": "back_angle_right", "left_side": "right_side"}
MIRROR.update({v: k for k, v in MIRROR.items()})
SUFFIX = "|mirror"  # image_id of a mirrored training row: build() flips its pixels, Features mirrors its features


def _src_features():
    for p in (os.environ.get("GALAXUS_PREPROC_REPO", ""), str(Path(__file__).resolve().parents[3])):
        if p and p not in sys.path: sys.path.append(p)
    try: from src import features; return features
    except ImportError: return None


class Features:
    """prompts.CONTEXT_FN: (row, drop) -> context. drop removes the catalog fields; the image-derived lines stay."""
    def __init__(s, paths, load_dir="", out_dir=""):
        import pandas as pd
        s.table, s.misses, saved = {}, 0, Path(load_dir or ".", "features_formatter.txt")
        for p in paths: s.table.update(pd.read_parquet(p).set_index("image_id").to_dict("index"))
        want = saved.read_text().strip() if load_dir and saved.exists() else None
        s.F = _src_features() if want != "lite" else None
        assert want != "full" or s.F, "this run was trained with src.features prompts but src.features cannot be imported"
        s.formatter = "full" if s.F else "lite"
        if out_dir: Path(out_dir, "features_formatter.txt").write_text(s.formatter)
    def __call__(s, row, drop=False):
        iid = str(row["image_id"]); f = s.table.get(iid.removesuffix(SUFFIX)); s.misses += f is None
        if f is not None and iid.endswith(SUFFIX):  # mirrored: left/right edges swap, mirrored text is not read
            f = s.F.mirror_features(f) if s.F else {**f, "edge_touch_left": f["edge_touch_right"], "edge_touch_right": f["edge_touch_left"], "ocr_done": False}
        if s.F: return s.F.format_user_prompt(row, f, include_cv=True, include_ocr=True, drop_metadata=drop, include_orient=False)
        g = lambda k: "" if drop else " ".join(str(row.get(k) or "").replace('"', "'").split())  # noqa: E731
        lines = [f"{n}: {g(k)}" for n, k in (("Product", "product_title"), ("Brand", "brand"), ("Product type", "product_type")) if g(k)]
        cat = " / ".join(x for x in (g("category"), g("subcategory")) if x)
        lines = (lines + [f"Category: {cat}"] if cat else lines) or ["Product: unknown"]
        if f is None: return "\n".join(lines)
        lines.append(f"Image facts: {int(f['orig_w'])}x{int(f['orig_h'])} px, aspect {f['aspect_ratio']:.2f}, transparent {100 * f['alpha_transparent_frac']:.0f}%, "
                     f"border white {100 * f['border_white_frac_250']:.0f}% (brightness {f['border_luma_median']:.0f}, p25 {f['border_luma_p25']:.0f}, "
                     f"spread {f['border_rgb_std']:.0f}, colours {100 * f['border_unique_color_bucket_ratio']:.0f}%), edge contact top {f['edge_touch_top']:.2f} "
                     f"bottom {f['edge_touch_bottom']:.2f} left {f['edge_touch_left']:.2f} right {f['edge_touch_right']:.2f}, "
                     f"energy-label colour bars {int(f['energy_bar_score'])}/5, objects {int(f['fg_component_count'])} ({100 * f['fg_area_frac']:.0f}% non-white)")
        if not f.get("ocr_done"): return "\n".join(lines + ["OCR: not available"])
        if not f["ocr_box_count"]: return "\n".join(lines + ["OCR: no text found"])
        text = " ".join(str(f.get("ocr_text") or "").replace('"', "'").split())
        return "\n".join(lines + [f"OCR: {int(f['ocr_box_count'])} text boxes, {100 * f['ocr_area_frac']:.0f}% text area, nutrition table keywords "
                                  f"{'yes' if f['ocr_has_nutrition_kw'] else 'no'}, nutrient terms {int(f['ocr_nutrient_concepts'])}: \"{text[:280]}\""])


def mirror_ok(r, scored, oc=None):
    """--mirror_aug candidates: a scored left/right perspective (and a table cue when orient cues are on)."""
    return scored(r, "perspective") and r["perspective"] in MIRROR and (oc is None or r["image_id"] in oc.table)


def mirrored(r, oc=None):
    """The mirrored training row: left/right swapped, text targets unscored when text is visible (mirrored text is garbled);
    with orient cues its mirrored cue is added to the table once (azimuth -> -azimuth, rotation -> -rotation)."""
    m = dict(r, image_id=r["image_id"] + SUFFIX, perspective=MIRROR.get(r["perspective"], r["perspective"]))
    if r["text_classification"] != "none" or r["text_language"] != "none":
        m["text_classification_relevant"] = m["text_language_relevant"] = "false"
    if oc is not None and m["image_id"] not in oc.table:
        perm, sign = cue_mirror(oc.names); raw = oc.table[r["image_id"]].astype(np.float64) * oc.std + oc.mean
        oc.table[m["image_id"]] = ((raw[perm] * sign - oc.mean) / oc.std).astype(np.float32)
    return m


def cue_mirror(names):
    """(perm, sign) with raw_mirrored = raw[perm] * sign for the orient_cue.CUE_NAMES layout: azimuth bins (centred on
    0, 15, ... deg) map to -azimuth exactly; the rotation bins reverse (exact up to the 1-degree mass at each bin edge,
    the 30-degree pooling cannot do better); az_sin and rot_sin change sign."""
    names = list(names); ix = {n: i for i, n in enumerate(names)}; perm, sign = np.arange(len(names)), np.ones(len(names), np.float32)
    az, rot = [n for n in names if n.startswith("az_") and n[3:].isdigit()], [n for n in names if n.startswith("rot_b")]
    for i, n in enumerate(az): perm[ix[n]] = ix[az[-i % len(az)]]
    for i, n in enumerate(rot): perm[ix[n]] = ix[rot[-1 - i]]
    for n in ("az_sin", "rot_sin"): sign[ix[n]] = -1
    return perm, sign


def save_logits(path, ids, vals, P, log=print):
    """npz like src.calibrate.save_logits: image_ids + logits_<dim> [N, K] float32 in SORTED class order (vals[id] = six
    score vectors in prompts.classes order). Images without scores (failed predict) get zeros. Never raises."""
    try:
        out = {f"logits_{d}": np.zeros((len(ids), len(P.classes(d))), np.float32) for d in P.DIMS}
        for j, d in enumerate(P.DIMS):
            order = [P.classes(d).index(c) for c in sorted(P.classes(d))]
            for i, iid in enumerate(ids):
                if iid in vals: out[f"logits_{d}"][i] = np.asarray(vals[iid][j], np.float32)[order]
        meta = {"source": "jevify train.py", "missing": [i for i in ids if i not in vals]}
        np.savez(path, image_ids=np.array(ids), meta=np.array(json.dumps(meta)), **out); log(f"logits -> {path}")
    except Exception as e:  # an export problem must never cost a training run
        log(f"WARNING logits npz not written ({path}): {e!r}")
