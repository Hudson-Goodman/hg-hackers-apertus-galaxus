"""Turn the pointer head's option logits into a Jev-style answer: per question the label, its probability, the full
distribution and the entropy (uncertainty flag). Used by train.py --predict (<pred_out>.jev.jsonl, printed for small
inputs) and by evidence.py (calibration + training-label audit on the unseen holdout).

Probabilities are softmax(logits / T_dim); T_dim = 1 unless a temperatures json ({dim: T}) is given. Entropy is in
nats and normalised by log(K) (0 = certain, 1 = uniform over the K options), so dimensions with 2 and 13 classes
are comparable.
"""
import json, math
import numpy as np


def softmax(v, t=1.0):
    z = np.asarray(v, dtype=np.float64) / t; z = z - z.max(); e = np.exp(z); return e / e.sum()


def entropy(p):
    p = np.asarray(p, dtype=np.float64); nz = p[p > 0]; return float(-(nz * np.log(nz)).sum())


def answer_dim(classes, logits, t=1.0, top=3):
    p = softmax(logits, t); k = int(p.argmax()); h = entropy(p)
    order = np.argsort(-p)[:top]
    return {"answer": classes[k], "confidence": round(float(p[k]), 4), "entropy": round(h, 4),
            "entropy_norm": round(h / math.log(len(classes)), 4) if len(classes) > 1 else 0.0,
            "top": [[classes[i], round(float(p[i]), 4)] for i in order],
            "probabilities": {c: round(float(x), 4) for c, x in zip(classes, p)}}


def answer(image_id, dims, classes_of, logits_by_dim, temps=None):
    """dims: ordered dimension names; classes_of(d) -> class list (same order as the logits); logits_by_dim[d] -> vector."""
    temps = temps or {}
    return {"image_id": image_id, "answers": {d: answer_dim(classes_of(d), logits_by_dim[d], temps.get(d, 1.0)) for d in dims}}


def text(ans, flag=0.5):
    """A Jev-like human-readable answer; questions with normalised entropy >= flag are marked UNSURE."""
    lines = [f"Image {ans['image_id']}:"]
    for d, x in ans["answers"].items():
        alt = ", ".join(f"{c} {p:.0%}" for c, p in x["top"][1:] if p >= 0.05)
        lines.append(f"  {d}: {x['answer']} ({x['confidence']:.0%}, entropy {x['entropy_norm']:.2f})"
                     + ("  UNSURE" if x["entropy_norm"] >= flag else "") + (f"  [also: {alt}]" if alt else ""))
    return "\n".join(lines)


def load_temps(path):
    return json.load(open(path)) if path else {}
