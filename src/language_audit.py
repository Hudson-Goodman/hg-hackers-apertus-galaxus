"""Audit the unverified ``text_language`` cells of train.csv with the OCR language hint (Phase D1.4).

train.csv has relevant ``text_language`` cells whose label came from a model (``text_language_source == "model"``);
training masks them out. The model prelabels are almost only ``none`` / ``English``, so rare-language images hide
among them. This compares ``ocr_language_hint`` with those prelabels and writes a local review page of the confident
Dutch / Italian / other (and French) candidates, so a human can confirm them in minutes and add them to
``<work>/label_overrides.csv`` (``image_id,dimension,suggested_label``; ``train.py --label-overrides-csv`` then trains
on them as human labels). Only train images; the page and its CSV stay in the work dir, never in git.

    python -m src.language_audit            # -> <work>/review_rare_lang_train.html + <work>/lang_audit_unverified.csv
"""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

import pandas as pd

from .features import LANG_CONFIDENT, LANG_HINT_CLASSES, _metadata_value, language_words, load_features, ocr_language_hint

REVIEW_CLASSES = ("Dutch", "Italian", "other", "French")


def unverified_language_rows(train: pd.DataFrame) -> pd.Series:
    return (train["text_language_source"] == "model") & (train["text_language_relevant"] == "true")


def audit_frame(train: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    rows = train[unverified_language_rows(train)].join(features, on="image_id", how="inner")
    hints = [ocr_language_hint(row, brand=_metadata_value(row, "brand")) for row in rows.to_dict("records")]
    rows = pd.concat([rows.reset_index(drop=True), pd.DataFrame.from_records(hints)], axis=1)
    rows["confident"] = rows["lang_conf"] >= LANG_CONFIDENT
    return rows


def audit_markdown(rows: pd.DataFrame) -> str:
    confident = rows[rows["confident"]]
    agree = rows["lang_hint"] == rows["text_language"]
    out = [
        f"Unverified relevant `text_language` cells (source `model`): **{len(rows)}**; the hint is confident "
        f"(conf >= {LANG_CONFIDENT}) on {len(confident)} of them.",
        "",
        f"- Agreement hint == model prelabel: {agree.mean():.1%} overall, "
        f"{(confident['lang_hint'] == confident['text_language']).mean():.1%} on confident hints.",
        "",
        "| hint | all | confident (>= 0.85) | of which the prelabel agrees |",
        "| --- | --- | --- | --- |",
    ]
    for name in LANG_HINT_CLASSES:
        subset = confident[confident["lang_hint"] == name]
        out.append(
            f"| {name} | {(rows['lang_hint'] == name).sum()} | {len(subset)} | {(subset['text_language'] == name).sum()} |"
        )
    out += ["", "Model prelabel (rows) x hint (columns), all unverified cells:", ""]
    table = pd.crosstab(rows["text_language"], rows["lang_hint"])
    out.append("| prelabel | " + " | ".join(table.columns) + " |")
    out.append("| --- " * (len(table.columns) + 1) + "|")
    for label, counts in table.iterrows():
        out.append(f"| {label} | " + " | ".join(str(value) for value in counts) + " |")
    return "\n".join(out)


def review_html(candidates: pd.DataFrame, html_path: Path) -> str:
    cards = []
    for row in candidates.to_dict("records"):
        image_src = os.path.relpath(row["image_file"], html_path.parent)
        words = " ".join(language_words(str(row.get("ocr_full_text") or ""), _metadata_value(row, "brand")))[:260]
        options = "".join(
            f'<option{" selected" if name == row["lang_hint"] else ""}>{name}</option>' for name in LANG_HINT_CLASSES
        )
        runner_up = f" · else {html.escape(row['lang_top2'])}" if row["lang_top2"] else ""
        cards.append(
            f"""<div class="card" data-id="{html.escape(row['image_id'])}">
<a href="{html.escape(image_src)}" target="_blank"><img loading="lazy" src="{html.escape(image_src)}"></a>
<div class="meta"><b>{html.escape(row['image_id'])}</b> · prelabel <span class="given">{html.escape(row['text_language'])}</span>
 · hint <span class="hint">{html.escape(row['lang_hint'])} {row['lang_conf']:.2f}</span>{runner_up}<br>
<small>{html.escape(_metadata_value(row, 'product_title'))} · {html.escape(_metadata_value(row, 'brand'))}</small><br>
<small class="ocr">{html.escape(words)}</small><br>
<label><input type="checkbox" class="ok"> confirm</label> <select class="label">{options}</select></div></div>"""
        )
    counts = json.dumps(candidates["lang_hint"].value_counts().to_dict())
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Rare-language candidates in unverified train cells</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}}.card.on{{border:2px solid #2a7}}img{{width:100%;height:260px;object-fit:contain;background:#fff}}
.given{{color:#b33}}.hint{{color:#27a;font-weight:600}}.ocr{{color:#555}}textarea{{width:100%;height:110px;font-family:monospace}}
.bar{{position:sticky;top:0;background:#fafafa;padding:8px 0;z-index:1}}</style></head><body>
<div class="bar"><h2>Rare-language candidates: unverified train.csv <code>text_language</code> cells</h2>
<p>Hint counts: {html.escape(counts)}. Tick <b>confirm</b> when the dominant language of the words that count (guideline:
no brand, tech terms, numbers) matches; change the class if needed. Paste the rows into <code>work/label_overrides.csv</code>.</p>
<button onclick="navigator.clipboard.writeText(document.getElementById('csv').value)">Copy CSV</button>
<span id="n">0</span> confirmed<textarea id="csv" readonly>image_id,dimension,suggested_label</textarea></div>
<div class="grid">{''.join(cards)}</div>
<script>
function refresh(){{const rows=['image_id,dimension,suggested_label'];let n=0;
document.querySelectorAll('.card').forEach(c=>{{const on=c.querySelector('.ok').checked;c.classList.toggle('on',on);
if(on){{n++;rows.push(c.dataset.id+',text_language,'+c.querySelector('.label').value)}}}});
document.getElementById('csv').value=rows.join('\\n');document.getElementById('n').textContent=n}}
document.querySelectorAll('.ok,.label').forEach(e=>e.addEventListener('change',refresh));
</script></body></html>"""


def main() -> None:
    from .paths import read_part, work_dir

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-conf", type=float, default=LANG_CONFIDENT)
    args = parser.parse_args()

    rows = audit_frame(read_part("train"), load_features("train"))
    print(audit_markdown(rows))
    work = work_dir()
    candidates = rows[rows["lang_hint"].isin(REVIEW_CLASSES) & (rows["lang_conf"] >= args.min_conf)]
    candidates = candidates.assign(order=candidates["lang_hint"].map({name: i for i, name in enumerate(REVIEW_CLASSES)}))
    candidates = candidates.sort_values(["order", "lang_conf"], ascending=[True, False])
    columns = ["image_id", "text_language", "lang_hint", "lang_conf", "lang_top2", "lang_word_count", "product_title", "brand"]
    rows[columns].to_csv(work / "lang_audit_unverified.csv", index=False)
    html_path = work / "review_rare_lang_train.html"
    html_path.write_text(review_html(candidates, html_path))
    print(f"\n{len(candidates)} review candidates ({candidates['lang_hint'].value_counts().to_dict()}) -> {html_path}")


if __name__ == "__main__":
    main()
