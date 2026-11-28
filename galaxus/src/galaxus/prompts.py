"""Six dimensions as six multiple-choice questions (Visual-Jev style). Option text carries a short class definition
from the labeling guideline. Readout: logits of the option letters at the last `Answer:` token of each block."""

import re

LETTERS = "ABCDEFGHIJKLM"

QUESTIONS = {
    "subject": ("What does the image show (the subject)?", [
        ("full_product", "the sold item, whole and uncut; photos, renders, with dimension lines or callouts; food in its own pack"),
        ("detail_closeup", "zoomed part or texture, product cut off at the frame edge, material swatch, opened book pages"),
        ("accessories", "an accessory or peripheral that is NOT the main product bought"),
        ("packaging", "outer box, carton or bag with no product visible"),
        ("package_and_product", "package and product both visible, incl. product through transparent packaging"),
        ("multipack_trade_unit", "several identical units, same size and same orientation (tray, shrink pack)"),
        ("delivery_scope", "the main product plus what comes with it (cables, parts, accessories)"),
        ("product_grouping", "several variants of the same product (colors, sizes)"),
        ("multiview", "the same product two or more times from clearly different angles or states"),
        ("energy_label", "EU energy efficiency label A-G"),
        ("infographic", "no product photo: text page, table, chart, diagram, icons, technical drawing, certification mark alone"),
        ("logo", "one brand or company logo only"),
        ("placeholder", "generic 'image coming soon' icon"),
    ]),
    "background": ("What is behind the product (the background)?", [
        ("white", "no backdrop (cutout) or pure white"),
        ("color", "uniform non-white backdrop: grey, cream, any color, black, smooth gradient"),
        ("scene_lifestyle", "any visible environment, surface or props: room, outdoors, desk, person using it"),
    ]),
    "perspective": ("From which side is the product seen (perspective)? Left/right are relative to the product's front on a clock face seen from above with the camera at 6 o'clock.", [
        ("front_head_on", "front faces the camera straight on"),
        ("front_angle_left", "front points bottom-left (7-8 o'clock)"),
        ("front_angle_right", "front points bottom-right (4-5 o'clock)"),
        ("back_head_on", "back faces the camera straight on"),
        ("back_angle_left", "back faces the camera, front points top-right (1-2 o'clock)"),
        ("back_angle_right", "back faces the camera, front points top-left (10-11 o'clock)"),
        ("left_side", "pure profile, front points left"),
        ("right_side", "pure profile, front points right"),
        ("top_down", "camera almost straight above (>85 degrees)"),
        ("bottom_up", "camera almost straight below (>85 degrees)"),
    ]),
    "individuals": ("Is a real person or animal visible in the photo itself?", [
        ("none", "no; depictions on packaging, screens, books, posters or drawings do not count"),
        ("individual_present", "yes: a real person or pet (face, body, hands in the scene)"),
    ]),
    "text_classification": ("What kind of text or element was added digitally on top of the image (or nutrition label)?", [
        ("none", "none; text printed on the product or packaging is not an overlay"),
        ("nutritional_info", "nutrition label with energy and nutrient values (also pet-food analysis, supplement table)"),
        ("technical_specs", "dimension lines, size tags, measurements, callouts, numeric specs"),
        ("promotional_text", "marketing claims, slogans, sale or price banners, NEW badges"),
        ("certification_seal", "trust marks, safety certificates, eco-labels, award badges"),
        ("other", "other added elements: icons, pictograms, stickers, watermarks, arrows"),
    ]),
    "text_language": ("What is the dominant language of all visible text (branding, model names, technical terms and numbers do not count)?", [
        ("none", "no counting words"),
        ("German", "German"), ("English", "English"), ("French", "French"),
        ("Italian", "Italian"), ("Dutch", "Dutch"), ("other", "another language"),
    ]),
}
DIMS = list(QUESTIONS)
ANSWER_SUFFIX = "\nAnswer:"
LETTERED = True  # False (--mask arm): option lines carry no letter, so nothing in an option's tokens encodes its display position
MODE = "short"  # "short" (training smoke, ~45% tokens) or "full" (guideline-style definitions); ablate

SHORT_Q = {
    "subject": "What does the image show?",
    "background": "What is the background?",
    "perspective": "Which side of the product faces the camera?",
    "individuals": "Is a real person or animal in the photo?",
    "text_classification": "What text was added on top of the photo?",
    "text_language": "Dominant language of the visible text?",
}
SHORT_HINT = {
    "detail_closeup": "cropped/zoomed", "accessories": "not the main product", "packaging": "box, no product",
    "package_and_product": "box + product", "multipack_trade_unit": "identical units", "delivery_scope": "product + extras",
    "product_grouping": "variants", "multiview": "several views", "infographic": "no product photo", "logo": "brand logo",
    "front_angle_left": "front points bottom-left", "front_angle_right": "front points bottom-right",
    "back_angle_left": "back, front points top-right", "back_angle_right": "back, front points top-left",
    "left_side": "front points left", "right_side": "front points right", "top_down": "from above", "bottom_up": "from below",
    "individual_present": "real, not a print", "nutritional_info": "nutrition table", "technical_specs": "dimensions, callouts",
    "promotional_text": "slogans, banners", "certification_seal": "seals, badges", "other": "icons, stickers", "none": "",
    "scene_lifestyle": "environment, props", "color": "uniform non-white",
}


def classes(dim):
    return [c for c, _ in QUESTIONS[dim][1]]


def block_parts(dim, order=None):
    """(question line, option lines) with options shown in `order` (indices into classes(dim)); letters follow display order."""
    q, opts = QUESTIONS[dim]
    opts = [opts[i] for i in (order if order is not None else range(len(opts)))]
    pre = (lambda i: f"{LETTERS[i]}. ") if LETTERED else (lambda i: "- ")
    if MODE == "short":
        return SHORT_Q[dim], [f"{pre(i)}{c}" + (f" ({SHORT_HINT[c]})" if SHORT_HINT.get(c) else "") for i, (c, _) in enumerate(opts)]
    return f"Question: {q}", [f"{pre(i)}{c}: {d}" for i, (c, d) in enumerate(opts)]


def question_block(dim, order=None):
    qline, olines = block_parts(dim, order)
    return "\n".join([qline] + olines) + ANSWER_SUFFIX


_SPECIAL = re.compile(r"<\|[^>]*\|>")


def clean(s):
    """Product titles / OCR text may contain the readout marker or special-token strings (fast tokenizers match them even
    with add_special_tokens=False); defuse both so they can never add or shift a readout position."""
    return _SPECIAL.sub(" ", str(s).replace("Answer:", "Answer -"))


CONTEXT_FN = None  # optional (row, drop) -> context text (train.py --features_parquet: preproc_hook.Features); clean() still applies


def context_text(row, drop=False):
    if CONTEXT_FN is not None:
        return clean(CONTEXT_FN(row, drop))
    if drop:
        return "No product information available."
    row = {k: clean(v) for k, v in row.items()}
    return f"Title: {row['product_title']} | Type: {row['product_type']} | Brand: {row['brand']} | Category: {row['category']} / {row['subcategory']}"


def full_text_ends(row, drop_ctx=False, ocr=None, orders=None):
    """All six blocks in one user turn. Blocks contain no answers, so no label leakage.
    Returns (text, ends, (starts, qends)): starts/qends[dim] = char offsets of the question line start/end; ends[dim] = char offsets (exclusive) of the end of each option line's text, in display order.
    orders[dim] = display order of the classes (None = canonical)."""
    parts = ["Classify the image.", context_text(row, drop_ctx)]
    if ocr: parts.append(f"OCR text: {clean(ocr)}")
    text = "\n\n".join(parts) + "\n\n"
    ends, starts, qends = {}, {}, {}
    for n, d in enumerate(DIMS):
        qline, olines = block_parts(d, (orders or {}).get(d))
        starts[d] = len(text); text += qline; qends[d] = len(text); ends[d] = []
        for ol in olines:
            text += "\n" + ol; ends[d].append(len(text))
        text += ANSWER_SUFFIX
        # " |" after each "Answer:" stops the tokenizer merging ":\n\n" into one token, so the readout token is always ":"
        if n < len(DIMS) - 1: text += " |\n\n"
    return text, ends, (starts, qends)


def full_text(row, drop_ctx=False, ocr=None, orders=None):
    return full_text_ends(row, drop_ctx, ocr, orders)[0]


def readout_positions(ids, mark):
    """Indices of the ':' after each 'Answer'. The six question blocks are always the LAST six matches,
    so any stray marker earlier in the prompt cannot break or shift the readout. Raises only if fewer than six exist."""
    hits = [i + len(mark) - 1 for i in range(len(ids) - len(mark) + 1) if ids[i:i + len(mark)] == mark]
    if len(hits) < len(DIMS):
        raise ValueError(f"only {len(hits)} readout markers found")
    return hits[-len(DIMS):]
