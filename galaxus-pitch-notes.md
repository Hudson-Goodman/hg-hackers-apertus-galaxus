# Galaxus challenge: pitch notes (27 Nov 2026)

Notes taken by the team during the Galaxus pitch. Raw notes are kept as dictated, in the order received.
Structured summary below the raw notes. Sections are added as more notes arrive.

## Raw notes

### Labels
labels: the label taxonomy was energy, nutrition, graphic, logo, placeholder labels. now each image has 6 dimentions. Subject (13 classes), background (3), perspective (10, f.i. front_anfle_left), individuals (2, either humans/pets are on it or not), text_classification (6, text overlay), text_lwnguage (7, what language is on the overlay)

subject: full_product, detail_closeup, accessories, packaging, apckage or product, multipack_trade_unit, delivery_scope, product_grouping, multiview, energy_label, infographic, logo, placeholder. accessories: difficult, because depending on the product for instance a remote coupd be the full product or the accessories (for a tv, f.i.).

text_classification: nutritional_info, technical_specs, promotional_text, certification_seal, other

perspective (important!): front_head_on, front_angle_left, front_angle_right, left_side, right_side, back..., top down, bottom_up. for this a definition of what if 'front' and what is 'back'. thos must be defined, is not defined for all product types.

individuals: if there is a person on a packaging, it should not be considered as having an individual in the image.

### Data
classes are unbalanced.

### What was already tried
bigger model cost more for it, but help just little. so they finetuned qwen. unsloth standard settings.

### Metric
metric: performance compared on qwen 30%, Innovqtion 20%, 20% speed and resources, 15% insights, 15% code quality

### Current results
_(not yet received)_

### What we need to do
speed is important

## Structured summary

### Labels
- Older taxonomy (per the pitch): a single flat label with values such as energy, nutrition, graphic, logo, placeholder.
- Now: every image carries **6 dimensions**, one class per dimension (41 classes total):

| Dimension | Classes | Meaning |
|---|---|---|
| subject | 13 | what the image shows |
| background | 3 | what is behind the product |
| perspective | 10 | view of the product, e.g. `front_angle_left` |
| individuals | 2 | a human or pet is in the image, or not |
| text_classification | 6 | kind of text overlay |
| text_language | 7 | language of the overlay text |

- The old flat labels (energy, nutrition, logo, placeholder) now appear as values inside the dimensions: `energy_label`, `logo` and `placeholder` are subject classes, `nutritional_info` is a text_classification class, and `infographic` is the subject class closest to "graphic". That mapping is my reading, not stated in the notes; confirm against `labeling_guideline.md`.
- **subject classes (13):** `full_product`, `detail_closeup`, `accessories`, `packaging`, `package_and_product` (noted as "apckage or product"; the official class name per the challenge description is `package_and_product`), `multipack_trade_unit`, `delivery_scope`, `product_grouping`, `multiview`, `energy_label`, `infographic`, `logo`, `placeholder`.
- **Known hard class: `accessories`.** Whether an image is accessories or the full product depends on the product: e.g. a remote control is accessories for a TV, but can be the full product when the product itself is a remote. So this class needs the product context (title, product type, category), which, per the challenge, may be missing or poor in production. Implication: subject accuracy will depend on how well the method uses catalog context and copes without it. Possible handling is a product-type-aware prompt, or context dropout in training so the model also works without context.
- **text_classification classes (6):** `certification_seal`, `technical_specs`, `promotional_text`, `nutritional_info`, `other`, and `none` (no overlay). Your notes listed 5 of them; the sixth, `none`, comes from the challenge description. It is a real, scored class, written in lowercase. Per the notebook, "text" here means text or elements added digitally on top of the photo, or a nutrition label, not printed text on the product itself.
- **perspective classes (10), flagged as IMPORTANT in the pitch:** `front_head_on`, `front_angle_left`, `front_angle_right`, `back_head_on`, `back_angle_left`, `back_angle_right`, `left_side`, `right_side`, `top_down`, `bottom_up`. Your notes abbreviated the back classes as "back..."; the full names come from the challenge description.
  - **Core difficulty: what counts as "front" and "back"** is not defined for every product type, so the definition of front/back per product type has to come from the labeling guideline. The notebook's one-line rule is that perspective is "judged by where the product's front points". Left and right are therefore relative to the product's front and not to the viewer; this is my reading, so check it in the guideline.
  - Why it matters: perspective earns a **bonus** for very good scores, and with 10 classes and macro F1 every rare angle weighs as much as a common one.
  - Ideas to test (not decisions): the product type as context in the prompt (front/back conventions per category); the mirror augmentation from the reference recipe (swap left/right labels, only on images without text); inspecting which products the labelers found ambiguous.
- **individuals rule (2 classes: `individual_present`, `none`):** a person printed on a packaging does NOT count as an individual in the image. Only a real person or animal in the photo counts (per the challenge description, "a real person or animal"). Consequences:
  - A model that just detects "a face or person is visible" will over-predict `individual_present` on packaging shots, e.g. a box with a model photo on it, which is common for cosmetics, electronics and food.
  - So this dimension is not a plain person detector: a cheap person/face detector or CLIP head needs the packaging context. It interacts with subject (`packaging`, `package_and_product`); that interaction is my inference and should be checked against the guideline.
  - Worth checking in training data how the label behaves on `packaging` and `package_and_product` images, and adding those cases to the prompt or training mix.
- Source of truth for class definitions: `labeling_guideline.md` / `.pdf` in the Kaggle data (available after joining the competition).

### Data
- **Classes are unbalanced** (pitch note; the exact distributions are not yet known, so check `train.csv` once the Kaggle data is available).
- Why it matters here: the score is **macro F1** per dimension, so each rare class counts as much as a frequent one. Predicting a class that never occurs also costs you.
- The organisers also look at the weighted F1 per dimension, because frequent classes make up most of the shop's images. So both rare-class recall and the frequent classes matter.
- What the reference recipe does about it: it repeats rows of rare classes (up to 3 times per epoch, aiming for about 200 per class), and it mirrors left/right perspective images with the labels swapped. The buddy's research suggests a smoother repeat-factor sampling for rare classes instead. These are starting points, not decisions.
- First checks: class counts per dimension, which classes are very rare, and how many cells are unscored (`*_relevant = false`) or unchecked model prelabels (`*_source = model`, about a fifth of cells).

### Already tried
- **Bigger models:** they cost more and helped only a little. So Galaxus did not go the "just use a bigger model" route.
- **What they did instead:** finetuned **Qwen** (the production model is Qwen 3.5 9B) with **Unsloth standard settings**.
- Details from the organisers' reference notebook (not from the pitch), for orientation: LoRA on language and vision layers (rank 32, alpha 32), 3 epochs, 512×512 images, JSON output of the six dimensions, loss on human labels only, mirror augmentation, rare-class repeats. It trained in 73 minutes on an H100 (peak 38 GB) and predicts at about 29 images/s with vLLM. The notebook says its numbers land close to the 0.917 production baseline.
- Zero-shot closed models (Gemini 4 Argon 0.834, Gemini 3.8 Flash 0.806) are also reference points; they score below the finetuned Qwen.
- **Implication for us:** the lesson from the pitch matches our plan. Size isn't the lever, finetuning is. That favours Apertus 8B with a LoRA finetune over the 70B, which fits the paper's finding that the 70B adds little on image tasks. The cost and speed score (20%) is a second reason to stay small.

### Metric
| Part | Weight | Notes |
|---|---|---|
| Performance, compared with Qwen | 30% | Mean macro F1 over the six dimensions on the 5,292 hidden final images, counted in groups: better than the finetuned Qwen 3.5 9B, between Gemini 3.8 Flash and Qwen, or below Gemini 3.8 Flash. Differences of a few tenths of a percent are not decisive. |
| Innovation | 20% | How far the approach goes beyond training longer. |
| Speed and resources | 20% | Images per second, memory, cost per 100,000 images. |
| Insights | 15% | Clear evidence of what mattered and what did not (ablations welcome). |
| Code quality | 15% | Code quality and practicality. |

- This matches the challenge description in the official repo ("about 30%" for performance), so your note and the repo agree.
- **Reading the weights:** performance is only 30%, and it is judged in groups against Qwen, not as a raw score race. The other 70% comes from approach, efficiency, evidence and code. So a method that matches Qwen's group but is clearly faster and cheaper, with documented ablations, can beat a slightly more accurate but slower and less well-documented one.
- Reference points: Qwen 3.5 9B is 0.917 on dev (the reference notebook's own holdout gets 0.899), at about 29 images/s on an H100. Gemini 4 Argon 0.834, Gemini 3.8 Flash 0.806.
- Bonus on top: very good perspective scores, and the list of suspected label errors in `train.csv`.

### Current results
_(pending)_

### To do
- **Speed is important** (pitch note; I filed it under "what we need to do", move it if it was said elsewhere).
- What the challenge says about it:
  - "Speed and resource usage" is **20%** of the assessment: images per second, memory, and the estimated cost per 100,000 images (all go into section 7 of the technical report).
  - Hard floor: **at least 2 images/s** on the 5,292 final images, so the Saturday inference run takes about 45 minutes and the file is on Kaggle by 14:15.
  - Production target: more than **100,000 images per day**. That is about 1.2 images/s on average, so the 2 images/s floor is a minimum, not the goal. A faster method scores better.
  - Reference point: the Qwen recipe predicts at about 29 images/s on an H100 with vLLM.
- Levers for speed (my ideas, not from the pitch):
  - Image size is the main one, because Apertus uses one code per 16×16 patch: 512×512 is about 1,024 image tokens.
  - Short, greedy, non-thinking JSON output.
  - Batching, prefix caching, and FP8 or INT4 quantisation.
  - Cheap helpers for dimensions a small head can solve, so the VLM does less work.
- **Serving is the open risk:** the buddy found that vLLM and SGLang multimodal support for Apertus 1.5 looks unfinished and Keera image support is unverified. Test that in hours 1–2; it decides which speed levers are even available.
- Do a full timed dry run on the dev images before 13:00 on Saturday.
