# Head interface and shared evaluation contract

Two seams let a parallel "heads" track plug into this pipeline without re-implementing anything.

## Seam 1: write a head (code level)

Apertus runs once per image. The final hidden states at the six decision slots reach your head as one tensor:

| | |
| --- | --- |
| **Input** `states` | `(B, 6, H)`, `float32`, `H = 4096`. Slot `i` is `DIMENSIONS[i]`: `subject, background, perspective, individuals, text_classification, text_language` (`src/constants.py`). |
| **Output** | `dict[str, Tensor]`: one raw logit tensor `(B, NUM_CLASSES[dim])` per dimension (13 / 3 / 10 / 2 / 6 / 7), classes in sorted `CLASSES[dim]` order. No softmax and no prior: losses and calibration add their own. |
| **Optional** `extras` | If your class sets `wants_extras = ("image_mean", "aux_states")`, `forward` also receives `extras["image_mean"]` (`(B, H)`, the mean final state over the image's visual tokens) and `extras["aux_states"]` (`(B, n_aux, H)`, the final states at the DINOv2 soft-token slots). They are computed only when asked for. |

```python
# src/heads.py (or your own module)
from src.heads import MultiDimensionHead, register_head
from src.constants import DIMENSIONS, NUM_CLASSES

@register_head("my_head")
class MyHead(MultiDimensionHead):
    def __init__(self, hidden_size, dropout=0.1, width=256, **kwargs):   # kwargs come from --head-kwargs
        super().__init__(hidden_size, dropout)
        ...

    def forward(self, states, extras=None):
        return {d: self.out[d](states[:, i]) for i, d in enumerate(DIMENSIONS)}
```

Run it with `python -m src.train --head-type my_head --head-kwargs '{"width": 256}' ...`. If the class lives outside `src/heads.py`, use `--head-type mypkg.mymodule:MyHead`.

What you inherit without extra work:

- the Emu3.5 code cache, DINOv2 soft tokens (`--aux-encoder`), and the CV/OCR prompt lines;
- the masked loss family, including `--include-irrelevant-human`, distillation (`--soft-targets-npz`) and effective-count priors;
- smart mirroring, flip-TTA, calibration, `predict.py` and the submission builder.

Notes:

- **Persistence is automatic.** Parameters and buffers go to `jev_heads.safetensors` under the prefix `heads.`. `head_type`, `head_dropout` and `head_kwargs` go to `jev_config.json`, and `from_pretrained` rebuilds the head from them. Keep every constructor argument JSON-serialisable.
- **Precision and optimisation.** Heads run in `float32` with autocast off, and train at `--head-lr` (default `1e-3`); weight decay applies only to matrices.
- **Semantic init** (`--semantic-head-init`). Implement `output_layers()`, returning one module per dimension whose `weight` has shape `(C, H)`. Its class rows then start at the LM-head rows of the class names, read before the LM head is dropped. Returning `{}` opts out.
- **Never call `lm_head`.** It is replaced by a guard that raises, and the tests assert it gets 0 calls.
- **Tests.** Add your head's name to `HEAD_TYPES` in `tests/test_pipeline.py`. That covers shapes, gradients and a bit-identical save/reload on a tiny real Apertus 1.5 (`pytest -k heads`).

## Seam 2: share results (logit level)

Even with a separate training script, results stay comparable and can be blended.

1. **Same validation.** Use `work/splits.json`: train on images whose `product_fold != 0` and validate on Fold 0, which is 2,371 images from 1,444 products. Score only `human` and `relevant` cells, with `src/eval_utils.py:evaluate` (the leaderboard metric). Never hand-label `dev` or `final`.

2. **Same file format.** Use one `.npz` per model and part, written with `src.calibrate.save_logits`:

   | key | content |
   | --- | --- |
   | `image_ids` | `(N,)` str |
   | `logits_<dimension>` | six arrays, `(N, C)` float32, classes in sorted `CLASSES[dimension]` order |
   | `meta` (optional) | JSON string |
   | `mask_<dimension>` (optional, teacher files only) | `(N,)` bool, the trusted cells for distillation |

   Any row order works: files are aligned by `image_id`. Name the files `val_logits.npz` (Fold 0, with flip-TTA if used: `val_logits_tta.npz`), `dev_logits.npz` and `final_logits.npz`.

3. **Blend, calibrate and submit:**

   ```bash
   python -m src.ensemble --part val --logits ours/val_logits_tta.npz theirs/val_logits.npz --out <work>/ensembles/ab/val_logits.npz
   python -m src.calibrate --logits <work>/ensembles/ab/val_logits.npz          # -> <work>/ensembles/ab/calibration.json
   python -m src.ensemble --part dev --logits ours/dev_logits.npz theirs/dev_logits.npz \
       --calibration <work>/ensembles/ab/calibration.json --out <work>/ensembles/ab/dev_logits.npz   # -> submission.csv
   ```

   Options: `--weights 0.6 0.4` or per-dimension JSON, `--temp`, and `--mode prob|logit`. The `val` report lists each model, the blend, and the per-dimension gain over the best single model.

4. **One-model alternative.** Checkpoints of this pipeline with the same base and the same prompt and head config can be merged with `python -m src.soup` at zero extra inference cost. Compare the soup against the logit ensemble on Fold 0.
