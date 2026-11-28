"""Pipeline smoke test of the Visual-Jev port on Apertus 1.5 8B (QLoRA, tiny). One sequence per image with six
question blocks; readout at the six `Answer:` positions; CE restricted to the option letters (my call, ablate vs full-vocab).
  python smoke_train.py --n 64 --steps 40 --px 384
"""
import argparse, csv, glob, random, time, torch, torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import prompts as P

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64); ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--px", type=int, default=384); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--r", type=int, default=16); ap.add_argument("--ga", type=int, default=4)
ap.add_argument("--root", default="/home/codegott/galaxus/data/raw/")
a = ap.parse_args()

path = glob.glob("/home/codegott/galaxus/hf-cache/hub/models--swiss-ai--Apertus-v1.5-8B/snapshots/*")[0]
proc = AutoProcessor.from_pretrained(path); tok = proc.tokenizer
m = AutoModelForMultimodalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"))
m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
m = get_peft_model(m, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05,
    target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(up|down)_proj)", task_type="CAUSAL_LM"))
m.print_trainable_parameters()

LET = [tok(" " + c, add_special_tokens=False).input_ids for c in P.LETTERS]
assert all(len(x) == 1 for x in LET); LET = torch.tensor([x[0] for x in LET]).cuda()
MARK = tok("Answer:", add_special_tokens=False).input_ids  # newline merges with the previous token, so match Answer + ":" only

def load(pth):
    im = Image.open(a.root + pth)
    if im.mode in ("RGBA", "LA", "P") or "transparency" in im.info:
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB"); im.thumbnail((a.px, a.px)); return im

def build(r):
    msgs = [{"role": "user", "content": [{"type": "image", "image": load(r["image_path"])}, {"type": "text", "text": P.full_text(r)}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    return inp, P.readout_positions(inp["input_ids"][0].tolist(), MARK)

rows = [r for r in csv.DictReader(open(a.root + "train.csv"))]
random.Random(0).shuffle(rows)
def usable(r): return any(r[d + "_source"] == "human" and r[d + "_relevant"].lower() == "true" for d in P.DIMS)
rows = [r for r in rows if usable(r)][:a.n]
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
m.train(); t0 = time.time(); run = []
for step in range(a.steps):
    r = rows[step % len(rows)]
    inp, pos = build(r); inp = {k: v.to(0) for k, v in inp.items()}
    out = m.base_model.model.model(**inp)  # backbone only, then project only the six readout positions
    hs = out.last_hidden_state[0, pos]                       # [6, d]
    logits = m.base_model.model.lm_head(hs)[:, LET]          # [6, 13] letter logits
    loss, k = 0.0, 0
    for j, d in enumerate(P.DIMS):
        if r[d + "_source"] != "human" or r[d + "_relevant"].lower() != "true": continue
        cl = P.classes(d); y = cl.index(r[d]); loss = loss + F.cross_entropy(logits[j, :len(cl)].float()[None], torch.tensor([y]).cuda()); k += 1
    if k == 0: continue
    (loss / k / a.ga).backward(); run.append(float(loss) / k)
    if (step + 1) % a.ga == 0: opt.step(); opt.zero_grad()
    if step % 5 == 0: print(f"step {step} loss {sum(run[-5:])/len(run[-5:]):.3f} tok {inp['input_ids'].shape[1]} "
                           f"{(time.time()-t0)/(step+1):.2f}s/it peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
print("done", time.time() - t0)
