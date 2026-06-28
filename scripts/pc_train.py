#!/usr/bin/env python3
"""Fine-tune ByT5-small to correct Hindi OCR noise. Custom loop, no Trainer."""
import json, os, math, random, time, argparse
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration

OUT = os.path.expanduser("~/ocr-bench/out")
SAVE = os.path.expanduser("~/ocr-bench/pc_model")
MODEL = "google/byt5-small"
MAXLEN = 384

class Pairs(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--data", default=os.path.join(OUT, "pc_train.jsonl"))
    ap.add_argument("--save", default=SAVE)
    a = ap.parse_args()
    save_dir = a.save

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = T5ForConditionalGeneration.from_pretrained(MODEL).cuda()
    model.gradient_checkpointing_enable()

    rows = [json.loads(l) for l in open(a.data)]
    random.Random(0).shuffle(rows)
    val = rows[:500]; train = rows[500:]
    print(f"train={len(train)} val={len(val)}")

    def collate(batch):
        x = tok([b["noisy"] for b in batch], max_length=MAXLEN, truncation=True,
                padding=True, return_tensors="pt")
        y = tok([b["clean"] for b in batch], max_length=MAXLEN, truncation=True,
                padding=True, return_tensors="pt")
        labels = y.input_ids.clone()
        labels[labels == tok.pad_token_id] = -100
        return x.input_ids, x.attention_mask, labels

    dl = DataLoader(Pairs(train), batch_size=a.bs, shuffle=True, collate_fn=collate,
                    num_workers=2, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    steps = a.epochs * len(dl) // a.accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps,
                                                pct_start=0.05)

    step = 0; t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        for i, (ids, am, lab) in enumerate(dl):
            ids, am, lab = ids.cuda(), am.cuda(), lab.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=am, labels=lab).loss / a.accum
            loss.backward()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 100 == 0:
                    print(f"ep{ep} step{step}/{steps} loss={loss.item()*a.accum:.3f} "
                          f"{(time.time()-t0)/60:.1f}min", flush=True)
        # quick val loss
        model.eval(); vl = 0; n = 0
        with torch.no_grad():
            for b in [val[k:k+a.bs] for k in range(0, len(val), a.bs)]:
                ids, am, lab = collate(b); ids, am, lab = ids.cuda(), am.cuda(), lab.cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vl += model(input_ids=ids, attention_mask=am, labels=lab).loss.item(); n += 1
        print(f"== epoch {ep} val_loss={vl/n:.3f} ==", flush=True)

    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir); tok.save_pretrained(save_dir)
    print("saved ->", save_dir)

if __name__ == "__main__":
    main()
