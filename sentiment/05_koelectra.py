"""KoELECTRA 파인튜닝 (PBL 문제지 'KoBERT/KoELECTRA 계열 파인튜닝 및 인퍼런스').

- 모델: monologg/koelectra-base-v3-discriminator (Apache-2.0)
- 입력: raw.csv 의 review_text (마스킹된 원문, 형태소 분석 전 문장 그대로)
- 분할: out/split_ids.parquet (다른 모델과 같은 train/valid/test)
- 학습: train 중 부정 전부 + 긍정 12만 건, 1 epoch, AdamW lr=3e-5, 배치 16, 최대 128토큰, fp16, 클래스 불균형 가중치, seed=42
- 출력: out/koelectra/ (모델), out/results.json 에 결과 추가, out/pred_test_koelectra.parquet
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import importlib.util

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
spec = importlib.util.spec_from_file_location("knu", HERE / "04_knu_lexicon.py")
knu = importlib.util.module_from_spec(spec); spec.loader.exec_module(knu)  # evaluate / tune_thr 재사용

SEED, MODEL, MAXLEN, BS, LR, EPOCHS = 42, "monologg/koelectra-base-v3-discriminator", 128, 16, 3e-5, 1
N_POS_TRAIN = 120_000  # GPU(6GB, 노트북) 학습 시간 제약: 부정은 전부, 긍정은 무작위 12만 건만 학습에 사용
torch.manual_seed(SEED); np.random.seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

split = pd.read_parquet(OUT / "split_ids.parquet")
raw = pd.read_csv(HERE.parent / "raw.csv", usecols=["review_id", "review_text"], dtype=str, keep_default_na=False)
df = split.merge(raw, on="review_id")
train, valid, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "valid", "test"))
train = pd.concat([train[train.label == 1], train[train.label == 0].sample(N_POS_TRAIN, random_state=SEED)]).reset_index(drop=True)
print("train used:", len(train), "neg:", int(train.label.sum()), flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(dev)


def loader(d, shuffle):
    def collate(rows):
        enc = tok([r[0] for r in rows], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([r[1] for r in rows])
        return enc
    items = list(zip(d.review_text.tolist(), d.label.tolist()))
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(items, batch_size=BS if shuffle else 256, shuffle=shuffle, collate_fn=collate, generator=g)


def predict(d):
    model.eval(); ps = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        for b in loader(d, False):
            b = {k: v.to(dev) for k, v in b.items() if k != "labels"}
            ps.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu())
    return torch.cat(ps).numpy()


w = torch.tensor([1.0, (train.label == 0).sum() / (train.label == 1).sum()], device=dev)  # 부정 가중치
lossf = torch.nn.CrossEntropyLoss(weight=w.float())
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
tl = loader(train, True)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * len(tl) * EPOCHS), len(tl) * EPOCHS)
scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
t0 = time.time()
for ep in range(EPOCHS):
    model.train()
    for i, b in enumerate(tl):
        b = {k: v.to(dev) for k, v in b.items()}
        y = b.pop("labels")
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            loss = lossf(model(**b).logits.float(), y)
        opt.zero_grad(); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if i % 200 == 0:
            print(f"ep{ep} step{i}/{len(tl)} loss={loss.item():.4f} {time.time()-t0:.0f}s", flush=True)

train_sec = time.time() - t0
model.save_pretrained(OUT / "koelectra"); tok.save_pretrained(OUT / "koelectra")
pv, pt = predict(valid), predict(test)
pd.DataFrame({"review_id": test.review_id, "label": test.label, "prob_neg": pt}).to_parquet(
    OUT / "pred_test_koelectra.parquet", index=False)
new = [knu.evaluate("KoELECTRA-base fine-tune (thr=0.5)", test.label.values, pt, 0.5) | {"sec": train_sec},
       knu.evaluate("KoELECTRA-base fine-tune (valid-tuned thr)", test.label.values, pt, knu.tune_thr(valid.label.values, pv))]
res_path = OUT / "results.json"
res = json.loads(res_path.read_text(encoding="utf-8"))
res["results"] = [r for r in res["results"] if not r["model"].startswith("KoELECTRA")] + new
res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
cols = ["model", "threshold", "macro_f1", "neg_recall", "neg_precision", "neg_f1", "pos_recall", "neg_pr_auc"]
table = pd.DataFrame(res["results"])[cols].round(4)
(OUT / "results.md").write_text(table.to_markdown(index=False), encoding="utf-8")
print(table.to_string(index=False))
