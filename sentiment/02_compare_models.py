"""3) 약한 라벨(≤3.10 부정 / ≥4.50 긍정) + 중복 제거 후 사전 기반 vs TF-IDF+LR vs LSTM 비교.

입력: out/tokens.parquet (01 스크립트), ../raw.csv (review_ai_score)
출력: out/results.json, out/results.md, out/split_ids.parquet
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, recall_score, precision_score, average_precision_score
from sklearn.model_selection import train_test_split

SEED = 42
NEG_T, POS_T = 3.10, 4.50
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
rng = np.random.default_rng(SEED)

# ---------------- 데이터 & 약한 라벨 ----------------
tok = pd.read_parquet(OUT / "tokens.parquet")
score = pd.read_csv(HERE.parent / "raw.csv", usecols=["review_id", "review_ai_score"], dtype={"review_id": str})
df = tok.merge(score, on="review_id", how="inner")
log = {"rows_joined": len(df)}
df["label"] = np.where(df.review_ai_score <= NEG_T, 1, np.where(df.review_ai_score >= POS_T, 0, -1))  # 1 = 부정
log["excluded_middle(3.10<s<4.50)"] = int((df.label == -1).sum())
df = df[df.label >= 0]
df["key"] = df.tokens.map(" ".join)
log["empty_tokens_dropped"] = int((df.key == "").sum())
df = df[df.key != ""]
log["before_dedup"] = len(df)
# 같은 토큰열인데 라벨이 다르면 모순 → 제거, 나머지는 1건만 유지
conflict = df.groupby("key").label.nunique()
conflict_keys = set(conflict[conflict > 1].index)
log["conflicting_keys_dropped"] = len(conflict_keys)
df = df[~df.key.isin(conflict_keys)].drop_duplicates("key")
log["after_dedup"] = len(df)
log["label_counts_after_dedup"] = {"pos(0)": int((df.label == 0).sum()), "neg(1)": int((df.label == 1).sum())}

train, tmp = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
valid, test = train_test_split(tmp, test_size=0.5, stratify=tmp.label, random_state=SEED)
pd.concat([train.assign(split="train"), valid.assign(split="valid"), test.assign(split="test")])[
    ["review_id", "label", "split"]].to_parquet(OUT / "split_ids.parquet", index=False)
log["split_sizes"] = {"train": len(train), "valid": len(valid), "test": len(test)}
print(json.dumps(log, ensure_ascii=False, indent=1), flush=True)
yv, yt = valid.label.values, test.label.values


def evaluate(name, y, prob_neg, thr):
    pred = (prob_neg >= thr).astype(int)
    return {
        "model": name, "threshold": round(float(thr), 3),
        "macro_f1": f1_score(y, pred, average="macro"),
        "neg_recall": recall_score(y, pred, pos_label=1),
        "neg_precision": precision_score(y, pred, pos_label=1, zero_division=0),
        "neg_f1": f1_score(y, pred, pos_label=1),
        "pos_recall": recall_score(y, pred, pos_label=0),
        "neg_pr_auc": average_precision_score(y, prob_neg),
    }


def tune_thr(y, prob):
    """검증셋에서 Macro-F1 최대 임계값 (테스트셋은 사용 안 함)."""
    cands = np.unique(np.quantile(prob, np.linspace(0.5, 0.999, 400)))
    f = [f1_score(y, (prob >= c).astype(int), average="macro") for c in cands]
    return float(cands[int(np.argmax(f))])


results = []

# ---------------- 1. 사전 기반 ----------------
POS = {"친절", "좋다", "감사", "꼼꼼", "굿", "추천", "최고", "만족", "편하다", "편안", "깨끗", "깔끔", "자세",
       "상세", "정확", "빠르다", "괜찮다", "따뜻", "다정", "세심", "믿다", "신뢰", "훌륭", "감동", "안심", "좋아지다",
       "낫다", "멋지다", "든든", "고맙다", "행복", "편리", "쾌적", "섬세", "베스트", "잘하다", "명의", "정성", "배려",
       "성실", "유쾌", "밝다", "상냥", "젠틀", "합리", "저렴", "실력", "전문", "능력", "최선", "👍", "❤️", "😊", "😍", "^^"}
NEG = {"불친절", "별로", "최악", "불쾌", "짜증", "화나다", "실망", "비싸다", "과잉", "불만", "엉망", "무시", "불편",
       "아프다", "기분", "나쁘다", "싫다", "황당", "어이없다", "무성의", "성의", "대충", "귀찮다", "오래", "늦다",
       "기다리다", "대기", "형편없다", "비추", "후회", "사기", "돈", "강요", "권유", "쌀쌀", "퉁명", "반말", "막말",
       "무례", "건성", "오진", "부작용", "악화", "환불", "항의", "그냥", "글쎄", "다시는", "절대", "비추천", "재방문",
       "의문", "억지", "신경질", "답답", "불안", "걱정", "문제", "취소", "거절", "거부", "이상하다", "😡", "😤"}
# 흔히 다른 뜻으로도 쓰이는 단어(아프다/기다리다/걱정/재방문/돈 …)는 약한 가중치
WEAK = {"아프다", "기다리다", "대기", "오래", "걱정", "불안", "재방문", "돈", "기분", "그냥", "성의", "문제", "절대", "다시는"}
NEGATORS = {"않다", "안", "못", "없다", "없이", "아니다", "못하다"}


def lex_score(tokens):
    s = 0.0
    for i, t in enumerate(tokens):
        w = 0.0
        if t in POS:
            w = 1.0
        elif t in NEG:
            w = -0.5 if t in WEAK else -1.0
        if w == 0.0:
            continue
        window = tokens[i + 1:i + 4]  # 한국어는 부정어가 뒤에 옴: "친절 하다 않다", "불편 없이"
        if any(n in NEGATORS for n in window):
            w = -w
        s += w
    return s


def lex_prob(series):
    s = series.map(lex_score).values
    return 1 / (1 + np.exp(s))  # score<0 → 부정 확률>0.5


t0 = time.time()
pv, pt = lex_prob(valid.tokens), lex_prob(test.tokens)
results.append(evaluate("자체 도메인 사전 (thr=0.5)", yt, pt, 0.5) | {"sec": time.time() - t0})
results.append(evaluate("자체 도메인 사전 (valid-tuned thr)", yt, pt, tune_thr(yv, pv)))
print(results[-2:], flush=True)

# ---------------- 2. TF-IDF + LR ----------------
t0 = time.time()


def ngrams(tokens):
    return list(tokens) + [a + "_" + b for a, b in zip(tokens, tokens[1:])]


vec = TfidfVectorizer(analyzer=ngrams, min_df=3, max_features=300_000, sublinear_tf=True, dtype=np.float32)
Xtr = vec.fit_transform(train.tokens)
Xv, Xt = vec.transform(valid.tokens), vec.transform(test.tokens)
lr = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, solver="liblinear")
lr.fit(Xtr, train.label.values)
pv, pt = lr.predict_proba(Xv)[:, 1], lr.predict_proba(Xt)[:, 1]
results.append(evaluate("TF-IDF(1-2gram)+LR (thr=0.5)", yt, pt, 0.5) | {"sec": time.time() - t0})
results.append(evaluate("TF-IDF(1-2gram)+LR (valid-tuned thr)", yt, pt, tune_thr(yv, pv)))
fn = np.array(vec.get_feature_names_out())
coef = lr.coef_[0]
top_neg = fn[np.argsort(-coef)[:30]].tolist()
top_pos = fn[np.argsort(coef)[:30]].tolist()
print(results[-2:], flush=True)
del Xtr, Xv, Xt

# ---------------- 3. BiLSTM ----------------
import torch
import torch.nn as nn

torch.manual_seed(SEED)
torch.set_num_threads(8)
MAXLEN, EMB, HID, BS, EPOCHS = 64, 128, 128, 512, 3
from collections import Counter

cnt = Counter(t for toks in train.tokens for t in toks)
itos = ["<pad>", "<unk>"] + [w for w, c in cnt.items() if c >= 3]
stoi = {w: i for i, w in enumerate(itos)}


def encode(series):
    X = np.zeros((len(series), MAXLEN), dtype=np.int64)
    L = np.zeros(len(series), dtype=np.int64)
    for i, toks in enumerate(series):
        ids = [stoi.get(t, 1) for t in toks[:MAXLEN]]
        X[i, :len(ids)] = ids
        L[i] = max(len(ids), 1)
    return torch.from_numpy(X), torch.from_numpy(L)


class BiLSTM(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, EMB, padding_idx=0)
        self.lstm = nn.LSTM(EMB, HID, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(4 * HID, 1)

    def forward(self, x, lens):
        e = self.emb(x)
        packed = nn.utils.rnn.pack_padded_sequence(e, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, _) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != 0).unsqueeze(-1)
        maxpool = out.masked_fill(~mask, -1e4).max(1).values
        last = torch.cat([h[0], h[1]], 1)
        return self.fc(self.drop(torch.cat([maxpool, last], 1))).squeeze(1)


def predict(model, X, L):
    """길이순 정렬 후 배치마다 최대 길이까지만 잘라 계산(패딩 낭비 제거), 원래 순서로 복원."""
    model.eval()
    order = torch.argsort(L)
    out = torch.empty(len(X))
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            idx = order[i:i + 4096]
            ml = int(L[idx].max())
            out[idx] = torch.sigmoid(model(X[idx, :ml], L[idx]))
    return out.numpy()


def length_buckets(L, bs, gen):
    """무작위 순서 → 큰 묶음(bs*50) 안에서 길이순 정렬 → 배치 단위로 섞기."""
    perm = torch.randperm(len(L), generator=gen)
    batches = []
    for j in range(0, len(perm), bs * 50):
        chunk = perm[j:j + bs * 50]
        chunk = chunk[torch.argsort(L[chunk])]
        batches += [chunk[k:k + bs] for k in range(0, len(chunk), bs)]
    return [batches[i] for i in torch.randperm(len(batches), generator=gen)]


t0 = time.time()
Xtr, Ltr = encode(train.tokens)
Xv, Lv = encode(valid.tokens)
Xt, Lt = encode(test.tokens)
ytr = torch.tensor(train.label.values, dtype=torch.float32)
pos_weight = ((ytr == 0).sum() / (ytr == 1).sum()).float()  # 클래스 불균형 보정
model = BiLSTM(len(itos))
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
best, best_state, lstm_log = -1, None, []
for ep in range(EPOCHS):
    model.train()
    gen = torch.Generator().manual_seed(SEED + ep)
    for bi, idx in enumerate(length_buckets(Ltr, BS, gen)):
        ml = int(Ltr[idx].max())
        opt.zero_grad()
        loss = lossf(model(Xtr[idx, :ml], Ltr[idx]), ytr[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if bi % 300 == 0:
            print(f"ep{ep} batch{bi} loss={loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    pv = predict(model, Xv, Lv)
    f = f1_score(yv, (pv >= 0.5).astype(int), average="macro")
    lstm_log.append({"epoch": ep, "valid_macro_f1": f, "sec": time.time() - t0})
    print(lstm_log[-1], flush=True)
    if f > best:
        best, best_state = f, {k: v.clone() for k, v in model.state_dict().items()}
        torch.save({"state": best_state, "itos": itos, "epoch": ep}, OUT / "bilstm.pt")  # 중간 저장
model.load_state_dict(best_state)
pv, pt = predict(model, Xv, Lv), predict(model, Xt, Lt)
results.append(evaluate("BiLSTM (thr=0.5)", yt, pt, 0.5) | {"sec": time.time() - t0})
results.append(evaluate("BiLSTM (valid-tuned thr)", yt, pt, tune_thr(yv, pv)))
torch.save({"state": best_state, "itos": itos}, OUT / "bilstm.pt")

# ---------------- 저장 ----------------
res = pd.DataFrame(results)
(OUT / "results.json").write_text(json.dumps({"data": log, "results": results, "lstm_epochs": lstm_log,
                                              "lr_top_neg_features": top_neg, "lr_top_pos_features": top_pos},
                                             ensure_ascii=False, indent=1, default=float), encoding="utf-8")
cols = ["model", "threshold", "macro_f1", "neg_recall", "neg_precision", "neg_f1", "pos_recall", "neg_pr_auc"]
(OUT / "results.md").write_text(res[cols].round(4).to_markdown(index=False), encoding="utf-8")
print(res[cols].round(4).to_string(index=False))
print("LR top neg:", top_neg)
print("LR top pos:", top_pos)
