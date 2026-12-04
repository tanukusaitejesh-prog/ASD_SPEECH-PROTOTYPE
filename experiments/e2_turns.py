"""E2: when should a voice agent reply? Silence-only vs text-aware endpointing.

See PREREG.md (E2) for every definition used here.
"""
from __future__ import annotations

import json
import re
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from clinspeech.data import load_consultations
from clinspeech.text import normalize

ROOT = Path(__file__).resolve().parents[1]
ASR_RUN = ROOT / "results" / "raw" / "local_large-v3-turbo_vad-on"
OUT = ROOT / "results" / "e2"
SR = 16000
BACKCHANNEL = {"okay", "ok", "mm", "mhm", "hmm", "yeah", "yes", "right", "uh", "huh",
               "sure", "alright", "i", "see"}
T_FAST = [200, 300, 400, 500, 600]
T_SLOW = list(range(800, 2001, 100))
THETA = [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]
BUDGET = 700
RNG = np.random.default_rng(0)


def is_backchannel(text: str) -> bool:
    w = normalize(text).split()
    return 0 < len(w) <= 2 and all(x in BACKCHANNEL for x in w)


def tokens_before(words, t: float, k: int = 4) -> str:
    ws = [w for s, e, w in words if e <= t + 0.05]
    toks = []
    for w in ws[-k:]:
        w = w.strip().lower()
        toks += re.findall(r"[a-z0-9']+|[?.!,]", w)
    return " ".join(toks[-(k + 2):]) + " </s>"


def pauses_for(c) -> list[dict]:
    audio = decode_audio(str(c.audio["patient"]), sampling_rate=SR)
    segs = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=100, speech_pad_ms=30))
    segs = [(s["start"] / SR, s["end"] / SR) for s in segs]
    doc_onsets = sorted(u.start for u in c.utterances["doctor"] if not is_backchannel(u.text))
    words = json.loads((ASR_RUN / f"{c.cid}_patient.json").read_text())["words"]
    rows, turn_start, n_in_turn = [], segs[0][0] if segs else 0.0, 0
    for (s0, a), (b, _) in zip(segs, segs[1:]):
        turn_end = any(a - 0.3 <= o < b for o in doc_onsets)
        nxt = [o for o in doc_onsets if o >= a - 0.3]
        rows.append(dict(cid=c.cid, a=a, b=b, dur_ms=1000 * (b - a), turn_end=int(turn_end),
                         human_gap_ms=1000 * (nxt[0] - a) if (turn_end and nxt) else np.nan,
                         last=tokens_before(words, a), turn_so_far=a - turn_start,
                         pauses_so_far=n_in_turn))
        if turn_end:
            turn_start, n_in_turn = b, 0
        else:
            n_in_turn += 1
    return rows


def make_clf() -> Pipeline:
    feats = ColumnTransformer([
        ("txt", CountVectorizer(ngram_range=(1, 2), token_pattern=r"[^ ]+", min_df=2), "last"),
        ("num", StandardScaler(), ["turn_so_far", "pauses_so_far"]),
    ])
    return Pipeline([("f", feats), ("lr", LogisticRegression(C=1.0, max_iter=2000))])


def evaluate(df: pd.DataFrame, wait_ms: np.ndarray) -> tuple[float, float]:
    holds = df.turn_end.values == 0
    cut = (wait_ms[holds] < df.dur_ms.values[holds]).mean()
    delay = wait_ms[~holds].mean()
    return cut, delay


def hybrid_wait(p, tf, ts, th):
    return np.where(p >= th, tf, ts).astype(float)


def tune(df: pd.DataFrame, p: np.ndarray, budget: float):
    best = None
    for tf, ts, th in product(T_FAST, T_SLOW, THETA):
        cut, delay = evaluate(df, hybrid_wait(p, tf, ts, th))
        if delay <= budget and (best is None or cut < best[0]):
            best = (cut, tf, ts, th)
    return best[1:] if best else (budget, budget, 1.1)


def oof_probs(df: pd.DataFrame, fold_of: dict, folds) -> np.ndarray:
    p = np.zeros(len(df))
    for k in folds:
        te = df.cid.map(fold_of).values == k
        tr = np.isin(df.cid.map(fold_of).values, [f for f in folds if f != k])
        p[te] = make_clf().fit(df[tr], df.turn_end[tr]).predict_proba(df[te])[:, 1]
    return p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cons = load_consultations()
    cache = OUT / "pauses.csv"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        df = pd.DataFrame([r for c in cons for r in pauses_for(c)])
        df.to_csv(cache, index=False)
    fold_of = {c.cid: i % 5 for i, c in enumerate(cons)}
    df["fold"] = df.cid.map(fold_of)

    # Outer CV: tune policy on inner out-of-fold probabilities, apply to held-out fold.
    rows, test_p = [], np.zeros(len(df))
    waits = {b: np.zeros(len(df)) for b in range(400, 1201, 100)}
    for k in range(5):
        te, tr = df.fold.values == k, df.fold.values != k
        dtr = df[tr].reset_index(drop=True)
        inner = oof_probs(dtr, fold_of, [f for f in range(5) if f != k])
        clf = make_clf().fit(df[tr], df.turn_end[tr])
        test_p[te] = clf.predict_proba(df[te])[:, 1]
        for budget in waits:
            tf, ts, th = tune(dtr, inner, budget)
            waits[budget][te] = hybrid_wait(test_p[te], tf, ts, th)
            if budget == BUDGET:
                rows.append(dict(fold=k, t_fast=tf, t_slow=ts, theta=th))
    df["p_turn_end"] = test_p

    curve = []
    for budget, w in waits.items():
        cut_h, delay_h = evaluate(df, w)
        cut_s, delay_s = evaluate(df, np.full(len(df), float(budget)))
        curve.append(dict(budget_ms=budget, hybrid_cutin=cut_h, hybrid_delay_ms=delay_h,
                          silence_cutin=cut_s, silence_delay_ms=delay_s))
    curve = pd.DataFrame(curve)

    # Primary: bootstrap over consultations at the 700 ms budget.
    w_h, w_s = waits[BUDGET], np.full(len(df), float(BUDGET))
    by_c = {cid: idx for cid, idx in df.groupby("cid").indices.items()}
    cids = list(by_c)
    diffs, rels = [], []
    for _ in range(2000):
        idx = np.concatenate([by_c[cids[i]] for i in RNG.integers(0, len(cids), len(cids))])
        d = df.iloc[idx]
        ch, _ = evaluate(d, w_h[idx])
        cs, _ = evaluate(d, w_s[idx])
        diffs.append(cs - ch)
        rels.append((cs - ch) / cs if cs else 0)
    cut_h, delay_h = evaluate(df, w_h)
    cut_s, delay_s = evaluate(df, w_s)
    from sklearn.metrics import roc_auc_score
    res = dict(
        pauses=len(df), turn_ends=int(df.turn_end.sum()), holds=int((1 - df.turn_end).sum()),
        consultations=df.cid.nunique(),
        classifier_auroc=roc_auc_score(df.turn_end, df.p_turn_end),
        silence_cutin=cut_s, silence_delay_ms=delay_s, hybrid_cutin=cut_h, hybrid_delay_ms=delay_h,
        relative_reduction=(cut_s - cut_h) / cut_s,
        abs_diff_ci=list(np.percentile(diffs, [2.5, 97.5])),
        rel_reduction_ci=list(np.percentile(rels, [2.5, 97.5])),
        human_gap_ms_median=float(np.nanmedian(df.human_gap_ms)),
        human_gap_ms_iqr=list(np.nanpercentile(df.human_gap_ms, [25, 75])),
        hold_pause_ms_median=float(df.dur_ms[df.turn_end == 0].median()),
        policies=rows,
    )
    res["H4_pass"] = bool(res["relative_reduction"] >= 0.25 and res["abs_diff_ci"][0] > 0)
    (OUT / "e2_result.json").write_text(json.dumps(res, indent=2))
    curve.to_csv(OUT / "e2_curve.csv", index=False)
    df.to_csv(OUT / "pauses_scored.csv", index=False)
    print(json.dumps(res, indent=2))
    print(curve.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
