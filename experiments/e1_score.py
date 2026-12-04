"""Score every run in results/raw/: WER (with S/D/I), clinical-term recall, speed, cost.

Writes results/e1_per_file.csv and results/e1_summary.md.
Confidence intervals: 2,000 bootstrap resamples of consultations (files of one
consultation move together).
"""
from __future__ import annotations

import json
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf

from clinspeech.data import groq_subset, load_consultations
from clinspeech.text import (clinical_terms, med_terms, normalize, normalize_v2, reference,
                             reference_v2, term_counts)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
# USD per audio hour, Groq on-demand list price (checked 2026-12-04, see README).
GROQ_USD_PER_HOUR = {"whisper-large-v3": 0.111, "whisper-large-v3-turbo": 0.04}
RNG = np.random.default_rng(0)


def per_file_rows(cons) -> pd.DataFrame:
    by_id = {c.cid: c for c in cons}
    dur = {}
    rows = []
    for run_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        for f in sorted(run_dir.glob("*.json")):
            r = json.loads(f.read_text())
            c = by_id[r["cid"]]
            ch = r["channel"]
            key = (c.cid, ch)
            if key not in dur:
                dur[key] = sf.info(str(c.audio[ch])).duration
            ref, hyp = reference(c, ch), normalize(r["text"])
            o = jiwer.process_words(ref, hyp)
            hits, total = term_counts(ref, hyp, clinical_terms(c))
            mh, mt = term_counts(ref, hyp, med_terms(c))
            ref2, hyp2 = reference_v2(c, ch), normalize_v2(r["text"])
            o2 = jiwer.process_words(ref2, hyp2)
            rows.append(dict(run=run_dir.name, cid=c.cid, channel=ch, ref_words=len(ref.split()),
                             sub=o.substitutions, dele=o.deletions, ins=o.insertions,
                             term_hits=hits, term_total=total, med_hits=mh, med_total=mt,
                             ref_words2=len(ref2.split()), sub2=o2.substitutions, dele2=o2.deletions,
                             ins2=o2.insertions, seconds=r["seconds"], audio_s=dur[key]))
    return pd.DataFrame(rows)


def ratio_ci(df: pd.DataFrame, num, den) -> tuple[float, float, float]:
    g = df.groupby("cid")[[*num, den]].sum()
    point = g[num].sum(axis=1).sum() / g[den].sum()
    boots = []
    for _ in range(2000):
        s = g.iloc[RNG.integers(0, len(g), len(g))]
        boots.append(s[num].sum(axis=1).sum() / s[den].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def summarize(df: pd.DataFrame, label: str) -> str:
    lines = [f"### {label}", "",
             "| Run | Files | WER % (95% CI) | Sub / Del / Ins % | Doctor WER % | Patient WER % "
             "| Clinical-term recall % (95% CI) | Terms | Real-time factor | USD per audio hour |",
             "|---|---:|---|---|---:|---:|---|---:|---:|---:|"]
    for run, d in df.groupby("run", sort=False):
        w, wlo, whi = ratio_ci(d, ["sub", "dele", "ins"], "ref_words")
        t, tlo, thi = ratio_ci(d, ["term_hits"], "term_total")
        n = d.ref_words.sum()
        s, de, i = (100 * d[k].sum() / n for k in ("sub", "dele", "ins"))
        chw = {ch: 100 * x[["sub", "dele", "ins"]].sum().sum() / x.ref_words.sum()
               for ch, x in d.groupby("channel")}
        rtf = d.audio_s.sum() / d.seconds.sum()
        model = run.split("_")[1]
        cost = GROQ_USD_PER_HOUR.get(model, 0.0) if run.startswith("groq") else 0.0
        lines.append(
            f"| {run} | {len(d)} | {100*w:.1f} ({100*wlo:.1f}-{100*whi:.1f}) | {s:.1f} / {de:.1f} / {i:.1f} "
            f"| {chw.get('doctor', float('nan')):.1f} | {chw.get('patient', float('nan')):.1f} "
            f"| {100*t:.1f} ({100*tlo:.1f}-{100*thi:.1f}) | {d.term_total.sum()} | {rtf:.0f}x "
            f"| {'local GPU' if not cost else f'${cost:.3f}'} |")
    return "\n".join(lines) + "\n"


def hypotheses(df: pd.DataFrame) -> str:
    from scipy.stats import wilcoxon

    out = ["### Pre-registered hypotheses", ""]
    on, off = "local_small.en_vad-on_seq", "local_small.en_vad-off_seq"
    if {on, off} <= set(df.run):
        a = df[df.run == off].set_index(["cid", "channel"])
        b = df[df.run == on].set_index(["cid", "channel"])
        idx = a.index.intersection(b.index)
        ra, rb = a.loc[idx, "ins"] / a.loc[idx, "ref_words"], b.loc[idx, "ins"] / b.loc[idx, "ref_words"]
        p = wilcoxon(ra, rb, alternative="greater").pvalue
        out.append(f"- **H1 (VAD):** insertion rate without VAD {100 * a.loc[idx, 'ins'].sum() / a.loc[idx, 'ref_words'].sum():.1f}% "
                   f"vs with VAD {100 * b.loc[idx, 'ins'].sum() / b.loc[idx, 'ref_words'].sum():.1f}% over {len(idx)} files; "
                   f"one-sided Wilcoxon p = {p:.2g} -> **{'supported' if p < 0.05 else 'not supported'}**. "
                   f"Files where VAD-off inserted more: {(ra > rb).sum()} of {len(idx)}.")
    for run, d in df[~df.run.str.contains("ctx-")].groupby("run", sort=False):
        n = d.ref_words.sum()
        word_recall = 1 - (d["sub"].sum() + d.dele.sum()) / n
        term_recall = d.term_hits.sum() / d.term_total.sum()
        wer_ch = d.groupby(["cid", "channel"])[["sub", "dele", "ins", "ref_words"]].sum()
        w = (wer_ch[["sub", "dele", "ins"]].sum(axis=1) / wer_ch.ref_words).unstack()
        w = w.dropna()
        p3 = wilcoxon(w["patient"], w["doctor"], alternative="greater").pvalue if len(w) > 5 else float("nan")
        out.append(f"- `{run}`: H2 term recall {100 * term_recall:.1f}% vs word recall {100 * word_recall:.1f}% "
                   f"-> **{'supported' if term_recall < word_recall else 'not supported'}**; "
                   f"H3 patient WER > doctor WER in {(w['patient'] > w['doctor']).sum()} of {len(w)} consultations "
                   f"(Wilcoxon p = {p3:.2g}).")
    return "\n".join(out) + "\n"


def explore(df: pd.DataFrame, label: str) -> str:
    """Amendment 1 (exploratory): variant-aware WER and medication-name recall."""
    lines = [f"### Exploratory (amendment 1): {label}", "",
             "| Run | WER %, pre-registered normaliser | WER %, + ok/okay, alright, mum/mom (95% CI) "
             "| Medication-name recall % (95% CI) | Medication mentions | Other clinical-term recall % |",
             "|---|---:|---|---|---:|---:|"]
    for run, d in df.groupby("run", sort=False):
        w1 = 100 * d[["sub", "dele", "ins"]].sum().sum() / d.ref_words.sum()
        w2, lo2, hi2 = ratio_ci(d, ["sub2", "dele2", "ins2"], "ref_words2")
        m, mlo, mhi = ratio_ci(d, ["med_hits"], "med_total")
        other = (d.term_hits.sum() - d.med_hits.sum()) / (d.term_total.sum() - d.med_total.sum())
        lines.append(f"| {run} | {w1:.1f} | {100*w2:.1f} ({100*lo2:.1f}-{100*hi2:.1f}) "
                     f"| {100*m:.1f} ({100*mlo:.1f}-{100*mhi:.1f}) | {d.med_total.sum()} | {100*other:.1f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    cons = load_consultations()
    df = per_file_rows(cons)
    df.to_csv(ROOT / "results" / "e1_per_file.csv", index=False)
    sub_ids = {c.cid for c in groq_subset(cons)}
    complete = df.groupby("run").cid.nunique() == len(cons)
    full = df[df.run.isin(complete[complete].index)]
    out = ["# E1 results (generated by experiments/e1_score.py)", "",
           "Real-time factor = audio seconds / wall-clock seconds (higher is faster).", ""]
    if len(full):
        out.append(summarize(full[~full.run.str.contains("ctx-")], f"All {len(cons)} consultations"))
    out.append(summarize(df[df.cid.isin(sub_ids) & ~df.run.str.contains("ctx-")],
                         f"Hosted-model subset ({len(sub_ids)} consultations)"))
    out.append(hypotheses(full if len(full) else df))
    if len(full):
        out.append(explore(full, f"all {len(cons)} consultations"))
    out.append(explore(df[df.cid.isin(sub_ids)], f"hosted-model subset ({len(sub_ids)} consultations)"))
    (ROOT / "results" / "e1_summary.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
