"""E4 (exploratory, amendment 1): does a medication list as context help medication-name recall?

Hotwords = the medication names in the clinician's note. The note is written during or
after the call, so this is an upper bound for an agent that holds the patient's
medication list from prior records. Placebo = another consultation's medication list.
"""
from __future__ import annotations

import json
from pathlib import Path

import jiwer
import numpy as np
from scipy.stats import wilcoxon

from clinspeech.data import load_consultations
from clinspeech.text import clinical_terms, med_terms, normalize, reference, term_counts

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
BASE = "local_large-v3-turbo_vad-on"
RUNS = {"none": BASE, "meds": BASE + "_ctx-meds", "placebo": BASE + "_ctx-meds-mismatched"}
RNG = np.random.default_rng(0)


def hyp_of(run: str, cid: str) -> str:
    return " ".join(normalize(json.loads((RAW / run / f"{cid}_{ch}.json").read_text())["text"])
                    for ch in ("doctor", "patient"))


def boot_diff(a: np.ndarray, b: np.ndarray, ta: np.ndarray) -> tuple[float, float]:
    """95% CI of pooled recall difference, resampling consultations. a, b: hits; ta: totals."""
    d = []
    for _ in range(2000):
        i = RNG.integers(0, len(ta), len(ta))
        d.append((a[i].sum() - b[i].sum()) / ta[i].sum())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    cons = load_consultations()
    hits = {k: [] for k in RUNS}
    other = {k: [0, 0] for k in RUNS}
    wer = {k: [0, 0] for k in RUNS}
    totals, ids = [], []
    for c in cons:
        meds = med_terms(c)
        if not meds or not all((RAW / r / f"{c.cid}_patient.json").exists() for r in RUNS.values()):
            continue
        ref = reference(c, "doctor") + " " + reference(c, "patient")
        others = clinical_terms(c) - meds
        tot = None
        for k, run in RUNS.items():
            hyp = hyp_of(run, c.cid)
            h, tot = term_counts(ref, hyp, meds)
            hits[k].append(h)
            oh, ot = term_counts(ref, hyp, others)
            other[k][0] += oh
            other[k][1] += ot
            o = jiwer.process_words(ref, hyp)
            wer[k][0] += o.substitutions + o.deletions + o.insertions
            wer[k][1] += len(ref.split())
        totals.append(tot)
        ids.append(c.cid)
    t = np.array(totals)
    H = {k: np.array(v) for k, v in hits.items()}
    per = {k: v / t for k, v in H.items()}
    res = {
        "consultations": len(t), "medication_mentions": int(t.sum()),
        "med_recall_pooled": {k: float(v.sum() / t.sum()) for k, v in H.items()},
        "missed_mentions": {k: int(t.sum() - v.sum()) for k, v in H.items()},
        "meds_minus_none_CI": boot_diff(H["meds"], H["none"], t),
        "meds_minus_placebo_CI": boot_diff(H["meds"], H["placebo"], t),
        "p_meds_gt_placebo": float(wilcoxon(per["meds"], per["placebo"], alternative="greater",
                                            zero_method="zsplit").pvalue),
        "p_meds_gt_none": float(wilcoxon(per["meds"], per["none"], alternative="greater",
                                         zero_method="zsplit").pvalue),
        "other_clinical_term_recall": {k: v[0] / v[1] for k, v in other.items()},
        "wer": {k: w[0] / w[1] for k, w in wer.items()},
    }
    out = ROOT / "results" / "e4_result.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
