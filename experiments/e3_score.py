"""E3: does the presenting complaint, given as context, help clinical-term recall?"""
from __future__ import annotations

import json
from pathlib import Path

import jiwer
import numpy as np
from scipy.stats import wilcoxon

from clinspeech.data import load_consultations
from clinspeech.text import clinical_terms, normalize, reference, term_counts

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
BASE = "local_large-v3-turbo_vad-on"
RUNS = {"none": BASE, "own": BASE + "_ctx-own", "mismatched": BASE + "_ctx-mismatched"}


def main() -> None:
    cons = load_consultations()
    complaints = [c.presenting_complaint for c in cons]
    mism = {c.cid: complaints[(i + 1) % len(cons)] for i, c in enumerate(cons)}
    per = {k: [] for k in RUNS}
    wer = {k: [0, 0] for k in RUNS}
    n_terms = 0
    for c in cons:
        excluded = set(normalize(c.presenting_complaint).split()) | set(normalize(mism[c.cid]).split())
        terms = clinical_terms(c) - excluded
        ref = reference(c, "doctor") + " " + reference(c, "patient")
        rec = {}
        for k, run in RUNS.items():
            hyp = " ".join(normalize(json.loads((RAW / run / f"{c.cid}_{ch}.json").read_text())["text"])
                           for ch in ("doctor", "patient"))
            hits, total = term_counts(ref, hyp, terms)
            rec[k] = (hits, total)
            o = jiwer.process_words(ref, hyp)
            wer[k][0] += o.substitutions + o.deletions + o.insertions
            wer[k][1] += len(ref.split())
        if rec["none"][1] == 0:
            continue
        n_terms += rec["none"][1]
        for k in RUNS:
            per[k].append(rec[k][0] / rec[k][1])
    per = {k: np.array(v) for k, v in per.items()}
    res = {
        "consultations": len(per["none"]), "term_occurrences": n_terms,
        "recall_mean": {k: float(v.mean()) for k, v in per.items()},
        "wer": {k: w[0] / w[1] for k, w in wer.items()},
        "H5_own_vs_mismatched_p": float(wilcoxon(per["own"], per["mismatched"], alternative="greater",
                                                 zero_method="zsplit").pvalue),
        "H6_own_vs_none_p": float(wilcoxon(per["own"], per["none"], alternative="greater",
                                           zero_method="zsplit").pvalue),
    }
    res["guard_wer_delta_points"] = 100 * (res["wer"]["own"] - res["wer"]["none"])
    res["guard_pass"] = res["guard_wer_delta_points"] <= 0.5
    out = ROOT / "results" / "e3_result.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
