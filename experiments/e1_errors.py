"""Look at the actual errors of one run: missed clinical terms and the most-deleted words.

  python -m experiments.e1_errors local_large-v3-turbo_vad-on
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import jiwer

from clinspeech.data import load_consultations
from clinspeech.text import clinical_terms, normalize, reference

ROOT = Path(__file__).resolve().parents[1]


def main(run: str) -> None:
    cons = load_consultations()
    missed, deleted, subs, ref_counts = Counter(), Counter(), Counter(), Counter()
    for c in cons:
        terms = clinical_terms(c)
        for ch in ("doctor", "patient"):
            f = ROOT / "results" / "raw" / run / f"{c.cid}_{ch}.json"
            if not f.exists():
                continue
            ref, hyp = reference(c, ch), normalize(json.loads(f.read_text())["text"])
            rc, hc = Counter(ref.split()), Counter(hyp.split())
            for t in terms:
                if rc[t] > hc[t]:
                    missed[t] += rc[t] - hc[t]
                ref_counts[t] += rc[t]
            out = jiwer.process_words(ref, hyp)
            r, h = out.references[0], out.hypotheses[0]
            for a in out.alignments[0]:
                if a.type == "delete":
                    deleted.update(r[a.ref_start_idx:a.ref_end_idx])
                elif a.type == "substitute":
                    for x, y in zip(r[a.ref_start_idx:a.ref_end_idx], h[a.hyp_start_idx:a.hyp_end_idx]):
                        subs[(x, y)] += 1
    total_del = sum(deleted.values())
    lines = [f"# Error analysis: `{run}`", "",
             f"Most-deleted words ({total_del} deletions in total; top 15 = "
             f"{100 * sum(v for _, v in deleted.most_common(15)) / total_del:.0f}% of them):", "",
             ", ".join(f"{w} ({n})" for w, n in deleted.most_common(15)), "",
             "Most common substitutions (reference -> transcript):", "",
             ", ".join(f"{a}->{b} ({n})" for (a, b), n in subs.most_common(15)), "",
             f"Clinical terms most often missed (missed / spoken), {sum(missed.values())} misses of "
             f"{sum(ref_counts.values())} occurrences:", "",
             ", ".join(f"{t} ({missed[t]}/{ref_counts[t]})" for t, _ in missed.most_common(25))]
    out = ROOT / "results" / f"e1_errors_{run}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
