"""E1: transcribe every consultation channel with one STT configuration.

Raw outputs are cached per file in results/raw/<run>/, so an interrupted run resumes.

  python -m experiments.e1_transcribe --backend local --model large-v3-turbo
  python -m experiments.e1_transcribe --backend local --model small.en --no-batch --vad off
  python -m experiments.e1_transcribe --backend groq --model whisper-large-v3 --subset groq
  python -m experiments.e1_transcribe --backend local --model large-v3-turbo --context own
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from clinspeech.data import load_consultations, groq_subset
from clinspeech.stt import GroqWhisper, LocalWhisper, load_env
from clinspeech.text import MED_NAMES, normalize


def med_terms_in_note(c) -> set[str]:
    return set(normalize(c.note).split()) & MED_NAMES

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["local", "groq"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--subset", choices=["all", "groq"], default="all")
    ap.add_argument("--vad", choices=["on", "off"], default="on")
    ap.add_argument("--no-batch", action="store_true")
    ap.add_argument("--context", choices=["none", "own", "mismatched", "meds", "meds-mismatched"],
                    default="none",
                    help="E3: presenting complaint as hotwords. E4 (exploratory): medication names "
                         "from the clinician's note, standing in for a medication list from prior records")
    args = ap.parse_args()

    load_env(ROOT.parent / ".env")
    cons = load_consultations()
    # E3 placebo: the complaint of the next consultation in a fixed rotation
    complaints = [c.presenting_complaint for c in cons]
    mismatched = {c.cid: complaints[(i + 1) % len(cons)] for i, c in enumerate(cons)}
    meds = [", ".join(sorted(med_terms_in_note(c))) or None for c in cons]
    med_ctx = {c.cid: meds[i] for i, c in enumerate(cons)}
    # placebo: the next consultation (in rotation) that has a non-empty medication list
    med_mis = {}
    for i, c in enumerate(cons):
        j = (i + 1) % len(cons)
        while meds[j] is None or j == i:
            j = (j + 1) % len(cons)
        med_mis[c.cid] = meds[j]
    if args.subset == "groq":
        cons = groq_subset(cons)

    run = f"{args.backend}_{args.model.replace('/', '-')}_vad-{args.vad}"
    run += "_seq" if args.no_batch and args.backend == "local" else ""
    run += f"_ctx-{args.context}" if args.context != "none" else ""
    out_dir = ROOT / "results" / "raw" / run
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "local":
        stt = LocalWhisper(args.model, batched=not args.no_batch)
    else:
        stt = GroqWhisper(args.model)

    for c in cons:
        hot = {"none": None, "own": c.presenting_complaint, "mismatched": mismatched[c.cid],
               "meds": med_ctx[c.cid], "meds-mismatched": med_mis[c.cid]}[args.context]
        for ch in ("doctor", "patient"):
            out = out_dir / f"{c.cid}_{ch}.json"
            if out.exists():
                continue
            res = stt.transcribe(c.audio[ch], vad=args.vad == "on", hotwords=hot)
            res.update(cid=c.cid, channel=ch, run=run, context=hot)
            out.write_text(json.dumps(res))
            print(f"{run} {c.cid} {ch}: {res['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
