# Pre-registration: clinical speech front-end on PriMock57

Written and committed **before** any speech model was run on the data. Changes after
that point are listed under *Amendments* with a date and reason.

## Data

PriMock57 (Papadopoulos Korfiatis et al., ACL 2022; CC BY 4.0): 57 mock primary-care
consultations, 7 clinicians, doctor and patient recorded on separate channels
(16 kHz), manual utterance-level transcripts with timings, and the clinician's note.
All 57 consultations and both channels are used. No training on this data except the
cross-validated turn-end classifier in E2.

**Hosted-model subset.** Groq's free tier limits audio hours per day, so hosted models
run on a fixed subset: every 6th consultation in sorted order (10 consultations,
`groq_subset()` in `clinspeech/data.py`). Local models are reported on all 57 and on
the same subset.

## Definitions (fixed now)

- **Normalisation:** Whisper's `EnglishTextNormalizer` (via `whisper-normalizer`) for
  reference and hypothesis; transcript tags `<UNSURE>` are unwrapped, `<UNIN/>` removed.
- **WER:** corpus-level, (S + D + I) / reference words, per channel and pooled.
- **Clinical terms:** for each consultation, the words that (a) appear in the
  clinician's note, (b) appear in the reference transcript, (c) have 4+ letters and
  (d) have Zipf frequency < 4.0 in `wordfreq` English. **Clinical-term recall** is
  occurrence-level: sum over terms of min(hyp count, ref count) / ref count, pooled
  over both channels.
- **Real-time factor:** audio seconds / wall-clock seconds on this machine
  (RTX 3050 Laptop, 4 GB) or round-trip time for hosted calls.
- **Intervals:** 2,000 bootstrap resamples of consultations.

## E1: which speech-to-text model

Runs: faster-whisper `tiny.en`, `small.en`, `distil-large-v3`, `large-v3-turbo`,
`large-v3` (batched, Silero VAD, beam 5, int8_float16); Groq `whisper-large-v3` and
`whisper-large-v3-turbo` on the subset. Reported: WER with S/D/I, doctor vs patient
WER, clinical-term recall, speed, USD per audio hour.

- **H1 (VAD).** On single-speaker channels, which are mostly silence, Whisper without
  voice-activity detection inserts more words. Test: `small.en` sequential decoding,
  VAD off vs on, per-file insertion rate, one-sided Wilcoxon signed-rank over 114
  files, p < 0.05.
- **H2 (terms).** For every model, clinical-term recall is lower than overall word
  recall (1 - (S + D) / N). Descriptive, reported per model.
- **H3 (speaker).** Patient-channel WER is higher than doctor-channel WER
  (descriptive, per model).

## E2: when should a voice agent reply?

A voice agent in the clinician's seat has to decide, at each pause in the patient's
speech, whether the patient has finished.

- **Pauses:** gaps between Silero VAD speech segments on the patient channel
  (min silence 100 ms, 30 ms speech padding, default threshold 0.5). The last pause
  of a file is dropped. "Turn so far" is measured from the moment the patient resumed
  after the previous turn end.
- **Label:** a pause from *a* to *b* is a **turn end** if the doctor's next
  non-backchannel utterance (manual transcript) starts in [*a* - 0.3 s, *b*);
  otherwise it is a **hold** (the patient carries on). Backchannel: a doctor utterance
  of at most 2 normalised words, all from {okay, ok, mm, mhm, hmm, yeah, yes, right,
  uh, huh, sure, alright, i, see}.
- **Policy:** the agent replies when silence reaches wait time *W*. A hold of
  duration *d* is a **cut-in** if *W* < *d*. At turn ends the response delay is *W*.
- **Silence-only baseline:** constant *W* = *T*.
- **Hybrid:** a classifier reads the patient's words before the pause (from the
  `large-v3-turbo` word timestamps, words ending by *a* + 50 ms) and gives
  p(turn end). *W* = *T_fast* if p >= theta, else *T_slow*. Classifier: logistic
  regression on word 1-2-grams of the last 4 words (punctuation kept) plus turn
  duration so far and pauses so far. Grid: *T_fast* in 200-600 ms, *T_slow* in
  800-2,000 ms, theta in 0.1-0.9; chosen on training folds to minimise cut-ins subject
  to mean turn-end delay <= budget.
- **Evaluation:** 5-fold cross-validation grouped by consultation (folds fixed by
  sorted index mod 5).
- **Primary (H4):** at a 700 ms mean-delay budget, the hybrid's held-out cut-in rate
  (cut-ins / holds) is at least **25% lower (relative)** than silence-only at
  *T* = 700 ms, and the consultation-bootstrap 95% CI of the difference excludes 0.
- **Secondary:** full trade-off curves; the human clinicians' own response gaps; an
  LLM (`gpt-oss-20b` on Groq) as the classifier on the hosted subset, with its added
  latency counted in *W*.

Limitation stated in advance: offline word timestamps stand in for streaming partial
transcripts, which flatters the text classifier.

## E3: does pre-call context help transcription?

The presenting complaint stands in for what an agent knows before a call (a referral
reason). Model: `large-v3-turbo`. Conditions: no context; the consultation's own
complaint as hotwords; a **mismatched** complaint (the next consultation's, a
placebo for "any medical words").

- **Metric:** clinical-term recall over terms that appear in **neither** the own nor
  the mismatched complaint (so the prompt cannot hand over the answer).
- **Primary (H5):** own > mismatched, per-consultation recall, one-sided Wilcoxon
  signed-rank, p < 0.05. **H6:** own > none, same test.
- **Guard:** WER with own context must not exceed no-context WER by more than
  0.5 points; if it does, context is reported as harmful whatever H5 says.

## Amendments

**Amendment 1 (2026-12-04, after the first E1 runs were scored; exploratory, not tests).**
Reading the alignments of `large-v3-turbo` showed two things the pre-registered metrics
hide, so three exploratory analyses are added. The pre-registered numbers are still
reported unchanged.

1. *Spelling variants.* 1,495 substitutions were "ok" -> "okay" (the transcribers wrote
   "OK"); "alright"/"all right" and British "mum"/"mom" add more. A second WER maps
   these three variants before scoring.
2. *Medication names.* Missed clinical terms were mostly drug names (Clenil 13 of 13
   missed). The 31 named drugs and branded products among the 260 clinical terms were
   hand-labelled in `clinspeech/meds.txt` (drug classes left out), and medication-name
   recall is reported next to the recall of the other clinical terms.
3. *E4, medication context.* The same design as E3, but the hotwords are the
   medication names in the clinician's note (48 of 57 consultations have any), with a
   placebo of another consultation's medication list. The note is written during or
   after the call, so this is an **upper bound** for an agent that holds the patient's
   medication list from prior records, not a deployable condition.

The E2 secondary LLM classifier was not run: the Groq free-tier daily token quota was
spent on the retrieval work in Keel.

**Deviation (2026-12-05).** Two local E1 runs were not completed. `distil-large-v3` was not run:
the laptop ran out of disk space for another model download. Local `large-v3` ran out of
GPU memory (4 GB) with batched decoding after 27 of 114 files; the partial run is left out
of every table. `large-v3` vs `large-v3-turbo` is still compared through the hosted runs on
the subset. All other pre-registered runs were completed.
