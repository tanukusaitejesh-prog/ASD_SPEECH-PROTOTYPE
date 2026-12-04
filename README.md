# Clinical speech front-end: what a voice agent gets wrong in a GP consultation

A voice agent that sits in on a doctor-patient call has to do three things: transcribe both speakers, get the clinically important words right, and know when the patient has finished talking. This repo measures all three on **PriMock57** (57 mock primary-care consultations, 7 clinicians, doctor and patient on separate channels, manual transcripts with timings and the clinician's note; Papadopoulos Korfiatis et al., ACL 2022, CC BY 4.0).

Every experiment was written down in [`PREREG.md`](PREREG.md) and committed **before** any speech model was run on the data. Analyses added after looking at the results are labelled exploratory there (amendment 1, dated) and here.

**Stack:** Python, faster-whisper / CTranslate2 (int8 on a 4 GB RTX 3050 laptop GPU), Groq's hosted Whisper API, Silero VAD, jiwer, scikit-learn, SciPy.

## Findings

**E1, all 57 consultations (114 channel recordings), local GPU.** Local `large-v3` does not fit a 4 GB GPU with batched decoding, so it is compared through Groq on the subset instead (see PREREG deviation).

| Model | WER % (95% CI) | Patient / doctor WER % | Clinical-term recall % | Speed (x real time) |
|---|---|---:|---:|---:|
| `large-v3-turbo` | **13.5** (12.5-14.5) | 14.9 / 12.5 | **92.4** | 65x |
| `small.en` | 14.8 (13.8-15.9) | 17.1 / 13.3 | 88.2 | 75x |
| `tiny.en` | 20.4 (19.1-21.8) | 22.5 / 19.0 | 71.9 | 227x |

**Hosted subset (10 consultations):** Groq `whisper-large-v3` 15.3% WER (12.5-18.6) at $0.111 per audio hour; Groq `whisper-large-v3-turbo` 15.2% (12.7-18.2) at $0.040; the same turbo model locally 14.5% (11.8-17.8). All scores, S/D/I splits and intervals: [`results/e1_summary.md`](results/e1_summary.md).

1. **Word error rate hides the errors that matter.** The larger models get rare clinical vocabulary right (92-95% recall of rare words that also appear in the clinician's note). **Drug names** are where the errors are, and a smaller model that looks close on WER loses far more of them:

   | Model | WER % | Medication-name recall % (175 mentions, 95% CI) | Other clinical-term recall % |
   |---|---:|---:|---:|
   | `large-v3-turbo` | 13.5 | **75.4** (67.0-85.0) | 94.9 |
   | `small.en` | 14.8 | **53.1** (39.2-67.0) | 93.3 |
   | `tiny.en` | 20.4 | **30.3** (18.0-44.0) | 78.0 |

   The [error analysis](results/e1_errors_local_large-v3-turbo_vad-on.md) shows the misses are brand and drug names heard as ordinary words. Clenil, for example, was missed all 13 times it was said.
2. **The patient's medication list fixes most of them (E4, exploratory).** Passing the medication names from the record to Whisper as hotwords raised medication-name recall from **75.4% to 92.6%**, and cut missed drug mentions from 43 to 13 (43 consultations).
   - A placebo list (another patient's medications) gave 77.7%, so the gain comes from the right list, not from medical words in general: +14.9 points over placebo, 95% CI 6.8-22.3, Wilcoxon p = 0.008.
   - **It costs overall accuracy:** on those 43 consultations, WER rose from 13.7% to 15.7% with either list (the same deletions as in E3 below).
   - The lists come from the clinician's note, which is written during the call, so this is an upper bound for an agent that holds the medication list from prior records.
3. **Generic context hurts (E3, pre-registered).** Giving the presenting complaint as hotwords (what an agent knows from a referral) did not improve clinical-term recall (H5 own vs placebo p = 0.89; H6 own vs none p = 0.97). It **raised WER by 1.1 points**, failing the pre-registered guard.
   - The placebo complaint did the same, so the prompt mechanism itself is the cause.
   - The extra errors are deletions (6.8% to 8.3% of words). In the worst file the context run drops an entire 30-second decoding window.
   - Context is worth passing only when it is exactly the vocabulary at risk, and the deletions it causes have to be watched.
4. **The patient is harder to transcribe than the doctor (H3, supported for every model, p ≤ 0.0015).** For example, large-v3-turbo has 14.9% WER on patients vs 12.5% on doctors, and is worse on the patient in 35 of 57 consultations (Wilcoxon p = 0.0015).
5. **Hosted vs local.** On the 10-consultation hosted subset, Groq's `whisper-large-v3` and `whisper-large-v3-turbo` had the same WER (15.3% vs 15.2%) at a 2.8x price difference ($0.111 vs $0.040 per audio hour, Groq list price checked 2026-12-04). The same turbo model run locally scored 14.5% at 65x real time on a laptop GPU.
6. **VAD (H1, supported, small).** Without voice-activity detection, `small.en` inserted more words on these mostly-silent single-speaker channels: 2.3% vs 2.1% of words, more in 65 of 114 files, one-sided Wilcoxon p = 0.006. WER went from 15.8% to 14.4%.
7. **Two definitions caught out.**
   - Pre-registered H2 (clinical-term recall below overall word recall) held for `tiny.en` (71.9% vs 82.5%) and only marginally for sequential `small.en`. It failed for turbo and batched `small.en`, which recalled rare clinical words *better* than words overall (turbo 92.4% vs 88.3%). For good models, clinical vocabulary is not the weak spot; drug names are.
   - The transcribers wrote "OK", "alright" and "mum" where Whisper writes "okay", "all right" and "mom": 1,495 substitutions were "ok" vs "okay" alone. Mapping these three variants (exploratory) drops turbo's WER from 13.5% to 11.3%.

## When should the agent reply? (E2)

At every pause in the patient's speech the agent has to decide: has the patient finished, or are they just thinking? Replying too early is a **cut-in**.

- **Data:** 7,725 pauses on the patient channels (Silero VAD), each labelled from the manual transcript: 2,506 turn ends (the doctor's next real utterance starts) and 5,219 holds (the patient carries on).
- **Silence-only baseline:** at a 700 ms wait the agent cuts in on **24.8%** of holds.
- **Hybrid:** a logistic-regression classifier reads the patient's last four words plus turn length and pause count (AUROC 0.73). It waits 600 ms when the words look finished and 1,000-1,200 ms when they do not. At the same mean delay (692 ms) it cuts in on **22.0%**: an **11% relative reduction**, 95% CI 7.7-14.3%, from 5-fold cross-validation grouped by consultation.
- **Pre-registered H4 (at least 25%) missed.**
- **Humans are much faster.** The clinicians in these recordings replied after a median of **236 ms** (IQR 24-655 ms), while the patients' mid-turn pauses had a median of 356 ms. Silence alone cannot separate the two at human speed. An agent needs to predict the end of a turn *before* the silence (prosody, streaming partial transcripts), not just classify it afterwards.
- **Stated limitation:** offline word timestamps stand in for streaming partial transcripts, which flatters the text classifier. An LLM classifier was pre-registered as secondary but not run (daily API quota).

## Reproduce

```bash
pip install -r requirements.txt
git clone https://github.com/babylonhealth/primock57 ../data/primock57   # next to this repo; audio via git-lfs
python -m experiments.e1_transcribe --backend local --model large-v3-turbo
python -m experiments.e1_transcribe --backend groq --model whisper-large-v3 --subset groq   # GROQ_API_KEY in ../.env
python -m experiments.e1_transcribe --backend local --model large-v3-turbo --context own    # E3; also mismatched, meds, meds-mismatched
python -m experiments.e1_score && python -m experiments.e3_score && python -m experiments.e4_score
python -m experiments.e2_turns
```

Raw transcripts with word timestamps are cached in `results/raw/<run>/` (one JSON per consultation channel), so scoring reruns without a GPU. Confidence intervals resample consultations (2,000 bootstrap draws).

| Path | What it is |
|---|---|
| `clinspeech/` | Data loading (TextGrid transcripts, notes, audio), normalisation, clinical-term and medication-name definitions, local and hosted Whisper wrappers |
| `experiments/` | One script per experiment: E1 transcription and scoring, E2 turn-taking, E3 and E4 context |
| `results/` | Summaries (`e1_summary.md`, `e3_result.json`, `e4_result.json`, `e2/e2_result.json`) and the error analysis |
| `src/` | The earlier prototype this repo started as: a 1-D convolutional autoencoder on ASDSpeech acoustic feature matrices (`.mat`, not included) |
