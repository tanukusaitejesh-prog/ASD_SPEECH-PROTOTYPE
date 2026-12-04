"""Speech-to-text backends with a common interface and wall-clock timing.

Every call returns {"text", "words": [[start, end, word], ...], "seconds"} so that
local and hosted models are scored by the same code.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests


def load_audio(path: Path):
    """16 kHz mono float32. PriMock57 is already 16 kHz WAV, so no resampling (and no PyAV)."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    assert sr == 16000, f"{path} is {sr} Hz"
    return audio if audio.ndim == 1 else np.mean(audio, axis=1)


def _add_cuda_dlls() -> None:
    """On Windows, CUDA libraries from the nvidia-* pip wheels must be added explicitly."""
    if os.name != "nt":
        return
    import importlib.util

    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        for sub in ("cublas", "cudnn", "cuda_nvrtc"):
            d = Path(root) / sub / "bin"
            if d.is_dir():
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]


class LocalWhisper:
    """faster-whisper (CTranslate2) on the local GPU."""

    def __init__(self, name: str, device: str = "cuda", compute_type: str = "int8_float16",
                 batched: bool = True, batch_size: int = 8):
        _add_cuda_dlls()
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        self.name = name
        self.model = WhisperModel(name, device=device, compute_type=compute_type)
        self.batched = BatchedInferencePipeline(self.model) if batched else None
        self.batch_size = batch_size

    def transcribe(self, path: Path, vad: bool = True, hotwords: str | None = None) -> dict:
        audio = load_audio(path)
        t0 = time.perf_counter()
        kw = dict(language="en", beam_size=5, word_timestamps=True, hotwords=hotwords)
        if self.batched is not None:
            segments, _ = self.batched.transcribe(audio, batch_size=self.batch_size, **kw)
        else:
            segments, _ = self.model.transcribe(audio, vad_filter=vad, **kw)
        words, texts = [], []
        for seg in segments:  # generator: decoding happens here
            texts.append(seg.text)
            for w in seg.words or []:
                words.append([round(w.start, 3), round(w.end, 3), w.word])
        return {"text": " ".join(t.strip() for t in texts), "words": words,
                "seconds": time.perf_counter() - t0}


class GroqWhisper:
    """Groq hosted Whisper (OpenAI-compatible transcription endpoint)."""

    URL = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(self, name: str):
        self.name = name
        self.key = os.environ["GROQ_API_KEY"]

    def transcribe(self, path: Path, vad: bool = True, hotwords: str | None = None) -> dict:
        data = {"model": self.name, "language": "en", "temperature": "0",
                "response_format": "verbose_json", "timestamp_granularities[]": "word"}
        if hotwords:
            data["prompt"] = hotwords
        upload, mime = path, "audio/wav"
        if path.stat().st_size > 24_000_000:  # free-tier upload cap is 25 MB: send lossless FLAC
            import soundfile as sf
            upload = Path(os.environ.get("TMP", ".")) / (path.stem + ".flac")
            audio, sr = sf.read(str(path))
            sf.write(str(upload), audio, sr, format="FLAC")
            mime = "audio/flac"
        for attempt in range(8):
            with open(upload, "rb") as f:
                t0 = time.perf_counter()
                r = requests.post(self.URL, headers={"Authorization": f"Bearer {self.key}"},
                                  data=data, files={"file": (upload.name, f, mime)},
                                  timeout=600)
                elapsed = time.perf_counter() - t0
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", 30 * (attempt + 1)))
                print(f"  {self.name}: HTTP {r.status_code}, waiting {wait:.0f}s", flush=True)
                time.sleep(min(wait, 900))
                continue
            r.raise_for_status()
            j = r.json()
            words = [[w["start"], w["end"], w["word"]] for w in j.get("words", [])]
            return {"text": j["text"], "words": words, "seconds": elapsed}
        raise RuntimeError(f"{self.name}: gave up on {path.name}")


def load_env(path: Path) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
