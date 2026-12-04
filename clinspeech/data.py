"""Load PriMock57: audio paths, utterance-level transcripts, clinician notes."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "primock57"

_INTERVAL = re.compile(
    r'xmin = ([\d.eE+-]+)\s*\n\s*xmax = ([\d.eE+-]+)\s*\n\s*text = "(.*?)"\s*\n',
    re.S,
)


@dataclass
class Utterance:
    start: float
    end: float
    text: str


@dataclass
class Consultation:
    cid: str  # e.g. day1_consultation01
    audio: dict[str, Path]  # {"doctor": path, "patient": path}
    utterances: dict[str, list[Utterance]]
    note: str
    presenting_complaint: str
    highlights: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(u.end for ch in self.utterances.values() for u in ch)


def read_textgrid(path: Path) -> list[Utterance]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    # Skip the file/tier headers: intervals start after "intervals: size"
    body = raw.split("intervals: size", 1)[1]
    out = []
    for xmin, xmax, text in _INTERVAL.findall(body):
        text = text.replace('""', '"').strip()
        if text:
            out.append(Utterance(float(xmin), float(xmax), text))
    return out


def load_consultations(data_dir: Path = DATA_DIR) -> list[Consultation]:
    notes_dir = data_dir / "notes"
    out = []
    for note_path in sorted(notes_dir.glob("day*_consultation*.json")):
        cid = note_path.stem
        note = json.loads(note_path.read_text(encoding="utf-8"))
        audio = {ch: data_dir / "audio" / f"{cid}_{ch}.wav" for ch in ("doctor", "patient")}
        utts = {
            ch: read_textgrid(data_dir / "transcripts" / f"{cid}_{ch}.TextGrid")
            for ch in ("doctor", "patient")
        }
        out.append(
            Consultation(
                cid=cid,
                audio=audio,
                utterances=utts,
                note=note["note"],
                presenting_complaint=note.get("presenting_complaint", ""),
                highlights=note.get("highlights", []),
            )
        )
    return out


def groq_subset(consultations: list[Consultation]) -> list[Consultation]:
    """Fixed subset for hosted models (free-tier audio quota): every 6th consultation."""
    return [c for i, c in enumerate(consultations) if i % 6 == 0]
