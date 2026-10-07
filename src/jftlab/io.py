"""Đọc ghi JSON nhãn và kết quả. Mọi file UTF-8, ensure_ascii=False."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jftlab.types import Attributed, Turn

AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac")


@dataclass(frozen=True)
class LabelSentence:
    speaker: str
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Label:
    id: str
    speakers: list[dict]
    turns: list[Turn]
    sentences: list[LabelSentence]


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_label(path: Path) -> Label:
    d = load_json(path)
    return Label(
        id=d["id"],
        speakers=d.get("speakers", []),
        turns=[dict_to_turn(t) for t in d["turns"]],
        sentences=[LabelSentence(s["speaker"], float(s["start"]), float(s["end"]), s["text"]) for s in d["sentences"]],
    )


def list_ids(root: Path, split: str) -> list[str]:
    folder = Path(root) / "data" / split / "audio"
    return sorted(p.stem for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT)


def turn_to_dict(t: Turn) -> dict:
    return {"speaker": t.speaker, "start": round(t.start, 2), "end": round(t.end, 2)}


def dict_to_turn(d: dict) -> Turn:
    return Turn(float(d["start"]), float(d["end"]), d["speaker"])


def attributed_to_dict(a: Attributed) -> dict:
    return {"speaker": a.speaker, "start": round(a.start, 2), "end": round(a.end, 2), "text": a.text,
            "via": a.via, "dominance": round(a.dominance, 2), "coverage": round(a.coverage, 2)}


def dict_to_attributed(d: dict) -> Attributed:
    return Attributed(float(d["start"]), float(d["end"]), d["text"], d["speaker"], d["via"],
                      float(d["dominance"]), float(d["coverage"]))
