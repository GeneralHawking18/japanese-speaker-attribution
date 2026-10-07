"""Kiểu dữ liệu dùng chung cho toàn bộ lab. Chỉ Python thuần."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Turn:
    """Một lượt nói liên tục của một speaker, đơn vị giây."""
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Segment:
    """Một chunk ASR có timestamp."""
    start: float
    end: float
    text: str


@dataclass
class Attributed:
    """Segment đã gán speaker. `via` là nhánh nó đi qua: direct, re_asr, nearest, turn_first."""
    start: float
    end: float
    text: str
    speaker: str
    via: str
    dominance: float
    coverage: float


@dataclass(frozen=True)
class MatchingConfig:
    """Toàn bộ tham số thuật toán, mặc định đúng spec thiết kế mục 4."""
    tau_dominance: float = 0.75
    second_overlap_min_s: float = 0.4
    second_overlap_min_ratio: float = 0.25
    orphan_speech_ratio: float = 0.20
    orphan_max_dist_s: float = 0.5
    cut_padding_s: float = 0.15
    min_piece_s: float = 0.30
    turn_merge_gap_s: float = 0.30
    turn_min_s: float = 0.15
    sentence_merge_gap_s: float = 0.50
    min_speakers: int = 2
    max_speakers: int = 3
    asr_chunk_length_s: int = 15
    max_audio_s: float = 600.0
