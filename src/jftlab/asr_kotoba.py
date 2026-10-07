"""Adapter Kotoba-Whisper v2.1. Import torch/transformers chỉ trong lớp để unit test không cần model."""
import numpy as np

from jftlab.types import Segment

MODEL_ID = "kotoba-tech/kotoba-whisper-v2.1"
GEN_KWARGS = {"language": "ja", "task": "transcribe"}


def chunks_to_segments(chunks: list[dict], audio_dur: float) -> list[Segment]:
    out: list[Segment] = []
    for c in chunks:
        start, end = c["timestamp"]
        if end is None:
            end = audio_dur
        text = (c.get("text") or "").strip()
        if not text or end <= start:
            continue
        out.append(Segment(float(start), float(end), text))
    return out


class KotobaAsr:
    def __init__(self, device: str, chunk_length_s: int = 15, batch_size: int = 16) -> None:
        import torch
        from transformers import pipeline

        self.chunk_length_s = chunk_length_s
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.pipe = pipeline(
            model=MODEL_ID, torch_dtype=dtype, device=device, batch_size=batch_size,
            trust_remote_code=True, punctuator=True,
        )

    def transcribe(self, wave: np.ndarray, audio_dur: float) -> list[Segment]:
        result = self.pipe({"raw": wave, "sampling_rate": 16000}, chunk_length_s=self.chunk_length_s,
                           return_timestamps=True, generate_kwargs=GEN_KWARGS)
        return chunks_to_segments(result.get("chunks", []), audio_dur)

    def transcribe_batch(self, waves: list[np.ndarray]) -> list[str]:
        if not waves:
            return []
        inputs = [{"raw": w, "sampling_rate": 16000} for w in waves]
        results = self.pipe(inputs, chunk_length_s=self.chunk_length_s, return_timestamps=False,
                            generate_kwargs=GEN_KWARGS)
        return [(r.get("text") or "").strip() for r in results]
