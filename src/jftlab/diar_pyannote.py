"""Adapter pyannote speaker-diarization-community-1. Cần pyannote.audio 4.x và HF token."""
import numpy as np

from jftlab.types import Turn

MODEL_ID = "pyannote/speaker-diarization-community-1"


def annotation_to_turns(annotation) -> list[Turn]:
    return [Turn(float(seg.start), float(seg.end), str(label))
            for seg, _track, label in annotation.itertracks(yield_label=True)]


class PyannoteDiar:
    def __init__(self, token: str, device: str) -> None:
        import torch
        from pyannote.audio import Pipeline

        self.pipeline = Pipeline.from_pretrained(MODEL_ID, token=token)
        self.pipeline.to(torch.device(device if device != "mps" else "cpu"))

    def diarize(self, wave: np.ndarray, num_speakers: int | None, min_speakers: int, max_speakers: int) -> dict[str, list[Turn]]:
        import torch

        audio = {"waveform": torch.from_numpy(wave).unsqueeze(0), "sample_rate": 16000}
        kwargs = {"num_speakers": num_speakers} if num_speakers else {"min_speakers": min_speakers, "max_speakers": max_speakers}
        output = self.pipeline(audio, **kwargs)
        return {
            "exclusive": annotation_to_turns(output.exclusive_speaker_diarization),
            "full": annotation_to_turns(output.speaker_diarization),
        }
