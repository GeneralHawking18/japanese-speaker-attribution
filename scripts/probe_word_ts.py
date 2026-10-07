"""Thí nghiệm Q6: Kotoba v2.1 có cho word timestamps không? Thử ba cách, ghi results/probe_word_ts.md."""
import os
import sys
import traceback
from pathlib import Path

from dotenv import load_dotenv

from jftlab.audio import load_wav16k

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DEVICE = os.environ.get("DEVICE", "cpu")
lines = ["# Probe word timestamps (Kotoba v2.1)", ""]


def attempt(name, fn):
    lines.append(f"## {name}")
    try:
        out = fn()
        lines.append("Kết quả: " + ("CÓ word timestamps" if out else "không có"))
        if out:
            lines.extend(f"- {w}" for w in out[:15])
    except Exception as e:  # noqa: BLE001
        lines.append(f"Lỗi: {type(e).__name__}: {e}")
        lines.append("```\n" + traceback.format_exc()[-1500:] + "\n```")
    lines.append("")


def main() -> None:
    from transformers import pipeline
    wave, dur = load_wav16k(Path(sys.argv[1]))
    sample = {"raw": wave, "sampling_rate": 16000}

    def via_pipeline_chunks():
        pipe = pipeline(model="kotoba-tech/kotoba-whisper-v2.1", device=DEVICE, trust_remote_code=True, punctuator=True)
        res = pipe(sample, chunk_length_s=15, return_timestamps=True, generate_kwargs={"language": "ja", "task": "transcribe"})
        words = [c for c in res.get("chunks", []) if "words" in c or len(c.get("text", "")) <= 2]
        return [str(w) for w in words]

    def via_return_word():
        pipe = pipeline(model="kotoba-tech/kotoba-whisper-v2.1", device=DEVICE, trust_remote_code=True, punctuator=False)
        res = pipe(sample, chunk_length_s=15, return_timestamps="word", generate_kwargs={"language": "ja", "task": "transcribe"})
        return [f"{c['timestamp']} {c['text']}" for c in res.get("chunks", [])]

    def via_stable_ts():
        import stable_whisper
        model = stable_whisper.load_hf_whisper("kotoba-tech/kotoba-whisper-v2.0", device=DEVICE)
        res = model.transcribe(wave, language="ja", word_timestamps=True)
        return [f"{w.start:.2f}-{w.end:.2f} {w.word}" for seg in res.segments for w in seg.words]

    attempt("1. Trường word trong chunks của pipeline v2.1", via_pipeline_chunks)
    attempt("2. return_timestamps='word' của transformers", via_return_word)
    attempt("3. stable-ts load_hf_whisper trên v2.0", via_stable_ts)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "probe_word_ts.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
