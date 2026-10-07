"""Đánh giá một run so với nhãn. Spec thử nghiệm mục 5 và 7."""
import statistics

from jftlab.io import Label, dict_to_attributed, dict_to_turn
from jftlab.metrics import attribution_accuracy, cer, cp_cer, der, map_speakers, timestamp_drift
from jftlab.types import Attributed


def _ref_roles(label: Label) -> dict[str, str]:
    return {s["id"]: s.get("role", "dialogue") for s in label.speakers}


def _ref_text(label: Label) -> str:
    return "".join(s.text for s in sorted(label.sentences, key=lambda s: s.start))


def evaluate_clip(label: Label, final: dict) -> dict:
    hyp = [dict_to_attributed(d) for d in final["segments"]]
    hyp_turns = [dict_to_turn(t) for t in final["turns"]]
    mapping = map_speakers(label.turns, hyp_turns)
    roles = _ref_roles(label)
    attr = attribution_accuracy(label.sentences, hyp, mapping, roles)
    hyp_text = "".join(h.text for h in sorted(hyp, key=lambda h: h.start))
    ref_narr = {s for s, r in roles.items() if r == "narrator"}
    hyp_narr = {mapping.get(s["id"]) for s in final["speakers"] if s["role"] == "narrator"}
    d = final.get("diagnostics", {})
    dur = final.get("duration") or 1.0
    elapsed = {k: d.get(f"elapsed_{k}_s") or 0.0 for k in ("asr", "diar", "match")}
    return {
        "id": label.id, "attribution": attr, "cer": cer(_ref_text(label), hyp_text), "cp_cer": cp_cer(label.sentences, hyp),
        "der": der(label.turns, hyp_turns), "drift": timestamp_drift(label.sentences, hyp),
        "speaker_count_ok": len({t.speaker for t in label.turns}) == len({t.speaker for t in hyp_turns}),
        "has_narrator": bool(ref_narr), "narrator_ok": ref_narr == hyp_narr,
        "ambiguous_ratio": d.get("ambiguous_ratio", 0.0), "n_dropped": len(final.get("dropped", [])),
        "warnings": d.get("warnings", []),
        "rtf": {**{k: v / dur for k, v in elapsed.items()}, "total": sum(elapsed.values()) / dur},
    }


def evaluate_asr_only(label: Label, asr: dict) -> dict:
    hyp = [Attributed(s["start"], s["end"], s["text"], "S00", "asr", 1.0, 1.0) for s in asr["segments"]]
    hyp_text = "".join(h.text for h in hyp)
    return {"id": label.id, "cer": cer(_ref_text(label), hyp_text), "drift": timestamp_drift(label.sentences, hyp),
            "n_segments": len(hyp), "rtf": {"asr": (asr.get("elapsed_s") or 0.0) / (asr.get("duration") or 1.0)}}


def evaluate_diar_only(label: Label, diar: dict) -> dict:
    hyp_turns = [dict_to_turn(t) for t in diar["exclusive"]]
    return {"id": label.id, "der": der(label.turns, hyp_turns),
            "speaker_count_ok": len({t.speaker for t in label.turns}) == len({t.speaker for t in hyp_turns}),
            "has_narrator": any(s.get("role") == "narrator" for s in label.speakers)}


def _mean(xs: list[float]) -> float:
    return float(statistics.fmean(xs)) if xs else 0.0


def aggregate(per_clip: list[dict]) -> dict:
    out: dict = {"n_clips": len(per_clip)}
    attrs = [c["attribution"] for c in per_clip if "attribution" in c]
    if attrs:
        tot = sum(a["n_total"] for a in attrs)
        out["attribution_accuracy"] = sum(a["n_correct"] for a in attrs) / tot if tot else 0.0
        for role in ("dialogue", "narrator"):
            n = sum(a["by_role"].get(role, {}).get("n_total", 0) for a in attrs)
            c = sum(a["by_role"].get(role, {}).get("n_correct", 0) for a in attrs)
            out[f"attribution_accuracy_{role}"] = c / n if n else None
        out["n_missing"] = sum(a["n_missing"] for a in attrs)
        out["errors"] = [{"id": c["id"], **e} for c in per_clip for e in c["attribution"]["errors"]]
    if any("cer" in c for c in per_clip):
        out["mean_cer"] = _mean([c["cer"] for c in per_clip if "cer" in c])
    if any("cp_cer" in c for c in per_clip):
        out["mean_cp_cer"] = _mean([c["cp_cer"] for c in per_clip if "cp_cer" in c])
    if any("der" in c for c in per_clip):
        out["mean_der"] = _mean([c["der"]["der"] for c in per_clip if "der" in c])
    if any("speaker_count_ok" in c for c in per_clip):
        xs = [c for c in per_clip if "speaker_count_ok" in c]
        out["speaker_count_ok_ratio"] = _mean([float(c["speaker_count_ok"]) for c in xs])
        narr = [c for c in xs if c.get("has_narrator")]
        out["speaker_count_ok_ratio_with_narrator"] = _mean([float(c["speaker_count_ok"]) for c in narr]) if narr else None
    if any("narrator_ok" in c for c in per_clip):
        narr = [c for c in per_clip if c.get("has_narrator")]
        non = [c for c in per_clip if "narrator_ok" in c and not c.get("has_narrator")]
        out["narrator_detect_ratio"] = _mean([float(c["narrator_ok"]) for c in narr]) if narr else None
        out["narrator_false_alarm_ratio"] = _mean([float(not c["narrator_ok"]) for c in non]) if non else None
    if any("ambiguous_ratio" in c for c in per_clip):
        out["mean_ambiguous_ratio"] = _mean([c["ambiguous_ratio"] for c in per_clip if "ambiguous_ratio" in c])
    if any("rtf" in c for c in per_clip):
        out["mean_rtf_total"] = _mean([c["rtf"].get("total", c["rtf"].get("asr", 0.0)) for c in per_clip if "rtf" in c])
    drifts = [c["drift"] for c in per_clip if c.get("drift", {}).get("n")]
    if drifts:
        out["drift_median_start"] = _mean([d["median_start"] for d in drifts])
        out["drift_p90_start"] = _mean([d["p90_start"] for d in drifts])
    return out


def _fmt(x) -> str:
    if x is None:
        return "-"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def render_markdown(run: str, summary: dict, per_clip: list[dict]) -> str:
    keys = ["n_clips", "attribution_accuracy", "attribution_accuracy_dialogue", "attribution_accuracy_narrator", "n_missing",
            "mean_cer", "mean_cp_cer", "mean_der", "speaker_count_ok_ratio", "narrator_detect_ratio",
            "narrator_false_alarm_ratio", "mean_ambiguous_ratio", "mean_rtf_total", "drift_median_start"]
    lines = [f"# Run `{run}`", "", "| Số đo | Giá trị |", "|---|---|"]
    lines += [f"| {k} | {_fmt(summary[k])} |" for k in keys if k in summary]
    lines += ["", "## Theo clip", "", "| id | câu đúng | CER | cpCER | DER | ambiguous | cảnh báo |", "|---|---|---|---|---|---|---|"]
    for c in per_clip:
        a = c.get("attribution", {})
        acc = f"{a.get('n_correct', '-')}/{a.get('n_total', '-')}"
        lines.append(f"| {c['id']} | {acc} | {_fmt(c.get('cer'))} | {_fmt(c.get('cp_cer'))} | "
                     f"{_fmt(c.get('der', {}).get('der'))} | {_fmt(c.get('ambiguous_ratio'))} | {','.join(c.get('warnings', [])) or '-'} |")
    errors = summary.get("errors", [])
    if errors:
        lines += ["", "## Câu gán sai", "", "| id | ref speaker | hyp speaker | via | dominance | text |", "|---|---|---|---|---|---|"]
        for e in errors:
            lines.append(f"| {e['id']} | {e['ref_speaker']} | {e['hyp_speaker'] or 'thiếu'} | {e['hyp_via'] or '-'} | "
                         f"{_fmt(e['hyp_dominance'])} | {e['ref_text']} |")
    return "\n".join(lines) + "\n"
