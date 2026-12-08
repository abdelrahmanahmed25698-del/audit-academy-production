#!/usr/bin/env python3
"""Scene-level production builder — Audit Academy videos.

Productionised version of the MERGE PILOT (pilot-merge/pilot_build.py),
built after the owner's 2026-12-07 decision (option a): synthesise one
TTS call per SCENE (5 calls per video instead of 20 segment calls) and
re-baseline the duration gate PER SERVING MODEL.

Everything audio is REUSED from build_prod.py by import — the Step-0
fades, Step-5 sting zeroing, Step-6 HF de-spike (hf_limit /
condition_segment), the two-pass loudness chain and the full
production QA are build_prod's own functions, called unmodified. The
only differences from build_prod.build() are:
  1. synthesis granularity: scene chunks (head + bullets per scene,
     takeaway riding in the last chunk) instead of single segments;
  2. the timing map's sync units are the chunks (segment start times
     inside a chunk are apportioned by word share of the chunk's
     MEASURED duration — scenes are the sync unit, exactly as graded
     in the pilot);
  3. an added DURATION GATE (recalibrated 2026-12-07, owner-approved
     after MERGE-PILOT-REPORT §8.4 showed a per-chunk +-5 % gate sits
     inside the TTS models' natural per-generation pace scatter,
     sigma ~12 % of mean, and false-fails honest builds): the PRIMARY
     gate is the whole-video aggregate — total measured speech
     duration vs total implied duration (sum over chunks of words x
     per-serving-model rate from pilot-merge/model_rates.json; per
     model+language, derived from the done fleet videos;
     pooled-language fallback where a model has <3 sampled videos)
     must sit within +-5 %; a per-chunk TRIPWIRE at +-20 % aborts the
     build if any single chunk deviates further (catches truncation
     or repetition that aggregate compensation could mask). A gate
     failure aborts the build BEFORE slides/encode — no partial
     publish state: the MP4 is encoded to a temp file inside the work
     dir and only moved to its final path after QA PASS + gate PASS.

Synthesis mirrors build_prod.synth()'s contract at chunk granularity:
same connector (TTS_BIN env), same MODEL_CHAIN order (including the
TTS_MODEL_PIN rotation and TTS_SKIP_MODELS handling build_prod
applies at import), Fenrir voice, no style line, same attempts /
quota-backoff knobs (TTS_ATTEMPTS_PER_MODEL, TTS_QUOTA_WAIT_S,
TTS_SEG_SLEEP_S), same suspiciously-short guard, model rotation on
quota exhaustion, and a tts_log.json in the work dir recording the
serving model of every chunk (the gate needs it; a cached chunk with
no recorded serving model fails the build rather than guessing).

Work dir: work-scene/<NN>-<lang>/ (its own resumable cache; the
segment cache under work/ is never touched). Output:
$SCENE_OUT_DIR/<NN>-<lang>.mp4, default out/ (fleet-compatible).

Usage: python3 build_scene.py <topic_num> <ar|en>
Exit codes (driver-compatible with build_prod.py):
  0 = gate PASS + QA PASS; 2 = duration-gate FAIL or QA FAIL;
  1 = synthesis/infrastructure error.
"""
import importlib.util
import json
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))

_spec = importlib.util.spec_from_file_location(
    "build_prod", os.path.join(BASE, "build_prod.py"))
bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bp)

RATES_PATH = os.path.join(BASE, "model_rates.json")
AGG_TOL = 0.05        # primary gate: whole-video aggregate deviation
TRIPWIRE_TOL = 0.20   # per-chunk abort bound (truncation/repetition)

NUM = LANG = None
WORK = FINAL_MP4 = TMP_MP4 = None
RATES = None


class GateFail(Exception):
    """The duration gate failed (aggregate out of tolerance, or a
    chunk tripped the per-chunk tripwire)."""


def rate_for(model, lang):
    """(rate_s_per_word, basis) for a serving model + language."""
    e = RATES["models"].get(model, {}).get(lang)
    if e is not None:
        return e["rate_s_per_word"], (
            "per-model" if e["status"] == "ok"
            else "pooled-lang-fallback")
    pl = RATES["pooled_by_lang"].get(lang)
    if pl is not None:
        return pl["rate_s_per_word"], "pooled-lang-fallback"
    return RATES["pooled_global"]["rate_s_per_word"], "pooled-global"


def setup(num, lang):
    global NUM, LANG, WORK, FINAL_MP4, TMP_MP4, RATES
    NUM, LANG = num, lang
    expected = bp.load_topic(num, lang)  # sets bp.* globals (fleet dirs)
    WORK = os.path.join(BASE, "work-scene", f"{num:02d}-{lang}")
    os.makedirs(WORK, exist_ok=True)
    out_dir = os.environ.get("SCENE_OUT_DIR") or os.path.join(BASE, "out")
    os.makedirs(out_dir, exist_ok=True)
    FINAL_MP4 = os.path.join(out_dir, f"{num:02d}-{lang}.mp4")
    TMP_MP4 = os.path.join(WORK, ".encode_tmp.mp4")
    bp.WORK = WORK
    bp.OUT_MP4 = TMP_MP4
    RATES = json.load(open(RATES_PATH, encoding="utf-8"))
    segs = bp.parse_segments()
    assert len(segs) == expected, \
        f"{num:02d}-{lang}: script has {len(segs)} segments, " \
        f"spec structure expects {expected}"
    print(f"topic {num:02d} [{lang}]: {len(segs)} segments, "
          f"{sum(len(s.split()) for s in segs)} words (scene mode)",
          flush=True)
    return segs


def chunks_of(segs):
    """PILOT 3-CHUNK VARIANT (pilot-3chunk/ only — fleet build_scene.py
    is untouched): build the fleet's 5 scene groups exactly as
    production does (takeaway riding in the last group), then merge
    them into 3 TTS chunks: (scenes 1+2), (scenes 3+4), (scene 5 +
    takeaway). Everything else — synthesis, conditioning, duration
    gate, QA — is the fleet code unmodified."""
    spec = bp.TOPIC[LANG]
    groups, seg = [], 0
    for sc in spec["scenes"]:
        n = 1 + len(sc["bullets"])
        groups.append(list(range(seg + 1, seg + n + 1)))
        seg += n
    groups[-1].append(seg + 1)  # takeaway
    assert [s for g in groups for s in g] == list(range(1, len(segs) + 1))
    assert len(groups) == 5, f"pilot expects 5 scenes, got {len(groups)}"
    merged = [groups[0] + groups[1], groups[2] + groups[3], groups[4]]
    assert [s for g in merged for s in g] == list(range(1, len(segs) + 1))
    return merged


# ---------------------------------------------------------------- synth
def synth_chunks(segs, groups):
    """One TTS call per scene chunk; mirrors build_prod.synth()."""
    log_path = os.path.join(WORK, "tts_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else []
    served = {}
    for e in log:
        if e.get("ok"):
            served[e["chunk"]] = e["model"]
    results = []
    midx = 0
    for ci, group in enumerate(groups, start=1):
        text = " ".join(segs[s - 1].strip() for s in group)
        words = len(text.split())
        path = os.path.join(WORK, f"chunk{ci:02d}.wav")
        if os.path.exists(path) and os.path.getsize(path) > 2000:
            model = served.get(ci)
            if model is None:
                raise RuntimeError(
                    f"chunk{ci:02d}: cached WAV has no serving-model "
                    f"record in tts_log.json; the per-model duration "
                    f"gate cannot be applied — refusing to guess")
            d = bp.duration(path)
            print(f"chunk{ci:02d}: cached {d:.2f}s (model {model})",
                  flush=True)
            results.append({"chunk": ci, "segs": group, "text": text,
                            "words": words, "file": path,
                            "duration_s": round(d, 3), "model": model})
            continue
        done = False
        while not done:
            model = bp.MODEL_CHAIN[midx]
            last_err = None
            chunk_quota_fail = False
            for attempt in range(1, bp.SEG_ATTEMPTS_PER_MODEL + 1):
                t0 = time.time()
                try:
                    r = subprocess.run(
                        ["python3", bp.TTS, "--text", text,
                         "--voice", bp.VOICE, "--model", model,
                         "--out", path],
                        capture_output=True, text=True, timeout=240)
                    if r.returncode != 0:
                        raise RuntimeError((r.stderr or r.stdout)[-400:])
                    d = bp.duration(path)
                    entry = {"chunk": ci, "attempt": attempt, "ok": True,
                             "raw_duration_s": round(d, 2),
                             "wall_s": round(time.time() - t0, 1),
                             "model": model, "voice": bp.VOICE}
                    log.append(entry)
                    print(f"chunk{ci:02d}: {d:.2f}s (attempt {attempt}, "
                          f"{entry['wall_s']}s wall, model {model})",
                          flush=True)
                    if d < max(0.9, words * 0.14) and attempt < 3:
                        print(f"  WARNING: suspiciously short for {words} "
                              "words; retrying", flush=True)
                        os.remove(path)
                        continue
                    done = True
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    if bp._is_quota(e):
                        chunk_quota_fail = True
                    log.append({"chunk": ci, "attempt": attempt,
                                "ok": False, "error": str(e)[:300],
                                "wall_s": round(time.time() - t0, 1),
                                "model": model, "voice": bp.VOICE})
                    print(f"  chunk{ci:02d} attempt {attempt} FAILED "
                          f"({model}): {str(e)[:160]}", flush=True)
                    wait = bp.QUOTA_WAIT_BASE_S * attempt \
                        if bp._is_quota(e) else 10 * attempt
                    time.sleep(wait)
            if done:
                break
            if chunk_quota_fail and midx < len(bp.MODEL_CHAIN) - 1:
                print(f"chunk{ci:02d}: quota exhausted on {model}; "
                      f"rotating to {bp.MODEL_CHAIN[midx + 1]}",
                      flush=True)
                log.append({"chunk": ci, "event": "model_rotation",
                            "from": model, "to": bp.MODEL_CHAIN[midx + 1]})
                midx += 1
                json.dump(log, open(log_path, "w"), ensure_ascii=False,
                          indent=1)
                continue
            raise RuntimeError(f"chunk{ci:02d} failed after retries on "
                               f"{model}: {last_err}")
        json.dump(log, open(log_path, "w"), ensure_ascii=False, indent=1)
        results.append({"chunk": ci, "segs": group, "text": text,
                        "words": words, "file": path,
                        "duration_s": round(bp.duration(path), 3),
                        "model": model})
        time.sleep(bp.SEG_SLEEP_S)
    json.dump(results, open(os.path.join(WORK, "chunks.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(log, open(log_path, "w"), ensure_ascii=False, indent=1)
    return results


# ------------------------------------------------- timing + duration gate
def build_timing_chunks(meta, segs, groups):
    trimmed = []
    for c in meta:
        dst = os.path.join(WORK, f"chunk{c['chunk']:02d}_t.wav")
        bp.condition_segment(c["file"], dst)
        d = bp.duration(dst)
        trimmed.append({**c, "file": dst, "duration_s": round(d, 3),
                        "raw_duration_s": c["duration_s"]})
        print(f"chunk{c['chunk']:02d}: raw {c['duration_s']:.2f}s -> "
              f"speech {d:.2f}s", flush=True)
    json.dump(trimmed, open(os.path.join(WORK, "chunks_trimmed.json"),
                            "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # --- DURATION GATE (owner recalibration 2026-12-07, after §8.4:
    # primary = whole-video aggregate +-5 % vs serving-model rates;
    # per-chunk tripwire +-20 % catches truncation/repetition that
    # aggregate compensation could mask) ---
    gate = []
    tot_measured = tot_implied = 0.0
    for c in trimmed:
        rate, basis = rate_for(c["model"], LANG)
        implied = c["words"] * rate
        dev = c["duration_s"] / implied - 1.0
        ok = abs(dev) <= TRIPWIRE_TOL
        tot_measured += c["duration_s"]
        tot_implied += implied
        gate.append({"chunk": c["chunk"], "segs": c["segs"],
                     "words": c["words"], "model": c["model"],
                     "rate_basis": basis, "rate_s_per_word": rate,
                     "implied_s": round(implied, 2),
                     "measured_speech_s": c["duration_s"],
                     "deviation_pct": round(dev * 100, 1),
                     "tripwire_pass": ok, "pass": ok})
        print(f"duration tripwire chunk{c['chunk']:02d}: {c['words']} "
              f"words x {rate:.4f} s/word ({c['model']}, {basis}) = "
              f"{implied:.2f}s implied vs {c['duration_s']:.2f}s "
              f"measured -> {dev * 100:+.1f}% "
              f"({'PASS' if ok else 'TRIPWIRE FAIL'}; "
              f"tol +-{TRIPWIRE_TOL * 100:.0f}%)",
              flush=True)
    agg_dev = tot_measured / tot_implied - 1.0
    agg_ok = abs(agg_dev) <= AGG_TOL
    print(f"duration gate AGGREGATE: {tot_measured:.2f}s measured vs "
          f"{tot_implied:.2f}s implied -> {agg_dev * 100:+.1f}% "
          f"({'PASS' if agg_ok else 'FAIL'}; "
          f"tol +-{AGG_TOL * 100:.0f}%)",
          flush=True)
    gate_pass = agg_ok and all(g["tripwire_pass"] for g in gate)
    gate_summary = {"gate_type": "aggregate+tripwire",
                    "tolerance_pct": AGG_TOL * 100,
                    "tripwire_pct": TRIPWIRE_TOL * 100,
                    "rates_file": RATES_PATH,
                    "aggregate": {"implied_s": round(tot_implied, 2),
                                  "measured_speech_s":
                                      round(tot_measured, 2),
                                  "deviation_pct":
                                      round(agg_dev * 100, 1),
                                  "pass": agg_ok},
                    "chunks": gate,
                    "gate_pass": gate_pass}
    json.dump(gate_summary, open(os.path.join(
        WORK, "duration_gate.json"), "w", encoding="utf-8"),
        ensure_ascii=False, indent=1)
    if not gate_pass:
        bad = [g["chunk"] for g in gate if not g["tripwire_pass"]]
        reasons = []
        if not agg_ok:
            reasons.append(f"aggregate {agg_dev * 100:+.1f}% outside "
                           f"+-{AGG_TOL * 100:.0f}%")
        if bad:
            reasons.append(f"tripwire tripped on chunk(s) {bad}")
        raise GateFail("duration gate FAILED: "
                       + "; ".join(reasons)
                       + "; see duration_gate.json")

    # --- timing map (measured chunk durations; segment starts inside
    # a chunk apportioned by word share — pilot construction) ---
    seg_words = {i + 1: len(t.split()) for i, t in enumerate(segs)}
    chunk_of = {}
    for ci, g in enumerate(groups, start=1):
        for s in g:
            chunk_of[s] = ci
    chunk_words = {ci: sum(seg_words[s] for s in g)
                   for ci, g in enumerate(groups, start=1)}

    lead = bp.TITLE_HOLD + bp.PREROLL
    chunk_start, t = {}, lead
    for c in trimmed:
        chunk_start[c["chunk"]] = t
        t += c["duration_s"] + bp.GAP
    narration_end = t - bp.GAP
    endcard = narration_end + bp.END_PAUSE
    total = endcard + bp.END_HOLD

    cum_words = {ci: 0 for ci in chunk_start}
    seg_start = {}
    for s in range(1, len(segs) + 1):
        ci = chunk_of[s]
        c = trimmed[ci - 1]
        seg_start[s] = (chunk_start[ci]
                        + cum_words[ci] / chunk_words[ci]
                        * c["duration_s"])
        cum_words[ci] += seg_words[s]

    states = []
    for sid, seg in bp.STATE_SEGS:
        if sid == "title":
            start = 0.0
        elif sid == "endcard":
            start = endcard
        else:
            start = seg_start[seg]
        states.append({"state": sid, "start": round(start, 3), "seg": seg})
    for i in range(1, len(states)):
        states[i - 1]["end"] = states[i]["start"]
    states[-1]["end"] = round(total, 3)
    cum = 0
    for st in states:
        n = round((st["end"] - st["start"]) * 30)
        st["frames"] = n
        st["frame_start_s"] = round(cum / 30, 3)
        cum += n
        st["frame_end_s"] = round(cum / 30, 3)

    timing = {"title_hold_s": bp.TITLE_HOLD, "preroll_s": bp.PREROLL,
              "gap_s": bp.GAP, "narration_end_s": round(narration_end, 3),
              "total_s": round(total, 3), "total_frames": cum,
              "segments": [{"seg": c["chunk"],
                            "start": round(chunk_start[c["chunk"]], 3),
                            "duration_s": c["duration_s"],
                            "text": c["text"]} for c in trimmed],
              "states": states}
    json.dump(timing, open(os.path.join(WORK, "timing.json"), "w",
                           encoding="utf-8"), ensure_ascii=False,
              indent=1)
    print(f"total: {total:.2f}s / {cum} frames", flush=True)

    def silence(path, dur):
        bp.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                "anullsrc=r=48000:cl=mono", "-t", str(dur), path])
    silence(os.path.join(WORK, "sil_title.wav"), lead)
    silence(os.path.join(WORK, "sil_gap.wav"), bp.GAP)
    silence(os.path.join(WORK, "sil_end.wav"),
            bp.END_PAUSE + bp.END_HOLD)
    parts = [os.path.join(WORK, "sil_title.wav")]
    for i, c in enumerate(trimmed):
        parts.append(c["file"])
        if i < len(trimmed) - 1:
            parts.append(os.path.join(WORK, "sil_gap.wav"))
    parts.append(os.path.join(WORK, "sil_end.wav"))
    with open(os.path.join(WORK, "concat.txt"), "w") as f:
        for p in parts:
            f.write(f"file '{p}'\n")
    bp.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
            "-i", os.path.join(WORK, "concat.txt"), "-ar", "48000",
            "-ac", "1", os.path.join(WORK, "narration_raw.wav")])
    print("narration_raw.wav:", bp.duration(
        os.path.join(WORK, "narration_raw.wav")), "s", flush=True)
    return timing, gate_summary


# ------------------------------------------------------------------ main
def build(num, lang):
    segs = setup(num, lang)
    groups = chunks_of(segs)
    print("chunks:", {i + 1: g for i, g in enumerate(groups)}, flush=True)
    meta = synth_chunks(segs, groups)
    try:
        timing, gate_summary = build_timing_chunks(meta, segs, groups)
    except GateFail as e:
        print("SCENE_BUILD_FAIL:", e, flush=True)
        json.dump({"mode": "scene", "gate_pass": False,
                   "qa_pass": False, "error": str(e)},
                  open(os.path.join(WORK, "scene_summary.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
        return 2
    bp.gen_slides()
    bp.encode(timing)
    summary = bp.qa(timing)
    scene_summary = {"mode": "scene",
                     "gate_pass": gate_summary["gate_pass"],
                     "duration_gate": gate_summary,
                     "qa_pass": summary["qa_pass"],
                     "qa_summary": summary,
                     "final_mp4": FINAL_MP4 if summary["qa_pass"]
                     else None}
    json.dump(scene_summary, open(os.path.join(
        WORK, "scene_summary.json"), "w", encoding="utf-8"),
        ensure_ascii=False, indent=1)
    if summary["qa_pass"]:
        os.replace(TMP_MP4, FINAL_MP4)
        print("published:", FINAL_MP4, os.path.getsize(FINAL_MP4),
              "bytes", flush=True)
        return 0
    print("QA_FAIL — temp MP4 left in work dir, nothing published",
          flush=True)
    return 2


if __name__ == "__main__":
    try:
        rc = build(int(sys.argv[1]), sys.argv[2])
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        sys.exit(1)
    print("DONE scene build rc=", rc, flush=True)
    sys.exit(rc)
