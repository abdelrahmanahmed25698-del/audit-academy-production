#!/usr/bin/env python3
"""B-27 pre-publish AV-sync for a freshly built (not yet live) video.

Usage: python3 b27_avsync.py <NN-ar|NN-en> <mp4>
ASR-aligns (faster-whisper small, word timestamps) the actual new
narration to the fixed script segments, compares each segment start
with the shipped slide-reveal time recovered from the mp4 itself
(rerender.detect_transition_frames), and writes
pipeline/av_timing/<key>.json overrides for states whose reveal is
off by > 1.2 s with reliable ASR match. Report:
pipeline/av_work/<key>/b27_report.json (per-state shipped vs ASR).
Exit 0 always on completed analysis; prints OVERRIDES=<n>.
Word-share apportionment is never used as proof of sync.
"""
import difflib
import importlib.util
import json
import os
import re
import subprocess
import sys
import wave

import numpy as np
from faster_whisper import WhisperModel

BASE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(BASE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm(w):
    w = re.sub(r"[^\w\u0600-\u06FF]", "", w.lower())
    w = re.sub(r"[\u064b-\u0652\u0640]", "", w)
    return w.translate(str.maketrans("إأآةىؤئ", "اااهيوي"))


def main(key, mp4):
    num, lang = int(key.split("-")[0]), key.split("-")[1]
    work = os.path.join(BASE, "av_work", key)
    os.makedirs(work, exist_ok=True)
    rerender = load("rerender")
    bp = rerender.bp
    bp.load_topic(num, lang)
    states_meta = bp.STATE_SEGS
    th, trans = rerender.detect_transition_frames(
        mp4, len(states_meta) - 1)
    shipped = {sid: (0.0 if i == 0 else trans[i - 1] / 30.0)
               for i, (sid, _seg) in enumerate(states_meta)}

    wav = os.path.join(work, "new.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vn",
                    "-ar", "16000", "-ac", "1", wav], check=True)
    with wave.open(wav) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()),
                              dtype=np.int16).astype(np.float32) / 32768.0
    model = WhisperModel("small", device="cpu", compute_type="int8",
                         cpu_threads=4)
    segments, info = model.transcribe(
        audio, language=lang, word_timestamps=True, beam_size=1,
        vad_filter=False)
    words = []
    for s in segments:
        for w in (s.words or []):
            words.append({"start": round(w.start, 3),
                          "word": w.word.strip()})
    json.dump({"duration": info.duration, "words": words},
              open(os.path.join(work, "asr.json"), "w",
                   encoding="utf-8"), ensure_ascii=False)

    topic = json.load(open(os.path.join(BASE, "topics", f"{num:02d}.json"),
                           encoding="utf-8"))
    txt = open(os.path.join(BASE, "scripts",
                            f"{num:02d}-{topic['slug']}.{lang}.txt"),
               encoding="utf-8").read()
    script_segs = [t.strip() for _, t in
                   re.findall(r"^(\d+)\.\s+(.+)$", txt, re.M)]
    script_words, seg_of = [], []
    for i, s in enumerate(script_segs, 1):
        for w in s.split():
            n = norm(w)
            if n:
                script_words.append(n)
                seg_of.append(i)
    asr_words = [norm(w["word"]) for w in words]
    asr_times = [w["start"] for w in words]
    sm = difflib.SequenceMatcher(a=script_words, b=asr_words,
                                 autojunk=False)
    match_time = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                match_time[i1 + k] = asr_times[j1 + k]
    seg_start, seg_meta = {}, {}
    for i, s in enumerate(script_segs, 1):
        idx = [k for k in range(len(script_words)) if seg_of[k] == i]
        times = [(k, match_time[k]) for k in idx if k in match_time]
        start, pos = None, None
        if times:
            k, t = times[0]
            pos = idx.index(k)
            start = round(t - pos * 0.45, 2) if pos else round(t, 2)
        seg_start[i] = start
        seg_meta[i] = {"matched": len(times), "words": len(idx),
                       "first_pos": pos}

    rows, overrides = [], {}
    prev_start = 0.0
    for sid, seg in states_meta:
        if seg is None:
            continue
        ship = round(shipped[sid], 2)
        asr = seg_start.get(seg)
        meta = seg_meta.get(seg, {})
        reliable = (asr is not None and meta.get("matched", 0) >= 3
                    and (meta.get("first_pos") or 0) <= 3
                    and meta.get("matched", 0) >= 0.3 * meta.get("words", 1))
        delta = round(asr - ship, 2) if asr is not None else None
        applied = None
        if reliable and abs(delta) > 1.2:
            applied = max(round(asr, 2), round(prev_start + 1.0, 2))
            overrides[sid] = applied
        rows.append({"state": sid, "seg": seg, "shipped": ship,
                     "asr_start": asr, "delta": delta,
                     "reliable": reliable, "override": applied,
                     **meta})
        prev_start = applied if applied is not None else ship
        print(f"{sid} seg{seg} shipped={ship} asr={asr} delta={delta} "
              f"reliable={reliable} override={applied}", flush=True)

    os.makedirs(os.path.join(BASE, "av_timing"), exist_ok=True)
    json.dump({"states": overrides,
               "note": f"B-27 pre-publish ASR align {key}; "
                       f"threshold {th}; matched "
                       f"{len(match_time)}/{len(script_words)} words"},
              open(os.path.join(BASE, "av_timing", key + ".json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"key": key, "duration": info.duration,
               "scene_threshold": th,
               "matched_words": len(match_time),
               "script_words": len(script_words),
               "rows": rows, "overrides": overrides},
              open(os.path.join(work, "b27_report.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"OVERRIDES={len(overrides)} matched "
          f"{len(match_time)}/{len(script_words)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
