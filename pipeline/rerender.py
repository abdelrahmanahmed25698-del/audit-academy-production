#!/usr/bin/env python3
"""Stream-copy re-render — Audit Dose rebrand (Decision 121).

Rebuilds ONLY the video track of an already-shipped video with the
current (rebranded) slide template, reusing the shipped audio
BIT-FOR-BIT (ffmpeg -c:a copy at extraction, -c copy at mux). No TTS,
no loudness chain, no audio processing of any kind: the shipped track
passed every audio gate when it was published, and a bit-identical
copy must pass them again — that identity is itself one of the gates
(audio streamhash of output == audio streamhash of source).

Slide timing is recovered from the shipped video itself: ffmpeg
scene-change detection finds the exact frame at which each slide
changed in the shipped build; the transition count is cross-checked
against the topic's state structure (topics/<NN>.json via
build_prod.load_topic: title + per-scene head/bullets + takeaway +
endcard), and the two construction anchors are verified (title state
= TITLE_HOLD+PREROLL = 72 frames; endcard state = END_HOLD = 90
frames). Each rebuilt slide is held for exactly its shipped frame
count, so the output duration matches the source by construction.

Everything visual is build_prod's own code, imported unmodified
(gen_slides + the same screenshot/concat/x264 settings as encode()).

Gates (all must pass; any failure exits 2 and publishes nothing):
  * duration: |output - source| <= 5 % (expected ~0 %)
  * build QA (applicable subset of build_prod.qa): clean decode,
    every slide transition visibly changes, no bottom-strip overflow
  * loudness: integrated -16 +/-1 LUFS and true peak <= -1.5 dBTP,
    measured on the output (same audio as the shipped file)
  * audio streamhash equality (bit-identity proof)
The independent HF-spike scan (audit/run_spike_scan.py) runs as a
separate workflow step on the published file, exactly as in
production.

Usage: python3 rerender.py <topic_num> <ar|en> [source_url]
Exit codes: 0 = all gates PASS; 2 = gate FAIL; 1 = infra error.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "build_prod", os.path.join(BASE, "build_prod.py"))
bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bp)

SITES = {"ar": "https://auditdose.pages.dev",
         "en": "https://auditdose-en.pages.dev"}
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")
FPS = 30
THRESHOLDS = [0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03,
              0.025, 0.02, 0.015, 0.012, 0.010, 0.008, 0.006, 0.005,
              0.004, 0.003]
MIN_STATE_FRAMES = 20
AGG_TOL = 0.05

NUM = LANG = KEY = None
RWORK = FINAL_MP4 = TMP_MP4 = None


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(" ".join(map(str, cmd)) + "\n" +
                           (r.stderr or r.stdout)[-1500:])
    return r


# -------------------------------------------------------------- source
def resolve_source_url(num, lang):
    """Build the live MP4 URL exactly as the site's assets/videos.js
    does: base '<site>/media/videos/' + encodeURI(file name), with
    the file name read from the live registry."""
    site = SITES[lang]
    req = urllib.request.Request(site + "/assets/videos.js",
                                 headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        js = r.read().decode("utf-8")
    m = re.search(r'"%d"\s*:\s*\{\s*"f"\s*:\s*"([^"]+)"' % num, js)
    if not m:
        raise RuntimeError(f"topic {num} not in live videos.js ({lang})")
    url = (site + "/media/videos/" + urllib.parse.quote(
        m.group(1), safe=";/?:@&=+$,-_.!~*'()#"))
    print(f"source: {url}", flush=True)
    return url


def download(url, path):
    """Download with Content-Length verification and retries. (A
    silently truncated MP4 still parses — its moov sits at the front
    with faststart — so the byte count MUST be checked explicitly.)
    A local path (B-27 pre-publish source) is copied instead."""
    if os.path.exists(url):
        shutil.copyfile(url, path)
        print(f"local source: {url} -> {path} "
              f"({os.path.getsize(path)} bytes)", flush=True)
        return
    last = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                expected = int(r.headers["Content-Length"])
                with open(path, "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
            got = os.path.getsize(path)
            if got != expected:
                raise RuntimeError(
                    f"truncated download: {got} of {expected} bytes")
            print(f"downloaded: {got} bytes (attempt {attempt})",
                  flush=True)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"download attempt {attempt} failed: {e}", flush=True)
            time.sleep(5 * attempt)
    raise RuntimeError(f"download failed after retries: {last}")


def probe(path):
    out = run(["ffprobe", "-v", "error", "-show_entries",
               "stream=codec_type,codec_name,width,height,"
               "r_frame_rate,nb_frames",
               "-show_entries", "format=duration",
               "-of", "json", path]).stdout
    return json.loads(out)


def audio_streamhash(path):
    r = run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0",
             "-c", "copy", "-f", "streamhash", "-hash", "sha256", "-"])
    m = re.search(r"SHA256=([0-9a-f]{64})", r.stdout)
    if not m:
        raise RuntimeError(f"no streamhash for {path}: {r.stdout[:200]}")
    return m.group(1)


# -------------------------------------------------------------- timing
def detect_transition_frames(path, expected):
    """Search scene thresholds high -> low; the first threshold whose
    transition count equals `expected` wins. Real slide cuts in these
    builds score ~0.015-0.08; encode/GOP noise scores <= ~0.002, so
    the separating band is wide."""
    tried = {}
    for th in THRESHOLDS:
        r = subprocess.run(
            ["ffmpeg", "-v", "info", "-i", path, "-vf",
             f"select='gt(scene,{th})',showinfo", "-f", "null", "-"],
            capture_output=True, text=True)
        times = [float(x) for x in
                 re.findall(r"pts_time:([0-9.]+)", r.stderr)]
        frames = sorted({int(round(t * FPS)) for t in times})
        tried[th] = len(frames)
        if len(frames) == expected:
            print(f"scene detection: threshold {th} -> {len(frames)} "
                  f"transitions (expected {expected})", flush=True)
            return th, frames
    raise RuntimeError(
        f"scene detection never matched {expected} transitions; "
        f"counts by threshold: {tried}")


def build_timing(states_meta, trans_frames, total_frames, seg_texts):
    bounds = [0] + list(trans_frames) + [total_frames]
    states, cum = [], 0
    for i, (sid, seg) in enumerate(states_meta):
        n = bounds[i + 1] - bounds[i]
        states.append({"state": sid, "seg": seg,
                       "start": round(bounds[i] / FPS, 3),
                       "end": round(bounds[i + 1] / FPS, 3),
                       "frames": n,
                       "frame_start_s": round(cum / FPS, 3),
                       "frame_end_s": round((cum + n) / FPS, 3)})
        cum += n
    segments = []
    for i in range(1, len(states) - 1):
        st = states[i]
        last = i == len(states) - 2
        dur = (st["end"] - st["start"]
               - (bp.END_PAUSE if last else bp.GAP))
        segments.append({
            "seg": st["seg"], "start": st["start"],
            "duration_s": round(max(dur, 0.1), 3),
            "text": (seg_texts[st["seg"] - 1]
                     if seg_texts and st["seg"] <= len(seg_texts)
                     else "")})
    return {"title_hold_s": bp.TITLE_HOLD, "preroll_s": bp.PREROLL,
            "gap_s": bp.GAP,
            "total_s": round(total_frames / FPS, 3),
            "total_frames": total_frames,
            "segments": segments, "states": states}


def apply_av_timing_override(timing, key):
    """AV-sync fix (owner order 10 Dec 2026 23:42): if
    pipeline/av_timing/<key>.json exists, its {"states": {sid: start_s}}
    map re-times those slide reveals to the ASR-aligned narration
    points instead of the shipped word-share apportioned times.
    Title/endcard anchors are never overridden; starts must stay
    strictly monotonic with >= MIN_STATE_FRAMES per state."""
    path = os.path.join(BASE, "av_timing", key + ".json")
    if not os.path.exists(path):
        return None
    spec = json.load(open(path, encoding="utf-8"))
    overrides = spec.get("states") or {}
    states = timing["states"]
    known = {s["state"] for s in states}
    bad = [k for k in overrides if k not in known
           or k in ("title", "endcard")]
    if bad:
        raise RuntimeError(f"av_timing override bad states: {bad}")
    for s in states:
        if s["state"] in overrides:
            s["shipped_start"] = s["start"]
            s["start"] = round(float(overrides[s["state"]]), 3)
    total = timing["total_s"]
    cum = 0
    for i, s in enumerate(states):
        s["end"] = (states[i + 1]["start"] if i + 1 < len(states)
                    else total)
        if s["end"] <= s["start"]:
            raise RuntimeError(
                f"av_timing override non-monotonic at {s['state']}: "
                f"{s['start']}..{s['end']}")
        s["frames"] = round((s["end"] - s["start"]) * FPS)
        if s["frames"] < MIN_STATE_FRAMES:
            raise RuntimeError(
                f"av_timing override state {s['state']} only "
                f"{s['frames']} frames (< {MIN_STATE_FRAMES})")
        s["frame_start_s"] = round(cum / FPS, 3)
        cum += s["frames"]
        s["frame_end_s"] = round(cum / FPS, 3)
    timing["total_frames"] = cum
    print(f"av_timing override applied for {key}: "
          f"{sorted(overrides)} (note: {spec.get('note', '')})",
          flush=True)
    return {"file": "pipeline/av_timing/" + key + ".json",
            "states": overrides, "note": spec.get("note", "")}


# -------------------------------------------------------------- encode
def encode_video_only(timing):
    """Same screenshots + concat + x264 settings as build_prod.encode,
    but video-only: the audio is the shipped track, muxed afterwards
    with -c copy."""
    chrome = os.path.expanduser(
        "~/.cache/ms-playwright/chromium_headless_shell-1255/"
        "chrome-headless-shell-linux64/chrome-headless-shell")
    frames_dir = os.path.join(RWORK, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    total = timing["total_s"]
    for st in timing["states"]:
        out = os.path.join(frames_dir, st["state"] + ".png")
        url = (f"file://{RWORK}/slides.html?s={st['state']}"
               f"&end={st['end']}&total={total}")
        run([chrome, "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
             "--force-device-scale-factor=1", "--window-size=1920,1080",
             "--virtual-time-budget=3000", f"--screenshot={out}", url])
    print("frames rendered:", len(timing["states"]), flush=True)
    # same 10fps veryfast+stillimage encode as build_prod (10 Dec accel)
    inputs, filters, labels = [], [], []
    cum30 = prev10 = 0
    for i, st in enumerate(timing["states"]):
        cum30 += st["frames"]
        end10 = round(cum30 / 3)
        frames10 = max(1, end10 - prev10)
        prev10 = end10
        inputs += ["-loop", "1", "-framerate", "10", "-i",
                   os.path.join(frames_dir, st["state"] + ".png")]
        filters.append(f"[{i}:v]scale=1920:1080,setsar=1,"
                       f"trim=end_frame={frames10},"
                       f"setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
    filters.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0[outv]")
    out = os.path.join(RWORK, "video_only.mp4")
    run(["ffmpeg", "-y", "-v", "error"] + inputs +
        ["-filter_complex", ";".join(filters), "-map", "[outv]",
         "-c:v", "libx264", "-crf", bp.ENCODE_CRF,
         "-preset", bp.ENCODE_PRESET,
         "-tune", "stillimage",
         "-pix_fmt", "yuv420p", out])
    print("video track encoded:", out, os.path.getsize(out), "bytes",
          flush=True)
    return out


# ------------------------------------------------------------------ QA
def qa_rerender(path, timing):
    """Applicable subset of build_prod.qa() for a stream-copy
    re-render: clean decode, every slide transition visibly changes,
    no bottom-strip overflow, loudness/true-peak on the output."""
    qa_dir = os.path.join(RWORK, "qa")
    os.makedirs(qa_dir, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path,
                        "-f", "null", "-"], capture_output=True, text=True)
    decode_err = r.stderr.strip()
    print("decode errors:", decode_err[:300] if decode_err else "NONE",
          flush=True)
    dur = bp.duration(path)
    print("duration:", dur, flush=True)

    prev, states_changed = None, 0
    worst = {}
    for st in timing["states"]:
        mid = (st["frame_start_s"] + st["frame_end_s"]) / 2
        cur = os.path.join(qa_dir, f"mid_{st['state']}.png")
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{mid:.3f}", "-i",
             path, "-frames:v", "1", cur])
        if prev:
            r2 = subprocess.run(
                ["ffmpeg", "-v", "info", "-i", prev, "-i", cur,
                 "-filter_complex", "psnr", "-f", "null", "-"],
                capture_output=True, text=True)
            m = re.search(r"average:([0-9.]+|inf)", r2.stderr)
            val = m.group(1) if m else "?"
            if val != "inf" and val != "?" and float(val) < 60:
                states_changed += 1
        prev = cur
        r3 = subprocess.run(
            ["ffmpeg", "-v", "info", "-i", cur, "-vf",
             "crop=1920:26:0:1044,format=gray,signalstats,metadata=print",
             "-f", "null", "-"], capture_output=True, text=True)
        ymax = re.findall(r"lavfi\.signalstats\.YMAX=(\d+)", r3.stderr)
        worst[st["state"]] = int(ymax[-1]) if ymax else -1
    overflow = {k: v for k, v in worst.items() if v > 90}
    print(f"state-change check: {states_changed}/"
          f"{len(timing['states']) - 1} transitions changed; "
          f"bottom-strip YMAX worst: {max(worst.values())}, "
          f"overflow suspects: {overflow or 'none'}", flush=True)

    r = subprocess.run(["ffmpeg", "-v", "info", "-i", path, "-af",
                        "loudnorm=print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.search(r"\{\s*\"input_i\".*?\}", r.stderr, re.S)
    loud = json.loads(m.group(0)) if m else {}
    print(f"loudness: integrated {loud.get('input_i')} LUFS, "
          f"true peak {loud.get('input_tp')} dBTP", flush=True)

    enc_std = bp.encode_standard_check(path)
    passed = (enc_std["ok"] and not decode_err and not overflow
              and states_changed == len(timing["states"]) - 1
              and -17.0 <= float(loud.get("input_i", -99)) <= -15.0
              and float(loud.get("input_tp", 99)) <= -1.5)
    summary = {"mp4": path, "size": os.path.getsize(path),
               "duration_s": round(dur, 2),
               "decode_errors": decode_err[:300],
               "loudness": loud, "overflow": overflow,
               "states_changed": states_changed,
               "encode_standard": enc_std, "qa_pass": bool(passed)}
    json.dump(summary, open(os.path.join(RWORK, "qa_summary.json"), "w"),
              ensure_ascii=False, indent=1)
    print("QA:", "PASS" if passed else "FAIL", flush=True)
    return summary


# ----------------------------------------------------------------- main
def rerender(num, lang, url_arg):
    global NUM, LANG, KEY, RWORK, FINAL_MP4, TMP_MP4
    NUM, LANG = num, lang
    KEY = f"{num:02d}-{lang}"
    expected_segs = bp.load_topic(num, lang)
    RWORK = os.path.join(BASE, "work-rerender", KEY)
    os.makedirs(RWORK, exist_ok=True)
    out_dir = os.path.join(BASE, "out")
    os.makedirs(out_dir, exist_ok=True)
    FINAL_MP4 = os.path.join(out_dir, KEY + ".mp4")
    TMP_MP4 = os.path.join(RWORK, ".mux_tmp.mp4")
    bp.WORK = RWORK
    bp.OUT_MP4 = TMP_MP4

    url = url_arg or resolve_source_url(num, lang)
    src = os.path.join(RWORK, "source.mp4")
    download(url, src)
    info = probe(src)
    vstream = next(s for s in info["streams"]
                   if s["codec_type"] == "video")
    num_, den = vstream["r_frame_rate"].split("/")
    fps = int(num_) / int(den)
    # shipped builds are 30fps (pre-10-Dec) or 10fps (encode accel);
    # the internal timing map stays at FPS=30 either way
    assert fps in (10.0, 30.0), f"source fps {fps} not in (10, 30)"
    assert (vstream["width"], vstream["height"]) == (1920, 1080), \
        f"source is {vstream['width']}x{vstream['height']}, expected 1080p"
    src_duration = float(info["format"]["duration"])
    total_frames = int(round(src_duration * FPS))
    print(f"source: {src_duration:.3f}s, {total_frames} frames @ {FPS}fps",
          flush=True)

    # --- audio: extract bit-for-bit; hash of the source track ---
    audio = os.path.join(RWORK, "audio.m4a")
    run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vn",
         "-c:a", "copy", audio])
    src_hash = audio_streamhash(src)
    print(f"source audio streamhash: {src_hash}", flush=True)

    # --- timing recovered from the shipped video track ---
    states_meta = bp.STATE_SEGS
    th, trans = detect_transition_frames(src, len(states_meta) - 1)
    seg_texts = []
    try:
        seg_texts = bp.parse_segments()
        assert len(seg_texts) == expected_segs
    except Exception as e:  # noqa: BLE001 — texts are report-only
        print("segment texts unavailable (report only):", e, flush=True)
        seg_texts = []
    timing = build_timing(states_meta, trans, total_frames, seg_texts)
    av_override = apply_av_timing_override(timing, KEY)
    json.dump(timing, open(os.path.join(RWORK, "timing.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)

    # construction anchors + sanity (a false timing recovery must
    # never reach the encoder)
    anchors = {
        "title_frames": timing["states"][0]["frames"],
        "title_expected": round((bp.TITLE_HOLD + bp.PREROLL) * FPS),
        "endcard_frames": timing["states"][-1]["frames"],
        "endcard_expected": round(bp.END_HOLD * FPS),
        "min_state_frames": min(s["frames"] for s in timing["states"]),
    }
    problems = []
    if abs(anchors["title_frames"] - anchors["title_expected"]) > 4:
        problems.append(f"title anchor: {anchors['title_frames']} frames "
                        f"!= {anchors['title_expected']} expected")
    if abs(anchors["endcard_frames"] - anchors["endcard_expected"]) > 4:
        problems.append(f"endcard anchor: {anchors['endcard_frames']} "
                        f"frames != {anchors['endcard_expected']} expected")
    if anchors["min_state_frames"] < MIN_STATE_FRAMES:
        problems.append(f"a state is only {anchors['min_state_frames']} "
                        f"frames (< {MIN_STATE_FRAMES})")
    if problems:
        json.dump({"mode": "rerender-stream-copy", "key": KEY,
                   "gate_pass": False, "anchors": anchors,
                   "error": "; ".join(problems)},
                  open(os.path.join(RWORK, "rerender_summary.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
        print("RERENDER_FAIL: timing anchors: " + "; ".join(problems),
              flush=True)
        return 2
    print(f"timing anchors OK: {anchors}", flush=True)

    # --- rebuild slides with the current template, encode video ---
    bp.gen_slides()
    video_only = encode_video_only(timing)
    run(["ffmpeg", "-y", "-v", "error", "-i", video_only, "-i", audio,
         "-c", "copy", "-movflags", "+faststart", TMP_MP4])
    print("muxed:", TMP_MP4, os.path.getsize(TMP_MP4), "bytes", flush=True)

    # --- gates ---
    out_duration = bp.duration(TMP_MP4)
    dev = out_duration / src_duration - 1.0
    dur_ok = abs(dev) <= AGG_TOL
    gate_summary = {"gate_type": "rerender-vs-shipped",
                    "tolerance_pct": AGG_TOL * 100,
                    "source_duration_s": round(src_duration, 3),
                    "output_duration_s": round(out_duration, 3),
                    "deviation_pct": round(dev * 100, 3),
                    "scene_threshold": th,
                    "transition_frames": trans,
                    "pass": dur_ok}
    json.dump(gate_summary, open(os.path.join(
        RWORK, "duration_gate.json"), "w", encoding="utf-8"),
        ensure_ascii=False, indent=1)
    print(f"duration gate: {out_duration:.3f}s vs source "
          f"{src_duration:.3f}s -> {dev * 100:+.2f}% "
          f"({'PASS' if dur_ok else 'FAIL'}; tol +-{AGG_TOL * 100:.0f}%)",
          flush=True)

    summary = qa_rerender(TMP_MP4, timing)
    out_hash = audio_streamhash(TMP_MP4)
    hash_ok = out_hash == src_hash
    print(f"audio streamhash: source {src_hash[:16]}... output "
          f"{out_hash[:16]}... -> {'MATCH' if hash_ok else 'MISMATCH'}",
          flush=True)

    gate_pass = bool(dur_ok and summary["qa_pass"] and hash_ok)
    report = {"mode": "rerender-stream-copy", "key": KEY,
              "source_url": url,
              "source_duration_s": round(src_duration, 3),
              "output_duration_s": round(out_duration, 3),
              "duration_deviation_pct": round(dev * 100, 3),
              "scene_threshold": th, "transition_frames": trans,
              "av_timing_override": av_override,
              "anchors": anchors,
              "loudness": summary["loudness"],
              "streamhash_source": src_hash,
              "streamhash_output": out_hash,
              "streamhash_match": hash_ok,
              "qa_pass": summary["qa_pass"],
              "gate_pass": gate_pass,
              "final_mp4": FINAL_MP4 if gate_pass else None}
    json.dump(report, open(os.path.join(RWORK, "rerender_summary.json"),
                           "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    if gate_pass:
        os.replace(TMP_MP4, FINAL_MP4)
        print("published:", FINAL_MP4, os.path.getsize(FINAL_MP4),
              "bytes", flush=True)
        return 0
    print("GATE_FAIL — temp MP4 left in work dir, nothing published",
          flush=True)
    return 2


if __name__ == "__main__":
    try:
        rc = rerender(int(sys.argv[1]), sys.argv[2],
                      sys.argv[3] if len(sys.argv) > 3 else None)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        sys.exit(1)
    print("DONE rerender rc=", rc, flush=True)
    sys.exit(rc)
