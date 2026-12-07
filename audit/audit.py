#!/usr/bin/env python3
"""Independent audio defect audit (Line 2). Read-only on production files.
Detectors (independent of production QA):
  JUMP  - sample-to-sample discontinuity |x[n]-x[n-1]| outliers (raw + local-adaptive)
  HFTR  - high-pass (>3kHz) transient peaks far above local HP median
  DROP  - near-digital-silence runs inside speech regions (dropouts)
  STEP  - abrupt RMS level steps inside speech regions
Events merged across detectors within 80 ms. Position classified against
empirical speech onsets/offsets (energy-gated) and timing.json boundaries.
"""
import json, subprocess, sys, os
import numpy as np
from scipy import signal as sig

SR = 48000
OUT = "/tmp/noise_audit/results"
os.makedirs(OUT, exist_ok=True)

def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)

def frame_rms(x, win, hop):
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx]
    return np.sqrt(np.mean(fr * fr, axis=1))

def speech_regions(x):
    """Energy gate: 10 ms frames; speech if RMS > -48 dBFS. Returns list of (start_s, end_s)."""
    win, hop = 480, 480
    r = frame_rms(x, win, hop)
    db = 20 * np.log10(r + 1e-12)
    on = db > -48.0
    # fill gaps < 0.25 s, drop regions < 0.3 s
    idx = np.where(on)[0]
    if len(idx) == 0:
        return []
    regions = []
    s = idx[0]; p = idx[0]
    for i in idx[1:]:
        if (i - p) * 0.01 > 0.25:
            regions.append((s * 0.01, (p + 1) * 0.01)); s = i
        p = i
    regions.append((s * 0.01, (p + 1) * 0.01))
    return [(a, b) for a, b in regions if b - a >= 0.3]

def in_speech(t, regions, pad=0.0):
    for a, b in regions:
        if a - pad <= t <= b + pad:
            return True
    return False

def analyse(path, label, timing_path=None):
    x = decode(path)
    dur = len(x) / SR
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms_all = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    regions = speech_regions(x)
    onsets = [a for a, b in regions]
    offsets = [b for a, b in regions]

    events = []  # dicts: t, kind(detector), peak, jump, width_ms

    # ---- JUMP detector ----
    d = np.abs(np.diff(x))
    # local p99.9 of d in 2 s blocks
    blk = 2 * SR
    nb = int(np.ceil(len(d) / blk))
    pad = nb * blk - len(d)
    dm = np.concatenate([d, np.zeros(pad)]).reshape(nb, blk)
    p999 = np.percentile(dm, 99.9, axis=1)
    thr_local = np.repeat(p999, blk)[:len(d)]
    thr = np.maximum(0.18, 5.0 * thr_local)
    jidx = np.where(d > thr)[0]
    for i in jidx:
        events.append(dict(t=(i + 1) / SR, det="JUMP", jump=float(d[i]),
                           peak=float(abs(x[i + 1])), width_ms=0.02))
    top_jumps = np.argsort(d)[-15:][::-1]
    top_jumps = [dict(t=float((i + 1) / SR), jump=float(d[i])) for i in top_jumps]

    # ---- HF transient detector ----
    sos = sig.butter(4, 3000, "hp", fs=SR, output="sos")
    hp = sig.sosfiltfilt(sos, x)
    win = 96  # 2 ms
    n = len(hp) // win
    hpw = np.max(np.abs(hp[:n * win].reshape(n, win)), axis=1)
    # local median over +-0.5 s (250 windows)
    med = sig.medfilt(hpw, kernel_size=501)
    med = np.maximum(med, 1e-5)
    ratio_db = 20 * np.log10(hpw / med + 1e-12)
    hidx = np.where((ratio_db > 14) & (hpw > 0.05))[0]
    for i in hidx:
        events.append(dict(t=(i * win + win / 2) / SR, det="HFTR",
                           jump=None, peak=float(hpw[i]), width_ms=2.0,
                           hf_excess_db=float(ratio_db[i])))

    # ---- DROP detector: near-zero runs inside speech ----
    quiet = (np.abs(x) < 1e-4).astype(np.int8)
    # find runs >= 30 ms
    dq = np.diff(np.concatenate([[0], quiet, [0]]))
    starts = np.where(dq == 1)[0]; ends = np.where(dq == -1)[0]
    for s, e in zip(starts, ends):
        if (e - s) / SR >= 0.03:
            t0, t1 = s / SR, e / SR
            mid = (t0 + t1) / 2
            if in_speech(mid, regions, pad=-0.05) or any(a + 0.1 < mid < b - 0.1 for a, b in regions):
                events.append(dict(t=mid, det="DROP", jump=None, peak=0.0,
                                   width_ms=(t1 - t0) * 1000))

    # ---- STEP detector: 100 ms RMS steps inside speech ----
    win2, hop2 = 4800, 4800
    r2 = frame_rms(x, win2, hop2)
    db2 = 20 * np.log10(r2 + 1e-12)
    for i in range(1, len(db2)):
        t = i * 0.1
        if abs(db2[i] - db2[i - 1]) > 8 and in_speech(t, regions, pad=-0.1):
            events.append(dict(t=t, det="STEP", jump=None,
                               peak=float(r2[i]), width_ms=100.0,
                               step_db=float(db2[i] - db2[i - 1])))

    # ---- merge events within 80 ms ----
    events.sort(key=lambda e: e["t"])
    merged = []
    for e in events:
        if merged and e["t"] - merged[-1]["t_last"] <= 0.08:
            m = merged[-1]
            m["t_last"] = e["t"]
            m["dets"] = sorted(set(m["dets"] + [e["det"]]))
            m["peak"] = max(m["peak"], e["peak"] or 0.0)
            if e.get("jump") is not None:
                m["jump"] = max(m["jump"] or 0.0, e["jump"])
            m["width_ms"] = max(m["width_ms"], e["width_ms"])
            for k in ("hf_excess_db", "step_db"):
                if k in e: m[k] = e[k]
        else:
            m = dict(e); m["t_last"] = e["t"]; m["dets"] = [e["det"]]
            m.pop("det", None); merged.append(m)

    # ---- classify merged events ----
    def local_speech_rms(t):
        a = int(max(0, (t - 0.5) * SR)); b = int(min(len(x), (t + 0.5) * SR))
        seg = x[a:b]
        if len(seg) == 0: return 1e-6
        return float(np.sqrt(np.mean(seg * seg))) + 1e-9

    out_events = []
    for m in merged:
        t = (m["t"] + m["t_last"]) / 2
        # distances to empirical joins
        d_on = min([abs(t - o) for o in onsets], default=999)
        d_off = min([abs(t - o) for o in offsets], default=999)
        nearest_on = min(onsets, key=lambda o: abs(t - o)) if onsets else None
        # position class: onset join = speech start (segment start, incl. seg1 after title)
        if d_on <= 0.12:
            pos = "AT_ONSET(join)"
        elif d_off <= 0.12:
            pos = "AT_OFFSET(seg-end)"
        elif in_speech(t, regions):
            pos = "INSIDE_SEGMENT"
        else:
            pos = "IN_SILENCE(gap/title/end)"
        # type guess
        dets = m["dets"]
        if "DROP" in dets:
            typ = "dropout"
        elif "JUMP" in dets and m["width_ms"] <= 2.5:
            typ = "click/pop"
        elif "HFTR" in dets:
            typ = "hf-burst"
        elif "STEP" in dets:
            typ = "level-jump"
        else:
            typ = "transient"
        lr = local_speech_rms(t)
        sev = 20 * np.log10((m["peak"] + 1e-9) / lr) if m["peak"] else None
        out_events.append(dict(
            t=round(float(t), 2), type=typ, dets=dets,
            peak=round(float(m["peak"]), 4),
            jump=(round(float(m["jump"]), 4) if m.get("jump") is not None else None),
            width_ms=round(float(m["width_ms"]), 1),
            sev_db_vs_local=(round(float(sev), 1) if sev is not None else None),
            pos=pos, d_onset=round(float(d_on), 2), d_offset=round(float(d_off), 2),
            seg_onset_ref=(round(float(nearest_on), 2) if nearest_on is not None else None)))

    # timing.json cross-ref (informational)
    timing_info = None
    if timing_path and os.path.exists(timing_path):
        tj = json.load(open(timing_path))
        timing_info = dict(n_segments=len(tj.get("segments", [])),
                           first_start=tj["segments"][0]["start"] if tj.get("segments") else None,
                           total_s=tj.get("total_s"), narration_end_s=tj.get("narration_end_s"))

    summary = dict(
        label=label, file=path, duration_s=round(dur, 2),
        peak_fs=round(peak, 4), rms_dbfs=round(20 * np.log10(rms_all + 1e-12), 2),
        n_speech_regions=len(regions), n_events=len(out_events),
        by_type={}, by_pos={}, timing=timing_info,
        top_jumps=top_jumps, events=out_events)
    for e in out_events:
        summary["by_type"][e["type"]] = summary["by_type"].get(e["type"], 0) + 1
        summary["by_pos"][e["pos"]] = summary["by_pos"].get(e["pos"], 0) + 1
    with open(os.path.join(OUT, label + ".json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(f"{label}: dur={dur:.1f}s events={len(out_events)} "
          f"types={summary['by_type']} pos={summary['by_pos']}")
    return summary

if __name__ == "__main__":
    base = os.path.expanduser("~/workspace/academy-site/ai-marathon-2026-12-02/regen-production")
    targets = [
        ("01-ar.mp4.defective", "01-ar_ORIGINAL", "01-ar"),
        ("01-en.mp4", "01-en", "01-en"), ("02-ar.mp4", "02-ar", "02-ar"),
        ("02-en.mp4", "02-en", "02-en"), ("03-ar.mp4", "03-ar", "03-ar"),
        ("04-ar.mp4", "04-ar", "04-ar"), ("04-en.mp4", "04-en", "04-en"),
        ("05-ar.mp4", "05-ar", "05-ar"), ("05-en.mp4", "05-en", "05-en"),
        ("06-ar.mp4", "06-ar", "06-ar"), ("33-ar.mp4", "33-ar", "33-ar"),
    ]
    for fname, label, vid in targets:
        analyse(os.path.join(base, "out", fname), label,
                os.path.join(base, "work", vid, "timing.json"))
