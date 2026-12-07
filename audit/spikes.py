#!/usr/bin/env python3
"""Refined spike scan: sub-4ms broadband HF spikes (the artefact signature),
as distinct from fricatives (30-150 ms). Applied to final MP4s + pipeline stages."""
import subprocess, os, json
import numpy as np
from scipy import signal as sig
from scipy.io import wavfile

BASE = os.path.expanduser("~/workspace/academy-site/ai-marathon-2026-12-02/regen-production")
OUT = "/tmp/noise_audit/results"

def decode(path, sr=48000):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1",
                          "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)

def load_wav(p):
    sr, data = wavfile.read(p)
    if data.ndim > 1: data = data[:, 0]
    if data.dtype == np.int16: x = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32: x = data.astype(np.float64) / 2147483648.0
    else: x = data.astype(np.float64)
    return x, sr

def speech_regions_fast(x, sr):
    win = int(0.01 * sr)
    n = len(x) // win
    fr = x[:n * win].reshape(n, win)
    r = np.sqrt(np.mean(fr * fr, axis=1))
    on = (20 * np.log10(r + 1e-12)) > -48.0
    idx = np.where(on)[0]
    if len(idx) == 0: return []
    regions = []; s = idx[0]; p = idx[0]
    for i in idx[1:]:
        if (i - p) * 0.01 > 0.25:
            regions.append((s * 0.01, (p + 1) * 0.01)); s = i
        p = i
    regions.append((s * 0.01, (p + 1) * 0.01))
    return [(a, b) for a, b in regions if b - a >= 0.3]

def spike_scan(x, sr, timing_starts=None):
    sos = sig.butter(4, 3000, "hp", fs=sr, output="sos")
    hp = sig.sosfilt(sos, x)
    binw = max(1, int(0.0005 * sr))  # 0.5 ms bins
    n = len(hp) // binw
    env = np.max(np.abs(hp[:n * binw].reshape(n, binw)), axis=1)
    k = 1001 if n >= 1001 else (n // 2 * 2 - 1)
    med = np.maximum(sig.medfilt(env, kernel_size=max(k, 1)), 1e-5)
    excess = 20 * np.log10(env / med + 1e-12)
    cand = np.where((env >= 0.12) & (excess >= 12))[0]
    spikes = []
    used = np.zeros(n, dtype=bool)
    for i in cand:
        if used[i]: continue
        # local peak in +-2 bins
        lo, hi = max(0, i - 2), min(n, i + 3)
        if env[i] < env[lo:hi].max(): continue
        pk = env[i]
        # FWHM walk
        l = i
        while l > 0 and env[l] > pk / 2: l -= 1
        rgt = i
        while rgt < n - 1 and env[rgt] > pk / 2: rgt += 1
        fwhm_ms = (rgt - l) * 0.5
        if fwhm_ms <= 4.0:
            spikes.append(dict(t=round((i + 0.5) * 0.0005 * (binw / (0.0005 * sr)), 3),
                               t_s=round(i * binw / sr, 3), peak=round(float(pk), 4),
                               fwhm_ms=round(float(fwhm_ms), 2),
                               excess_db=round(float(excess[i]), 1)))
            used[max(0, i - 50):i + 50] = True  # merge within 25 ms
    regions = speech_regions_fast(x, sr)
    onsets = [a for a, b in regions]; offsets = [b for a, b in regions]
    for s in spikes:
        t = s["t_s"]
        d_on = min([abs(t - o) for o in onsets], default=999)
        d_off = min([abs(t - o) for o in offsets], default=999)
        if d_on <= 0.12: pos = "AT_ONSET(join)"
        elif d_off <= 0.12: pos = "AT_OFFSET(seg-end)"
        elif any(a <= t <= b for a, b in regions): pos = "INSIDE_SEGMENT"
        else: pos = "IN_SILENCE(gap/title/end)"
        s["pos"] = pos; s["d_onset"] = round(float(d_on), 2); s["d_offset"] = round(float(d_off), 2)
        if timing_starts:
            s["d_timing_start"] = round(float(min(abs(t - ts) for ts in timing_starts)), 2)
        s.pop("t", None)
    return spikes

def run_file(path, label, timing_path=None):
    x = decode(path)
    starts = None
    if timing_path and os.path.exists(timing_path):
        starts = [s["start"] for s in json.load(open(timing_path))["segments"]]
    sp = spike_scan(x, 48000, starts)
    from collections import Counter
    c = Counter(s["pos"] for s in sp)
    res = dict(label=label, n_spikes=len(sp), by_pos=dict(c), spikes=sp)
    with open(os.path.join(OUT, "spikes_" + label + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"{label}: spikes={len(sp)} pos={dict(c)}")
    return res

if __name__ == "__main__":
    targets = [("01-ar.mp4.defective", "01-ar_ORIGINAL", "01-ar"), ("01-en.mp4", "01-en", "01-en"),
               ("02-ar.mp4", "02-ar", "02-ar"), ("02-en.mp4", "02-en", "02-en"),
               ("03-ar.mp4", "03-ar", "03-ar"), ("04-ar.mp4", "04-ar", "04-ar"),
               ("04-en.mp4", "04-en", "04-en"), ("05-ar.mp4", "05-ar", "05-ar"),
               ("05-en.mp4", "05-en", "05-en"), ("06-ar.mp4", "06-ar", "06-ar"),
               ("33-ar.mp4", "33-ar", "33-ar")]
    import sys
    skip = set(sys.argv[1:])
    for fname, label, vid in targets:
        if label in skip: continue
        try:
            run_file(os.path.join(BASE, "out", fname), label,
                     os.path.join(BASE, "work", vid, "timing.json"))
        except Exception as e:
            print(f"{label}: ERROR {e}", flush=True)
    # pipeline stages (48k WAVs)
    for vid, stage in [("02-ar", "narration_raw.wav"), ("02-ar", "narration_norm.wav"),
                       ("33-ar", "narration_raw.wav"), ("33-ar", "narration_norm.wav"),
                       ("04-en", "narration_raw.wav"), ("04-en", "narration_norm.wav")]:
        try:
            x, sr = load_wav(os.path.join(BASE, "work", vid, stage))
            sp = spike_scan(x, sr)
            from collections import Counter
            print(f"{vid}/{stage}: spikes={len(sp)} pos={dict(Counter(s['pos'] for s in sp))}", flush=True)
            with open(os.path.join(OUT, f"spikes_{vid}_{stage}.json"), "w") as f:
                json.dump(dict(label=f"{vid}/{stage}", n_spikes=len(sp), spikes=sp), f, indent=1)
        except Exception as e:
            print(f"{vid}/{stage}: ERROR {e}", flush=True)
    # raw TTS segments at native 24k
    for vid, seg in [("04-ar", "seg01.wav"), ("04-ar", "seg05.wav"), ("33-ar", "seg01.wav"), ("02-en", "seg01.wav")]:
        try:
            x, sr = load_wav(os.path.join(BASE, "work", vid, seg))
            sp = spike_scan(x, sr)
            print(f"RAW {vid}/{seg} (sr={sr}, dur={len(x)/sr:.1f}s): spikes={len(sp)}", flush=True)
            with open(os.path.join(OUT, f"spikes_raw_{vid}_{seg}.json"), "w") as f:
                json.dump(dict(label=f"raw {vid}/{seg}", n_spikes=len(sp), spikes=sp), f, indent=1)
        except Exception as e:
            print(f"RAW {vid}/{seg}: ERROR {e}", flush=True)
