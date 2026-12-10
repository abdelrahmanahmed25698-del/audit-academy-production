#!/usr/bin/env python3
"""AV-sync ASR alignment for one live video (CI).
Usage: python3 av_asr.py <NN-ar|NN-en>
Downloads the LIVE mp4 (registry in assets/videos.js), extracts 16kHz
mono wav, runs faster-whisper small with word timestamps, and aligns
the script segments to actual narration start times by sequence
alignment. Outputs pipeline/av_work/<key>/{asr,seg_starts}.json."""
import difflib, json, os, re, subprocess, sys, urllib.parse, urllib.request, wave

import numpy as np
from faster_whisper import WhisperModel

BASE = os.path.dirname(os.path.abspath(__file__))
SITES = {"ar": "https://auditdose.pages.dev",
         "en": "https://auditdose-en.pages.dev"}
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


def norm(w):
    w = re.sub(r"[^\w\u0600-\u06FF]", "", w.lower())
    w = re.sub(r"[\u064b-\u0652\u0640]", "", w)
    return w.translate(str.maketrans("إأآةىؤئ", "اااهيوي"))


def main(key):
    num, lang = int(key.split("-")[0]), key.split("-")[1]
    work = os.path.join(BASE, "av_work", key)
    os.makedirs(work, exist_ok=True)
    site = SITES[lang]
    req = urllib.request.Request(site + "/assets/videos.js",
                                 headers={"User-Agent": UA})
    js = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
    m = re.search(r'"%d"\s*:\s*\{\s*"f"\s*:\s*"([^"]+)"' % num, js)
    assert m, f"topic {num} not in live videos.js ({lang})"
    fname = m.group(1)
    open(os.path.join(work, "live_file.txt"), "w").write(fname + "\n")
    url = site + "/media/videos/" + urllib.parse.quote(
        fname, safe=";/?:@&=+$,-_.!~*'()#")
    print("source:", url, flush=True)
    mp4 = os.path.join(work, "live.mp4")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r, open(mp4, "wb") as f:
        expected = int(r.headers["Content-Length"])
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    assert os.path.getsize(mp4) == expected, "truncated download"
    wav = os.path.join(work, "live.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vn",
                    "-ar", "16000", "-ac", "1", wav], check=True)
    # visual-state change times from the live mp4
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", mp4, "-vf",
                        "select='gt(scene,0.01)',showinfo",
                        "-f", "null", "-"], capture_output=True, text=True)
    changes = sorted({round(float(x), 2) for x in
                      re.findall(r"pts_time:([0-9.]+)", r.stderr)})
    print("visual changes:", changes, flush=True)

    with wave.open(wav) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()),
                              dtype=np.int16).astype(np.float32) / 32768.0
    model = WhisperModel("small", device="cpu", compute_type="int8",
                         cpu_threads=4)
    segments, info = model.transcribe(audio, language=lang,
                                      word_timestamps=True, beam_size=1,
                                      vad_filter=False)
    words, segs = [], []
    for s in segments:
        segs.append({"start": round(s.start, 3), "end": round(s.end, 3),
                     "text": s.text.strip()})
        for w in (s.words or []):
            words.append({"start": round(w.start, 3),
                          "end": round(w.end, 3), "word": w.word.strip(),
                          "prob": round(w.probability, 3)})
    json.dump({"model": "small", "lang": lang, "key": key,
               "live_file": fname, "duration": info.duration,
               "visual_changes": changes,
               "segments": segs, "words": words},
              open(os.path.join(work, "asr.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"{len(segs)} asr-segments, {len(words)} words", flush=True)

    topic = json.load(open(os.path.join(BASE, "topics", f"{num:02d}.json"),
                           encoding="utf-8"))
    script = os.path.join(BASE, "scripts",
                          f"{num:02d}-{topic['slug']}.{lang}.txt")
    txt = open(script, encoding="utf-8").read()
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
    print(f"matched {len(match_time)}/{len(script_words)} script words",
          flush=True)
    out = []
    for i, s in enumerate(script_segs, 1):
        idx = [k for k in range(len(script_words)) if seg_of[k] == i]
        times = [(k, match_time[k]) for k in idx if k in match_time]
        start = None
        if times:
            k, t = times[0]
            pos = idx.index(k)
            start = round(t - pos * 0.45, 2) if pos else round(t, 2)
        out.append({"seg": i, "start_est": start,
                    "matched": len(times), "words": len(idx),
                    "text": s[:80]})
        print(f"seg{i:02d} start~{start} matched {len(times)}/{len(idx)}")
    json.dump(out, open(os.path.join(work, "seg_starts.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
