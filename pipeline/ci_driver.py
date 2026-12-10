#!/usr/bin/env python3
"""Protocol v2 CI driver — OpenRouter single-source production.

GitHub Actions twin of openrouter_run/v2_driver.py (the local driver
that produced the fleet's OpenRouter PASS videos). Same protocol,
same gates; the only differences are the ones CI forces:

  * the transport is pipeline/synth_openrouter_ci.py, reading the
    key from the OPENROUTER_API_KEY environment variable (GitHub
    secret) instead of the Secure Vault surrogate;
  * there is no keyinfo in CI, so the per-video $0.15 draw-cost cap
    is enforced by DRAW COUNT: at most 11 draws per video in total
    (3 chunks x 3 draws + 2 redraw draws — the protocol's own worst
    case). Every draw is logged to stdout and to
    work-scene/<key>/ci_draws.json.

Protocol v2 chunk selection (owner-approved):
  * per chunk: up to 3 draws via the OpenRouter transport (unpinned
    routing), any draw deviating > +-20% vs implied duration (chunk
    words x per-model rate from model_rates.json) is discarded; keep
    the smallest |dev|; stop drawing once a kept draw is <= +-8%.
  * kept draws are placed into work-scene/<key>/ as chunkNN.wav with
    builder-format tts_log.json records (model
    gemini-3.8-flash-tts), then build_scene.py runs on the cache
    with TTS_BIN=pipeline/synth_openrouter_ci.py and the model chain
    collapsed to gemini-3.8-flash-tts only (TTS_SKIP_MODELS), so any
    builder-side fallback synthesis stays on the same single source.
  * full gate stack on the finished MP4: duration aggregate +-5%
    and per-chunk tripwire +-20% (inside build_scene), production QA
    (inside build_scene / build_prod), A7 loudness -16 +-1 LUFS,
    independent HF-spike scan = 0 (audit/run_spike_scan.py).
  * if the aggregate duration gate fails: re-draw ONLY the worst
    chunk (<= 2 extra draws, same selection rule, and only when the
    new best draw actually improves on the incumbent), rebuild once;
    otherwise the video is abandoned (returned to the free-fleet
    queue) — no third attempt.

Deviation for draw ranking uses a speech-duration estimate that
replicates the builder's own trim (ffmpeg silenceremove at -42 dB on
both ends, as in build_prod.condition_segment); the builder's
conditioned measurement remains authoritative for the gates.

Usage:
  ci_driver.py <num> <lang>     full Protocol v2 for one video

Result JSON: work-scene/<key>/ci_result.json
Exit codes: 0 = all gates PASS; 2 = gate fail / abandoned;
            1 = infrastructure error (incl. missing API key).
"""
import importlib.util
import json
import os
import subprocess
import sys
import time

PIPE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(PIPE)                      # repo root
SYNTH = os.path.join(PIPE, "synth_openrouter_ci.py")
MODEL = "gemini-3.8-flash-tts"
VOICE = "Fenrir"
SKIP_MODELS = ("gemini-3.8-flash-lite-tts,gemini-3.1-flash-tts-preview,"
               "gemini-2.5-flash-preview-tts,gemini-2.5-pro-preview-tts")
MAX_DRAWS_PER_CHUNK = 3
MAX_REDRAW_DRAWS = 2
MAX_TOTAL_DRAWS = 11      # draw-count proxy for the $0.15/video cap
TRIPWIRE = 0.20           # discard draws beyond +-20%
EARLY_STOP = 0.08         # stop drawing once a kept draw is <= +-8%

# build_prod.py takes a BUILD_MAX_CONCURRENT flock slot at import
# time (a local-fleet CPU cap). A CI runner builds exactly one video
# per VM, so the cap must be off — the workflow already exports
# BUILD_MAX_CONCURRENT=0 for the whole job; setdefault keeps a bare
# local invocation of this driver from deadlocking on the same lock.
os.environ.setdefault("BUILD_MAX_CONCURRENT", "0")

_spec = importlib.util.spec_from_file_location(
    "build_scene", os.path.join(PIPE, "build_scene.py"))
bs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bs)
bp = bs.bp
RATES = json.load(open(os.path.join(PIPE, "model_rates.json"),
                       encoding="utf-8"))
RATE = {lang: RATES["models"][MODEL][lang]["rate_s_per_word"]
        for lang in ("ar", "en")}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def speech_est(path, tmp):
    """Duration after the builder's own end-trim (silenceremove -42 dB
    both ends); approximates build_prod.condition_segment's output
    duration (its numpy steps do not change duration)."""
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", path, "-af",
         "silenceremove=start_periods=1:start_threshold=-42dB:"
         "start_silence=0.05,areverse,"
         "silenceremove=start_periods=1:start_threshold=-42dB:"
         "start_silence=0.05,areverse",
         "-ar", "48000", "-ac", "1", tmp],
        check=True, capture_output=True)
    return bp.duration(tmp)


class Video:
    def __init__(self, num, lang):
        self.num, self.lang = num, lang
        self.key = f"{num:02d}-{lang}"
        self.segs = bs.setup(num, lang)
        self.groups = bs.chunks_of(self.segs)
        self.work = bs.WORK
        self.rate = RATE[lang]
        self.chunks = []
        for ci, group in enumerate(self.groups, start=1):
            text = " ".join(self.segs[s - 1].strip() for s in group)
            words = len(text.split())
            self.chunks.append({
                "chunk": ci, "segs": group, "text": text,
                "words": words, "implied_s": round(words * self.rate, 2),
                "draws": [], "kept": None})
        self.cand = os.path.join(self.work, "cand")
        os.makedirs(self.cand, exist_ok=True)
        self.total_draws = 0
        self.draw_log = []
        self.result = {"key": self.key, "source": "openrouter-ci",
                       "model": MODEL, "voice": VOICE,
                       "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ---------------------------------------------------------- draws
    def save_draw_log(self):
        with open(os.path.join(self.work, "ci_draws.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"key": self.key, "model": MODEL,
                       "max_total_draws": MAX_TOTAL_DRAWS,
                       "total_draws": self.total_draws,
                       "draws": self.draw_log},
                      f, ensure_ascii=False, indent=1)

    def draw_once(self, text, out):
        t0 = time.time()
        r = subprocess.run(
            ["python3", SYNTH, "--text", text, "--voice", VOICE,
             "--model", MODEL, "--out", out],
            capture_output=True, text=True, timeout=300)
        wall = time.time() - t0
        if r.returncode != 0:
            raise RuntimeError(
                f"synth failed rc={r.returncode}: "
                f"{(r.stderr or r.stdout)[-300:]}")
        summary = json.loads(r.stdout.strip().splitlines()[-1])
        return wall, summary

    def draw_chunk(self, c, max_draws, tag):
        """Draw up to max_draws for chunk c (bounded by the per-video
        total draw cap); return the best NEW draw record (or None).
        Selection: discard |dev| > 20%, keep smallest |dev|,
        early-stop at <= 8%."""
        best = None
        for k in range(1, max_draws + 1):
            if self.total_draws >= MAX_TOTAL_DRAWS:
                log(f"{self.key} chunk{c['chunk']:02d}: per-video "
                    f"draw cap ({MAX_TOTAL_DRAWS}) reached; "
                    f"no more draws")
                break
            out = os.path.join(
                self.cand, f"chunk{c['chunk']:02d}_{tag}{k}.wav")
            self.total_draws += 1
            rec = {"chunk": c["chunk"], "draw": self.total_draws,
                   "phase": tag, "phase_draw": k, "file": out}
            try:
                wall, summary = self.draw_once(c["text"], out)
            except Exception as e:  # noqa: BLE001
                rec.update({"error": str(e)[:300], "discarded": True})
                c["draws"].append(rec)
                self.draw_log.append(rec)
                self.save_draw_log()
                log(f"{self.key} chunk{c['chunk']:02d} {tag}{k}: "
                    f"TRANSPORT ERROR (draw {self.total_draws}/"
                    f"{MAX_TOTAL_DRAWS}): {str(e)[:200]}")
                continue
            raw = bp.duration(out)
            est = speech_est(out, out + ".trim.wav")
            dev = est / c["implied_s"] - 1.0
            rec.update({"raw_s": round(raw, 2),
                        "speech_est_s": round(est, 2),
                        "dev_pct": round(dev * 100, 1),
                        "wall_s": round(wall, 1),
                        "generation_id": summary.get("generation_id"),
                        "discarded": abs(dev) > TRIPWIRE})
            c["draws"].append(rec)
            self.draw_log.append(rec)
            self.save_draw_log()
            log(f"{self.key} chunk{c['chunk']:02d} {tag}{k}: raw "
                f"{raw:.2f}s speech~{est:.2f}s vs implied "
                f"{c['implied_s']:.2f}s -> {dev * 100:+.1f}% "
                f"(draw {self.total_draws}/{MAX_TOTAL_DRAWS})"
                f"{' DISCARDED (>20%)' if rec['discarded'] else ''}")
            if not rec["discarded"] and (
                    best is None
                    or abs(dev) < abs(best["dev_pct"] / 100.0)):
                best = rec
            if best is not None and abs(best["dev_pct"]) <= \
                    EARLY_STOP * 100:
                break
        return best

    def place(self, c, rec):
        dst = os.path.join(self.work, f"chunk{c['chunk']:02d}.wav")
        subprocess.run(["cp", rec["file"], dst], check=True)
        c["kept"] = {**rec, "placed_as": dst}
        log(f"{self.key} chunk{c['chunk']:02d}: kept "
            f"{rec['dev_pct']:+.1f}% draw -> {dst}")

    def write_tts_log(self):
        entries = []
        for c in self.chunks:
            k = c["kept"]
            entries.append({
                "chunk": c["chunk"], "attempt": 1, "ok": True,
                "raw_duration_s": k["raw_s"], "wall_s": k["wall_s"],
                "model": MODEL, "voice": VOICE,
                "source": "openrouter protocol v2 (CI, pre-drawn, "
                          "cached)"})
        with open(os.path.join(self.work, "tts_log.json"), "w",
                  encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=1)

    # ---------------------------------------------------------- build
    def build(self, tag):
        env = dict(os.environ)
        env["TTS_BIN"] = SYNTH
        env["TTS_SKIP_MODELS"] = SKIP_MODELS
        env["TTS_SEG_SLEEP_S"] = "3"
        env["BUILD_MAX_CONCURRENT"] = "0"
        log(f"{self.key}: running build_scene.py ({tag}) with "
            f"TTS_BIN={SYNTH}")
        r = subprocess.run(
            ["python3", os.path.join(PIPE, "build_scene.py"),
             str(self.num), self.lang],
            env=env, cwd=PIPE, timeout=3600)
        log(f"{self.key}: builder ({tag}) rc={r.returncode}")
        return r.returncode

    def gate_state(self):
        p = os.path.join(self.work, "duration_gate.json")
        gate = json.load(open(p, encoding="utf-8")) \
            if os.path.exists(p) else None
        sp = os.path.join(self.work, "scene_summary.json")
        scene = json.load(open(sp, encoding="utf-8")) \
            if os.path.exists(sp) else None
        return gate, scene

    def spike_scan(self):
        mp4 = os.path.join(PIPE, "out", f"{self.key}.mp4")
        report = os.path.join(BASE, "spike_report.json")
        r = subprocess.run(
            ["python3", os.path.join(BASE, "audit", "run_spike_scan.py"),
             mp4, "--label", self.key,
             "--timing", os.path.join(self.work, "timing.json"),
             "--report", report],
            capture_output=True, text=True, cwd=BASE, timeout=1200)
        rep = json.load(open(report)) if os.path.exists(report) else {}
        log(f"{self.key}: spike scan -> {rep.get('n_spikes')} spikes "
            f"({rep.get('gate')}) rc={r.returncode}")
        return rep

    # ---------------------------------------------------------- flow
    def run(self):
        # Stagger first draws across concurrent jobs (slot 0..3 ->
        # 0/15/30/45s) so chunk-1 draws do not hit the OpenRouter
        # in-flight budget / 20-per-min limit in the same second.
        # Evidence 10 Dec 2026: simultaneous starts abandoned on
        # chunk01 within ~1-25s; staggered/rolling dispatch is the
        # adopted setting. No gate or draw-selection change.
        try:
            slot = int(os.environ.get("DRAW_STAGGER_S", "0"))
        except ValueError:
            slot = 0
        delay = (slot % 4) * 15
        if delay:
            log(f"{self.key}: draw stagger {delay}s (slot {slot})")
            time.sleep(delay)
        for c in self.chunks:
            best = self.draw_chunk(c, MAX_DRAWS_PER_CHUNK, "d")
            if best is None:
                self.result.update(
                    status="ABANDONED",
                    reason=f"chunk {c['chunk']}: all draws discarded "
                           f"or draw cap reached")
                self.finish()
                return 2
            self.place(c, best)
        self.write_tts_log()
        rc = self.build("main")
        gate, scene = self.gate_state()
        self.result["build_rc"] = rc
        self.result["duration_gate"] = gate
        if rc != 0 and gate is not None and not gate.get("gate_pass"):
            worst = max(gate["chunks"],
                        key=lambda g: abs(g["deviation_pct"]))
            self.result["aggregate_fail_worst_chunk"] = worst
            log(f"{self.key}: aggregate gate FAIL; worst chunk "
                f"{worst['chunk']} at {worst['deviation_pct']:+.1f}% — "
                f"protocol: re-draw it (<= {MAX_REDRAW_DRAWS} extra "
                f"draws, subject to the {MAX_TOTAL_DRAWS}-draw cap)")
            outcome = self.redraw_worst(worst["chunk"])
            if outcome == "rebuilt":
                rc = self.build("rebuild")
                gate, scene = self.gate_state()
                self.result["rebuild_rc"] = rc
                self.result["duration_gate_after_rebuild"] = gate
            else:
                self.result.update(status="ABANDONED",
                                   reason=outcome)
                self.finish()
                return 2
        gate, scene = self.gate_state()
        self.result["total_draws"] = self.total_draws
        self.result["scene_summary"] = (
            {k: scene.get(k) for k in ("gate_pass", "qa_pass",
                                       "final_mp4")} if scene else None)
        if scene and scene.get("qa_pass"):
            self.result["loudness_lufs"] = \
                scene["qa_summary"]["loudness"].get("input_i")
        if rc == 0 and scene and scene.get("qa_pass") \
                and gate and gate.get("gate_pass"):
            rep = self.spike_scan()
            self.result["spike_scan"] = rep
            loud = float(self.result.get("loudness_lufs") or -99)
            self.result["loudness_pass"] = -17.0 <= loud <= -15.0
            ok = rep.get("n_spikes") == 0 and self.result["loudness_pass"]
            self.result["status"] = "PASS" if ok else "GATE_FAIL"
            self.finish()
            return 0 if ok else 2
        self.result["status"] = "GATE_FAIL"
        self.finish()
        return 2

    def redraw_worst(self, chunk_no):
        c = self.chunks[chunk_no - 1]
        best = self.draw_chunk(c, MAX_REDRAW_DRAWS, "r")
        if best is None:
            return (f"redraw of chunk {chunk_no}: no usable draw "
                    f"(or draw cap reached)")
        inc = c["kept"]
        if abs(best["dev_pct"]) >= abs(inc["dev_pct"]):
            return (f"redraw of chunk {chunk_no} did not improve on "
                    f"incumbent ({best['dev_pct']:+.1f}% vs "
                    f"{inc['dev_pct']:+.1f}%); futile rebuild skipped — "
                    f"returned to free-fleet queue")
        self.place(c, best)
        # drop stale conditioned artefacts for this chunk
        for suffix in ("_t.wav", ".wav.c.wav"):
            p = os.path.join(self.work, f"chunk{chunk_no:02d}{suffix}")
            if os.path.exists(p):
                os.remove(p)
        self.write_tts_log()
        return "rebuilt"

    def finish(self):
        self.result["total_draws"] = self.total_draws
        self.result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(self.work, "ci_result.json"), "w",
                  encoding="utf-8") as f:
            json.dump(self.result, f, ensure_ascii=False, indent=1)
        log(f"{self.key}: RESULT {self.result.get('status')} "
            f"({self.total_draws} draws; see ci_result.json)")


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    if not (os.environ.get("OPENROUTER_API_KEY") or "").strip():
        print("ci_driver: OPENROUTER_API_KEY environment variable "
              "is not set — cannot run", file=sys.stderr)
        return 1
    v = Video(int(sys.argv[1]), sys.argv[2])
    return v.run()


if __name__ == "__main__":
    sys.exit(main())
