# Audit Academy — Video Production Pipeline (GitHub Actions)

The radical speedup for the Audit Academy video fleet: synthesis and
builds run on **GitHub-hosted runners** (4 vCPU each, up to 20 jobs in
parallel, free for public repos) instead of the 1.5-CPU local VM —
with the **identical** pipeline code and the **identical** quality
gates. Nothing about the audio chain, encode settings, or acceptance
criteria differs from the local fleet.

## Layout

```
pipeline/
  build_prod.py     fleet builder, copied verbatim (audio chain, QA)
  build_scene.py    scene-level builder; ONE packaging change only —
                    model_rates.json sits beside it instead of under
                    pilot-merge/ (rates-path line)
  synth_direct.py   the only new transport: drop-in TTS_BIN helper
                    that calls the Gemini API directly with keys from
                    the environment (GEMINI_KEY_*), mirroring the
                    connector helper's request format exactly
                    (Fenrir voice, NO style line, 24 kHz WAV)
  model_rates.json  per-model/per-language speech rates for the
                    duration gate (derived from the done fleet videos)
  sting_template.npy, topics/ (75), scripts/ (150), requirements.txt
audit/
  spikes.py, audit.py   the independent noise-audit toolchain, verbatim
  run_spike_scan.py     CI wrapper: exit 0 only when spikes == 0
queue.json          remaining production queue (not-done fleet keys,
                    AR first, then EN, by topic number)
.github/workflows/produce.yml
```

## How it runs

Actions tab → **Produce Audit Academy videos** → *Run workflow*:

- Leave **keys** empty → the next **20** videos from `queue.json`.
- Or pass a comma-separated list, e.g. `07-ar,12-en` (max 20 per run).

A setup job emits a matrix; each matrix job builds **one** video on
its own `ubuntu-latest` runner: checkout → ffmpeg + fonts → Python
deps (numpy/scipy/playwright) → Chromium headless shell for slide
rendering → `build_scene.py` → A7 loudness check → independent spike
scan → artifact upload.

## Quality gates (all must pass, or the job fails)

1. **Synthesis** — 5 scene chunks per video via `synth_direct.py`;
   model chain `gemini-3.8-flash-tts → 3.8-flash-lite → 3.1-flash →
   2.5-flash` with the fleet's attempts/quota-backoff contract; a
   quota error rotates API keys first, then models.
2. **Duration gate** (owner recalibration, 2026-12-07) — whole-video
   aggregate within **±5 %** of the serving models' rates in
   `model_rates.json`, plus a **±20 % per-chunk tripwire** against
   truncation/repetition. A failure aborts before encode.
3. **Production QA** (`build_prod.qa`, unmodified) — decode errors,
   slide state changes, bottom-strip overflow, narration sync,
   start-noise, full-file sting scan, true-peak ceiling.
4. **A7 loudness** — integrated loudness **−16 ±1 LUFS** on the
   finished MP4 (read from `qa_summary.json`).
5. **Independent HF-spike scan** — `audit/spikes.py` on the finished
   MP4 must find **0 spikes**.

On success the artifact named by the video key (e.g. `07-ar`)
contains the MP4 + `qa_summary.json` + `duration_gate.json` +
`scene_summary.json` + `spike_report.json`. On any gate failure the
job fails and only a `<key>-reports` artifact (the JSON reports, no
MP4) is uploaded.

## The ONE remaining setup step: add the Gemini API keys as secrets

The workflow cannot synthesise until the repo has API-key secrets.
You need **3 keys, one from each of 3 DIFFERENT existing Google AI
Studio projects** (free-tier quota is per project, so 3 projects =
3 independent quotas; keys from the same project share one quota).
Use any 3 of the Academy Videos projects. The workflow reads
`GEMINI_KEY_1` … `GEMINI_KEY_6` — empty ones are ignored, so you can
add more later without touching the workflow.

For each key:

1. Open this repo on GitHub → **Settings** → **Secrets and
   variables** → **Actions** → **New repository secret**.
2. **Name:** `GEMINI_KEY_1` (then `GEMINI_KEY_2`, `GEMINI_KEY_3`).
3. **Secret:** paste that project's AI Studio API key value.
4. **Add secret.** Repeat for the other two keys.

That's it — then run the workflow from the Actions tab.

## Notes

- The local fleet driver is untouched and keeps running; this repo
  is an additional, faster production line. Remove keys from
  `queue.json` as their videos are published from either line.
- `build_prod.py`'s local CPU-cap flock is disabled in CI via
  `BUILD_MAX_CONCURRENT=0` (each runner builds exactly one video).
- API keys exist only as GitHub secrets and process environment;
  `synth_direct.py` never prints or persists them.
