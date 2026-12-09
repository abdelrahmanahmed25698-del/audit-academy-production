#!/usr/bin/env python3
"""OpenRouter TTS synthesis transport for the Audit Academy CI pipeline.

CI twin of the local connector transport (synth_openrouter.py), with
the IDENTICAL CLI contract as synth_direct.py, so build_scene.py /
build_prod.py drive it through the TTS_BIN env var with zero changes
to their synthesis logic:

  python3 synth_openrouter_ci.py --text "..." --out out.wav
                                 [--voice Fenrir]
                                 [--model gemini-3.8-flash-tts]
                                 [--style "..."]

The ONLY difference from the local transport is the credential: CI
has no Secure Vault, so the key is read from the OPENROUTER_API_KEY
environment variable (injected by GitHub Actions from the repo
secret of the same name) and sent as a bearer header:

  POST https://openrouter.ai/api/v1/audio/speech
  Authorization: Bearer <OPENROUTER_API_KEY>
  body: {"model": "google/<model>", "input": text, "voice": voice,
         "response_format": "wav"}
  -> raw WAV bytes (24 kHz mono PCM-16 for the Gemini TTS models),
     written to --out verbatim after a WAV sanity check; raw PCM
     bodies are wrapped in a WAV header at 24000 Hz.

Model mapping: the builders pass bare Gemini model names
(gemini-3.8-flash-tts); OpenRouter wants the provider-prefixed slug
(google/gemini-3.8-flash-tts). The "google/" prefix is added when
missing; an already-prefixed model passes through unchanged.

--style is accepted only for CLI parity with synth_direct.py and,
exactly like it, prepends "<style>\n" to the text when explicitly
passed. The builders never pass it (the Gemini 3.x TTS models read
style instructions aloud).

Error contract mirrors synth_direct.py: a single attempt per process
invocation (the builder / CI driver owns retries); HTTP errors are
reported on stderr WITH their status code so build_prod._is_quota()
sees the "429" marker on rate limits; exit code 1 on any failure,
0 on success with a one-line JSON summary on stdout.

The key value is never printed, logged, or written anywhere.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import wave

URL = "https://openrouter.ai/api/v1/audio/speech"
TIMEOUT_S = 210  # builder subprocess timeout is 240 s


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def map_model(model):
    return model if "/" in model else f"google/{model}"


def looks_like_wav(data):
    return len(data) > 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def wrap_pcm(pcm, out_path, rate=24000):
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def synth(text, voice, model, style, out_path, api_key):
    prompt = f"{style}\n{text}" if style else text
    or_model = map_model(model)
    body = {"model": or_model, "input": prompt, "voice": voice,
            "response_format": "wav"}
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
        method="POST")
    opener = urllib.request.build_opener(NoRedirect())
    try:
        with opener.open(req, timeout=TIMEOUT_S) as resp:
            audio = resp.read()
            gen_id = resp.headers.get("X-Generation-Id")
            ctype = resp.headers.get("Content-Type")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:600]
        raise RuntimeError(f"HTTP {e.code} from OpenRouter: {detail}")
    if not audio:
        raise RuntimeError("empty audio body from OpenRouter")
    wrapped = False
    if looks_like_wav(audio):
        with open(out_path, "wb") as fh:
            fh.write(audio)
    else:
        wrap_pcm(audio, out_path)
        wrapped = True
    # sanity: the output must parse as a mono WAV with frames
    with wave.open(out_path, "rb") as w:
        frames, rate, ch = w.getnframes(), w.getframerate(), w.getnchannels()
    if frames == 0:
        raise RuntimeError("OpenRouter returned zero audio frames")
    print(json.dumps({"out": out_path, "bytes": len(audio),
                      "rate": rate, "channels": ch, "frames": frames,
                      "content_type": ctype, "generation_id": gen_id,
                      "model": or_model, "voice": voice,
                      "wrapped_pcm": wrapped}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="Fenrir")
    ap.add_argument("--model", default="gemini-2.5-flash-preview-tts")
    ap.add_argument("--style")
    a = ap.parse_args()
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        print("synth_openrouter_ci: OPENROUTER_API_KEY environment "
              "variable is not set — cannot synthesise",
              file=sys.stderr)
        sys.exit(3)
    try:
        synth(a.text, a.voice, a.model, a.style, a.out, api_key)
    except Exception as e:  # noqa: BLE001
        print(f"synth_openrouter_ci: {e}", file=sys.stderr)
        sys.exit(1)
