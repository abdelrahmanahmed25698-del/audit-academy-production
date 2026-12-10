#!/usr/bin/env python3
"""Direct Gemini TTS synthesis for the Audit Academy CI pipeline.

Drop-in replacement for the connector gemini_tts.py helpers, with the
IDENTICAL request format and CLI contract, so build_prod.py /
build_scene.py drive it through the TTS_BIN env var with zero changes
to their synthesis logic:

  python3 synth_direct.py --text "..." --out out.wav
                          [--voice Fenrir] [--model gemini-3.8-flash-tts]
                          [--style "..."]

Request (mirrors the connector helper exactly):
  POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
  header: x-goog-api-key: <key>
  body:   {"contents": [{"parts": [{"text": prompt}]}],
           "generationConfig": {"responseModalities": ["AUDIO"],
             "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig":
               {"voiceName": voice}}}}}
  -> inlineData base64 PCM, written as a mono 16-bit WAV at the rate
     reported in the part's mimeType (24000 Hz for the TTS models).

NO style line is ever added by the pipeline (the fleet learned that
the Gemini 3.x TTS models read style instructions aloud); --style is
accepted only for CLI parity with the connector helper and, exactly
like the helper, prepends "<style>\n" when explicitly passed. The
builders never pass it.

Key pool: every environment variable matching GEMINI_KEY_<number>
with a non-empty value is one AI Studio project's API key (quotas are
per project). Keys are tried in numeric order for the requested
model; a quota/rate error (HTTP 429 / 503, RESOURCE_EXHAUSTED)
rotates to the next key. If every key is quota-exhausted, the process
exits non-zero with the quota markers in stderr so the caller's
_is_quota() check fires and IT rotates to the next model in
MODEL_CHAIN — the same chain, pacing and fail-fast contract as
build_prod.synth(). Non-quota request errors (e.g. HTTP 400) fail
immediately: another key cannot fix a malformed request.

Key values are never printed, logged, or written anywhere.
"""
import argparse, base64, json, os, re, sys, urllib.error, urllib.request, wave

HOST = "generativelanguage.googleapis.com"
BASE = f"https://{HOST}/v1beta"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def key_pool():
    keys = []
    for name, val in os.environ.items():
        m = re.fullmatch(r"GEMINI_KEY_(\d+)", name)
        if m and val and val.strip():
            keys.append((int(m.group(1)), name, val.strip()))
    keys.sort()
    # Shard the starting project by matrix slot (KEY_SLOT) so parallel
    # jobs do not all hammer GEMINI_KEY_1 first and burn one project's
    # quota while others sit idle. Rotation order after the start
    # point is unchanged; quota errors still rotate through the pool.
    try:
        slot = int(os.environ.get("KEY_SLOT", "0"))
    except ValueError:
        slot = 0
    if keys and slot:
        off = slot % len(keys)
        keys = keys[off:] + keys[:off]
    return keys


def _is_quota_status(status, body):
    return status in (429, 503) or "RESOURCE_EXHAUSTED" in body \
        or "quota" in body.lower()


def call_once(key, model, payload):
    url = f"{BASE}/models/{model}:generateContent"
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("x-goog-api-key", key)
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def synth(text, voice, model, style, out_path, pool):
    prompt = f"{style}\n{text}" if style else text
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    last_err = None
    quota_err = None
    for _, name, key in pool:
        try:
            resp = call_once(key, model, payload)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:600]
            err = RuntimeError(f"HTTP {e.code} from {name}: {body}")
            if _is_quota_status(e.code, body):
                quota_err = err
                print(f"synth_direct: {name} quota/rate error "
                      f"(HTTP {e.code}); rotating key", file=sys.stderr)
                continue
            raise err
        parts = resp["candidates"][0]["content"]["parts"]
        audio_b64, mime = None, ""
        for p in parts:
            if "inlineData" in p:
                audio_b64, mime = p["inlineData"]["data"], \
                    p["inlineData"].get("mimeType", "")
                break
        if not audio_b64:
            raise RuntimeError(
                f"no audio in response: {json.dumps(resp)[:400]}")
        pcm = base64.b64decode(audio_b64)
        rate = 24000
        if "rate=" in mime:
            rate = int(mime.split("rate=")[1].split(";")[0])
        with wave.open(out_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm)
        print(json.dumps({"out": out_path, "bytes": len(pcm),
                          "rate": rate, "mime": mime, "key": name}))
        return
    if quota_err is not None:
        # Compact marker FIRST: callers keep only the last 400 chars of
        # stderr for _is_quota(); the raw provider body pushed the
        # HTTP 429 / RESOURCE_EXHAUSTED markers out of that window and
        # model rotation never fired (B-27 batch1, 11 Dec 2026).
        raise RuntimeError(
            f"HTTP 429 RESOURCE_EXHAUSTED quota exceeded on all "
            f"{len(pool)} keys for {model}: {quota_err}")
    raise RuntimeError(last_err or "synthesis failed on all keys")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="Fenrir")
    ap.add_argument("--model", default="gemini-2.5-flash-preview-tts")
    ap.add_argument("--style")
    a = ap.parse_args()
    pool = key_pool()
    if not pool:
        print("synth_direct: no GEMINI_KEY_<n> environment variables "
              "set — cannot synthesise", file=sys.stderr)
        sys.exit(3)
    try:
        synth(a.text, a.voice, a.model, a.style, a.out, pool)
    except Exception as e:  # noqa: BLE001
        print(f"synth_direct: {e}", file=sys.stderr)
        sys.exit(1)
