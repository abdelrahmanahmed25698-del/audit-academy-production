#!/usr/bin/env python3
"""CI runner for the independent HF-spike scan (noise-audit toolchain).

Wraps spikes.run_file() UNMODIFIED (the detector that graded the
fleet's noise fix): decodes the finished MP4, scans for sub-4 ms
broadband HF spikes, and writes a JSON report. Exit code 0 only when
the spike count is exactly 0 — the fleet's standing acceptance
criterion for every published video.

Usage:
  python3 run_spike_scan.py <mp4> --label 45-ar \
      [--timing work-scene/45-ar/timing.json] \
      [--report spike_report.json]
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spikes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mp4")
    ap.add_argument("--label", required=True)
    ap.add_argument("--timing")
    ap.add_argument("--report", default="spike_report.json")
    a = ap.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    spikes.OUT = out_dir

    res = spikes.run_file(a.mp4, a.label, a.timing)
    report = {"label": a.label, "mp4": a.mp4,
              "n_spikes": res["n_spikes"], "by_pos": res["by_pos"],
              "spikes": res["spikes"],
              "gate": "PASS" if res["n_spikes"] == 0 else "FAIL",
              "criterion": "independent HF-spike scan must be 0"}
    with open(a.report, "w") as f:
        json.dump(report, f, indent=1)
    print(f"spike scan {a.label}: {res['n_spikes']} spikes -> "
          f"{report['gate']} (report: {a.report})")
    return 0 if res["n_spikes"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
