#!/usr/bin/env python3
"""Summarize narration QA (render.py writes qa.json) and cut a 60 s listening sample.
Usage: python qa.py EPISODE_DIR OUT_DIR"""
import json
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[2])
src = out / "video.mp4" if (out / "video.mp4").exists() else out / "voice.flac"  # voice_only jobs have no video
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-t", "60", "-vn",
                "-b:a", "128k", str(out / "sample.mp3")], check=True)
qa = json.loads((out / "qa.json").read_text(encoding="utf-8")) if (out / "qa.json").exists() else {"lines": []}
lines = qa["lines"]
if lines:
    avg = sum(r["wer"] for r in lines) / len(lines)
    print(f"{len(lines)} lines synthesized, mean WER {avg:.3f}, flagged {len(qa['flagged'])}")
    for r in qa["flagged"]:
        print(f"  WER {r['wer']}: {r['text']}\n    heard: {r['heard']}")
    qa["mean_wer"] = round(avg, 3)
    (out / "qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=1), encoding="utf-8")
else:
    print("no new lines synthesized (all cached)")
