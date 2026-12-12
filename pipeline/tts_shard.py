#!/usr/bin/env python3
"""Synthesize one shard of an episode's Chatterbox narration so long episodes can be voiced on many runners at once.
Usage: python tts_shard.py EPISODE_DIR OUT_TTS_DIR SHARD SHARDS
Writes <hash>.npy (+ <hash>.json QA record) exactly as render.py's Voice.say caches them; render.py then reuses them."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from render import Voice, line_parts  # noqa: E402

epdir, outdir, shard, shards = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ep = json.loads((epdir / "episode.json").read_text(encoding="utf-8"))
outdir.mkdir(parents=True, exist_ok=True)
if ep.get("voice", {}).get("provider") != "chatterbox":
    print("not a chatterbox episode: nothing to do"); sys.exit(0)
texts = [line_parts(l)[1] for sc in ep["scenes"] for l in sc.get("lines", [])]
# longest lines first, dealt round-robin, so shards take about the same time
order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
mine = [texts[i] for k, i in enumerate(order) if k % shards == shard]
voice = Voice(ep, outdir)
for n, t in enumerate(mine, 1):
    w = voice.say(t)
    print(f"shard {shard}: {n}/{len(mine)} ({len(w) / 24000:.1f}s)", flush=True)
