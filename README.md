# render-kit

A small Python video renderer: turns a JSON script (scenes, narration lines, image references, map/ranking plates)
into a narrated 16:9 or 9:16 video with captions, a thumbnail and a speech-to-text check of the narration.

- `pipeline/render.py` renders one job folder; `pipeline/qa.py` checks narration; `pipeline/tts_shard.py` voices
  long scripts in parallel shards; `pipeline/maps.py` draws maps and rankings.
- Narration: Chatterbox Multilingual (MIT) or pre-made audio. Images: Wikimedia Commons with credits.
- `.github/workflows/render.yml` runs it on GitHub Actions for job folders kept in a private source repo.

Fonts: Bebas Neue and Montserrat (SIL Open Font License, see `pipeline/fonts`).

## ElevenLabs voice (optional)
Set `"voice": {"provider": "elevenlabs", "voice_id": "<id>" (or "voice_name": "<name>" to look it up), "model": "eleven_multilingual_v2", "stability": 0.5,
"similarity": 0.75, "style": 0, "speed": 1.0}` in the episode file. Needs the repo secret `ELEVENLABS_API_KEY`.
Lines are voiced in the render job (no shards), checked with speech-to-text and re-voiced once if clearly wrong.
