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

## Pacing and look (Dec 2026)
- Picture scenes are cut into shots of about `shot_seconds` (episode key; default 6.5 s long, 3.2 s Shorts): wide,
  close-up on `detail` (or `focus`), close-up elsewhere, wide the other way. A scene can list more pictures in
  `"images": ["File:...", ...]` and the shots cycle through them. `"shots": n` fixes the count for one scene.
- Text cards are drawn over a blurred, darkened picture from the nearest picture scene (`"card": {"bg": "File:..."}`
  picks one, `"bg": false` or episode `"card_bg": "plain"` keeps the plain card); kicker and title animate in.
- Shorts: an opening title for 2.5 s (`"hook"`, default `thumb_text`), big captions with the spoken word in the accent
  colour, no fade from black. Soft whoosh under scene changes (`"sfx": false` to turn off).
- Thumbnail: picture fills the right two thirds, black-and-white pictures get a warm duotone, optional
  `"thumb_kicker"` (e.g. a year) in an accent box.

## Generated illustrations
`"image": "ai:art/<file>.jpg"` (or inside `"images"`, or a card's `"bg"`) uses a picture from the episode folder and labels
it on screen as an AI illustration (`"ai_label"` overrides the text). The description then gets a line saying which
pictures are generated. `"thumb_image": "ai:art/<file>.jpg"` uses one for the thumbnail.
