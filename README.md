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

## Cartoon Shorts (`"kind": "cartoon"`)
`pipeline/cartoon.py` draws crude, hand-drawn-looking 9:16 sketches in code: big-headed doodle characters with boiling ink
outlines, mouths driven by the voice, speech bubbles that fill word by word, punch-in zooms, impact text and synthesized
sound effects (no samples). Each character has its own voice (same options as `voice` above; ElevenLabs `eleven_v3` audio
tags like `[shouts]` are allowed in `say` and are left out of the speech-to-text check).

```json
{"kind": "cartoon", "format": "short", "lang": "pl", "title": "...", "header": "text on top all video", "description": "...",
 "cast": {"a": {"look": {"head": "bean|round|potato|egg|long|square", "hair": "short|spiky|bun|pony|long|perm|bald3|cap|scarf|kolpak|beret|helmet|hardhat|hacked",
                         "skin": "#f4cfa6", "hair_color": "#4a3020", "shirt": "#3f7fe0", "pants": "#2e3a55", "mustache": true,
                         "glasses": true, "apron": true, "dress": true, "stubble": true, "tie": "#c33", "width": 1.2, "size": 0.9},
                "voice": {"provider": "elevenlabs", "voice_id": "...", "model": "eleven_v3", "stability": 0.5}}},
 "beats": [
   {"card": "5 minutes later", "dur": 1.4, "color": "#e8a23a", "sfx": "whoosh"},
   {"bg": "kitchen|room|classroom|office|shop|street|bus|urzad|stairs|park|night|plain|garage|salon|clinic", "sign": "TEXT", "board": ["chalk", "lines"],
    "chars": [{"id": "a", "x": 0.3, "mood": "neutral", "pose": "idle", "item": "phone", "face": "right"}],
    "lines": [{"who": "a", "text": "On screen", "say": "[shouts] Spoken", "mood": "angry", "pose": "point",
               "zoom": 1.5, "shout": true, "shake": true, "jump": true, "tremble": true, "boom": "IMPACT", "boom_at": "end",
               "sfx": "boing", "sfx_at": "end", "pause": 0.3, "react": {"b": "shock"}}]}]}
```
Moods: neutral, happy, angry, shock, smug, sad, worried, tired, deadinside, sideeye, crazy. Poses: idle, point, up, hips,
shrug, facepalm, phone, wave, think, hold, cross, fists. Items: phone, cup, paper, banknote, remote, spoon, mop, sword, swords, shovel, box, slab, column, sack, wrench, scissors, colander. Sounds: boom, pop, boing,
ding, slap, scratch, crickets, fail, tada, whoosh, tick, drill, cluck, clang. Fonts: Bangers and Patrick Hand (SIL OFL).
Test without credits: `python pipeline/render.py EPISODE_DIR OUT --fake-tts`.

### Costumes, period backgrounds and one voice for everybody
More look options: `crown`, `ruff`, `cape` (colour), `cross` (colour, on a surcoat), `sash` (colour), `stripes` (number of dark bands), `beard` (true or colour, `beard_len`), `plume` (helmet feather), `cap_color`, `fur`. `"kind": "hen"` draws a hen (use `size` 0.6). Backgrounds: `castle` (`banner` colour), `field` (`"tents": true`), `forest`, `road` (night), `manor`, `river` (`"boat": true`, put people at `y` -130).
`"pitch": 1.2` in a character's `voice` raises (or below 1 lowers) the voice without changing its length. Characters with otherwise equal voice settings share one loaded model, so a single narrator voice can play the whole cast. A line whose `who` is not in the beat's `chars` is shown in the yellow narrator box.

### Fridge note at the end
Optional `"note": "Subskrypcja sama się\nnie kliknie.\nMama"`: a yellow note pops in after the last line and stays for 1.7 s (`tail` changes it, `note_y` moves it). `\n` starts a new line; the last line is the red signature, so give at least two. Shorts only.

### Long cartoon episodes (16:9)
`"format": "long"` renders the same cartoon on a wide 3072-px stage (portrait room in the middle, mirrored on the sides), cropped to 16:9 and encoded at 1920x1080. Characters default to `char_scale` 1.0, text is larger. Optional `thumb_text` writes a big title on the thumbnail. Beat props: `"tree": true` (`"lights": false` for dark bulbs, `tree_x`), `"table": true` (laid table), background `"bathroom"` (tub with a fish, `"fish": false` to hide it).

## Voice only (`"voice_only": true`)
Voices the narration lines without rendering any pictures, for videos drawn elsewhere. Results: `voice.flac` (lines back to
back), `voice.json` (per line: text, start, length, words heard with times) and `qa.json`.
