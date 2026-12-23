# comfy-helper

Command-line tools that drive a local ComfyUI. They are built to be called by other AI agents.
Logs go to stderr, the result is printed as one JSON line on stdout, and the exit code says what
went wrong. If ComfyUI is not already running at `http://127.0.0.1:8188`, the tools launch it.

| Script | What it does | Model |
|---|---|---|
| `comfy-image.mjs` | Text to image, optionally with a transparent background (`--transparent`) | Z-Image Turbo (+ BiRefNet-v2) |
| `comfy-icon.mjs` | `comfy-image.mjs` forced to a square with a **transparent background** | Z-Image Turbo + BiRefNet-v2 |
| `comfy-cutout.mjs` | Remove the background from an existing image, giving an RGBA PNG | BiRefNet-v2 |
| `comfy-edit.mjs` | Edit from one or more reference images | FLUX 3 Image Klein (FLUX.2 Klein via `--model`) |
| `comfy-music.mjs` | Text (plus optional lyrics) to music | ACE-Step 1.5 turbo |
| `comfy-tts.mjs` | Text to speech in a voice cloned from a short clip, as Ogg Vorbis by default | Qwen3-TTS 1.7B Base |
| `comfy-voice-design.mjs` | Invent a voice from a written description and save it in `voices/` for `comfy-tts` | Qwen3-TTS 1.7B VoiceDesign |
| `comfy-voice-import.mjs` | Find recorded voices in a CC0 dataset of LibriVox character readings, clean them up and save them in `voices/` (no ComfyUI needed) | ffmpeg |
| `comfy-voices.mjs` | List the voices in `voices/` as JSON, for other services to discover (no ComfyUI needed) | — |
| `comfy-subtitle.mjs` | Transcribe speech in an audio or video file into SRT or WebVTT subtitles (no ComfyUI needed) | Whisper large-v3 |
| `comfy-3d.mjs` | Image to a textured, game-ready GLB | Pixal3D or TRELLIS.2 |
| `comfy-decimate.mjs` | Cut a GLB down to a target triangle count (default 12k) and re-bake its textures | ComfyUI mesh nodes |

Run any of them with `--help` to see every option.

```bash
node comfy-image.mjs --prompt-file prompt.txt --out D:/tmp/fox.png
```

## Image prompts: the four elements, most important first

**A one-sentence prompt will not give you a good image.** Something like "a red fox in snow"
leaves the model to guess everything else, and you get a flat, generic picture. A good Z-Image
prompt covers four elements. **Put the most important content at the very beginning**: the model
gives more weight to the words that come first.

1. **Subject.** Be specific: who or what it is, pose, clothing, expression, materials and
   textures.
2. **Style.** Name the medium: oil painting, photography, 3D render, anime, ink painting, a film
   stock.
3. **Lighting and atmosphere.** For example golden hour, neon glow, soft window light, dramatic
   shadows, plus the mood and palette.
4. **Composition and quality.** For example close-up, wide-angle, shallow depth of field,
   centred composition. Use quality modifiers like "high detail" sparingly, two or three at most.

Example:

> A young red fox stands alert in fresh powder snow, its thick winter coat glowing copper against
> the white, with frost caught in the fur around its muzzle and ears. One front paw is lifted
> mid-step, and its amber eyes look just past the camera. It stands at the edge of a quiet birch
> forest, thin pale trunks fading into soft mist behind it.
>
> Wildlife photography, natural colour, as if shot on a full-frame camera. Warm, low sunrise
> light comes from the right and rims the fur with gold, while the shadows in the snow stay cool
> blue; the mood is calm and crisp, with fine snow drifting through the air. Low-angle shot at
> the fox's eye level, 200mm telephoto, shallow depth of field, the fox on the left third of the
> frame.

A realistic portrait can lead with the style instead, when the look matters most:

> Film grain, analog film texture, soft film lighting, Kodak Portra 400 style. Close-up shot of a
> young East Asian woman standing in a snowy outdoor scene, wearing a blue and white thick coat
> and a dark gray helmet, with dark long straight hair slightly messy in the wind, looking up
> with a slightly surprised expression, natural daylight, fresh and natural tones.

`comfy-image.mjs` warns when a prompt is under 50 words. It logs the warning to stderr and adds a
`"warning"` field to its JSON output, but it still renders the image.

### Text in the image

Z-Image can render readable English and Chinese text. To get it reliably:

- Wrap the text in straight double quotes: `"MORNING BLEND"`, `"新年快乐"`.
- Describe the lettering: serif, handwritten, neon, calligraphy, and so on.
- Keep it short. One word or a short phrase per image works best.

> Red Chinese New Year poster, with the four golden calligraphy characters "新年快乐" in the
> center, surrounded by plum blossoms and lanterns at the edges, traditional ink painting style.

### Pitfalls

- **Don't write negatives in the prompt.** "No people" can make people appear. Describe the
  empty scene you want instead (or use `--negative`).
- **Don't mix conflicting styles.** "Realistic anime watercolor 3D render" confuses the model.
  Pick one primary style.

Long prompts are awkward to quote on a command line, so pass them with `--prompt-file`, or pipe
them in with `--prompt -`.

## Transparent backgrounds and icons

`comfy-image.mjs --transparent` cuts the background out with BiRefNet and writes an RGBA PNG. It
works best when the prompt puts one subject on a plain, contrasting background. The same run
also saves the image before the cutout, background and all, next to it as `<name>.uncut.png`
(or wherever `--uncut` says), and the JSON result names it in `uncut`.

`comfy-icon.mjs` runs `comfy-image.mjs` with `--transparent` and a square size (`--size`, default
768). It adds nothing to the prompt, so write it like any other image prompt. Every other option
is passed through to `comfy-image.mjs`.

`comfy-cutout.mjs --image pose.png --out pose-cutout.png` does the same background removal on an
image that already exists, such as a `comfy-edit.mjs` result. It takes its nodes from
`comfy-zimage.json`, so it cuts out exactly as `--transparent` does.

The model is BiRefNet-v2 DIS5K (`birefnet_v2_dis5k_bf16.safetensors` from
[Comfy-Org/BiRefNet-v2](https://huggingface.co/Comfy-Org/BiRefNet-v2), in
`models/background_removal/`; it needs ComfyUI from 2026-12-06 or later). On test images it ran
as fast as BiRefNet v1 and cut out better: v1 punched holes in a pale cape on a light background,
and v2 kept thin spokes and loose hair strands cleaner. v2 is under Meta's DINOv3 license, not
MIT like v1. To go back to v1, set `bg_removal_name` in `comfy-zimage.json` to
`birefnet.safetensors`.

## 3D models: keep textures small

`comfy-3d.mjs` takes one image of a single object and writes a GLB. The background is removed
first. It then decimates the model to `--faces` triangles (default 9000) and bakes base colour,
metallic/roughness, ambient occlusion and normal maps at `--texture` pixels (default 512).

Texture size, not face count, decides how big the file is. A 9k-face mesh takes about 0.5 MB.
At 4096 the textures add about 11 MB, while at 1024 they add about 2 MB (half of that is the
normal map), and 512 cuts that by about four times again. Raise `--texture` only for a model
that will be seen close up.

## Decimating a GLB

`comfy-decimate.mjs` takes any GLB, for example one from Tripo or `comfy-3d`, and reduces it to
`--faces` triangles (default 12000):

```bash
node comfy-decimate.mjs --model "mecha robot.glb" --faces 12000 --out D:/tmp/mecha-12k.glb
```

Decimation throws away the UVs, so the low-poly is unwrapped again and its textures re-baked from
the original. Base colour, metallic and roughness are rendered from 20 views around the model and
projected back. The normal map and ambient occlusion are baked from the original's geometry, so
the lost detail still shades. Skip the occlusion bake with `--no-ao`. A model with no colour
texture comes back as geometry only.

ComfyUI cannot read meshopt-compressed or quantized GLBs, which Tripo and gltfpack write. The
tool unpacks them first with `glb-unpack.mjs`, which needs no dependencies. Draco-compressed
GLBs are refused, and so is an FBX file that was given a `.glb` name.

ComfyUI also keeps only the first material. Tripo often splits a model into dozens of parts, each
with its own textures. Without a fix, every part would be painted with part 0's texture. So
`glb-atlas.mjs` first merges the materials into one grid atlas and moves each part's UVs into its
cell. This needs ImageMagick (`magick` on PATH).

Most of the time goes into rendering the views. A 1.9M-triangle model took about 5.5 minutes at
the default `--texture 1024`.

## Music: tags drive the sound

`comfy-music.mjs` takes three things that matter most: the tags (`--prompt`), the tempo
(`--bpm`) and the lyrics (`--lyrics` or `--lyrics-file`).

**Tags do the heavy lifting.** Pass them as comma-separated tags and be specific about genre,
mood, texture, instruments and vocals: `"lo-fi hip-hop, mellow, vinyl crackle, rhodes piano, soft
drums, 75 BPM"` gives you far more than `"chill music"`. Put the tempo in the tags too, and set
`--bpm` to the same number (it defaults to 120).

### Instrumental

Let the tags drive it and set the lyrics to `[inst]`:

```bash
node comfy-music.mjs --prompt "lo-fi hip-hop, mellow, vinyl crackle, rhodes piano, soft drums, 75 BPM" \
  --bpm 75 --lyrics "[inst]" --duration 90
```

If vocals still creep in, add `no vocals` to the tags as well.

### Full vocal song with structure

Name the vocal in the tags, and write the lyrics with section markers (`[Verse]`, `[Chorus]`,
`[Bridge]`, `[Outro]`), each on its own line. Keep the meter of the lines in a section
consistent. A section can hold a short direction instead of lines to sing, as `[Bridge]` and
`[Outro]` do below. Multi-line lyrics are easiest to pass in a file. `song.txt`:

```text
[Verse]
Chalk on the palms, laces double-knotted
Morning on the ridge, the sun is rising
[Chorus]
We rise, we strike, we never fade out
We rise, we strike, we sing it loud
[Bridge]
Soft piano breakdown
[Outro]
Full band, fade
```

```bash
node comfy-music.mjs --prompt "indie pop, anthemic, electric guitar, driving drums, female vocal, 120 BPM" \
  --bpm 120 --lyrics-file song.txt --duration 120
```

### More tips

- **Other languages.** ACE-Step 1.5 sings in 50+ languages. Write the lyrics in the target
  language, name it in the tags (`"japanese vocal, j-pop"`), and pass `--language` (for example
  `--language ja`).
- **Draft short, then render long.** A 30-second piece renders in about 14 seconds, so iterate on
  the tags with `--duration 30` first. Each run prints its `seed` in the JSON output; pass it back
  with `--seed` to keep a result reproducible. Leave `--seed` out to explore variations.

## Speech: the reference clip is the prompt

`comfy-tts.mjs` copies the voice, and much of the delivery, from one reference clip
(`--voice`). Give the clip's exact transcript with `--voice-text`. With it, the model clones in
context and the match is close. Without it, only the timbre is kept, loosely.

```bash
node comfy-tts.mjs --voice larkin.ogg \
  --voice-text "Every night the house gets dimmer. Not the bulbs." \
  --text "The young man from the Cell was very polite." --out vo/line-07.ogg
```

- **Pick the clip for the delivery you want.** One speaker, 5–15 seconds, no music or echo. A
  tired, quiet clip gives tired, quiet lines.
- **It is slow.** It runs about 5× slower than real time on the RX 7900 (a 9-second line takes
  about 42 seconds), so split long texts into lines or paragraphs (at most 3000 characters per
  take).
- **Try a few seeds.** Takes vary; pass the `seed` from the JSON output back with `--seed` to
  keep one.
- **Output.** The default is Ogg Vorbis (mono, 24 kHz), which Godot plays; it needs ffmpeg on
  PATH. `--format flac`, `mp3` or `opus` (Ogg Opus) also work.
- **Setup.** ComfyUI needs the `flybirdxx/ComfyUI-Qwen-TTS` node pack and the
  `Qwen3-TTS-Tokenizer-12Hz` and `Qwen3-TTS-12Hz-1.7B-Base` models under `models/qwen-tts/`
  (plus `Qwen3-TTS-12Hz-1.7B-VoiceDesign` for `comfy-voice-design.mjs`). Add
  its Python packages by hand (`librosa soundfile accelerate tiktoken sox`). Its
  `requirements.txt` would replace the ROCm torch.

### A new voice: design it once, then clone it

`voices/` holds the reference voices: each folder has a clip, its exact transcript (`text.txt`)
and, for designed voices, the description they came from. To make a new one from words,
`comfy-voice-design.mjs` renders a few takes of a sample line, each a different speaker that fits
the description. Listen to them, then save the seed you like:

```bash
node comfy-voice-design.mjs --description-file princess.txt --takes 4
node comfy-voice-design.mjs --description-file princess.txt --seed 1234 --save princess_haughty
node comfy-tts.mjs --voice voices/princess_haughty/princess_haughty.flac \
  --voice-text-file voices/princess_haughty/text.txt --text "A dragon? How tiresome."
```

A seed reproduces its take exactly, so `--save` gives back the take you heard. Don't design
every line: each design call invents a new speaker, while cloning one saved clip keeps the
character's voice the same. Describe age, pitch, accent, pace and attitude, and write the
sample line in the character's usual mood, because the clone copies the reference's delivery.
For a very different mood (shouting, crying), save a second reference.

### A recorded voice: import it from LibriVox

`comfy-voice-import.mjs` takes voices from the Hugging Face dataset
[`RPGForgeAI/librivox-character-voices`](https://huggingface.co/datasets/RPGForgeAI/librivox-character-voices):
3,713 single-speaker clips with exact transcripts. Most are cut from LibriVox full-cast dramatic
readings, so they are volunteers acting a character (the haughty queen, the creaky old witch).
Those 3,300 clips are CC0. The other 413 are plain readers from LibriTTS-R and VCTK, which are
CC BY 4.0 and must be credited. Search the dataset's tags, then import the ids you like:

```bash
node comfy-voice-import.mjs --search --gender female --age old --style raspy
node comfy-voice-import.mjs --name lv_old_meg -- OY3p1f6x8ACfm_UOO_KKJ
```

Put the ids after `--`, because some start with `-`. Without `--name`, a voice is called
`lv_<character>`. The clips are home recordings, so each is cleaned with ffmpeg on import:
low rumble cut, noise reduced, harsh "s" sounds softened, loudness evened. This helps, but the
clones still sound less crisp than designed voices, because room echo and mic colour stay
(`--raw` skips the cleanup). Each folder gets `source.json` with the character, book, reader,
license, the dataset's description and tags, and the credit to give. The dataset's labels are
machine-made and sometimes wrong, and some clips run past 15 seconds. Please don't use the
clips to pass a clone off as the real reader.

A clip that turns out badly recorded goes into `comfy-voice-import-rejected.json` (its dataset
id, voice name and reason) when its voice folder is deleted: `--search` no longer shows it, and
importing it again needs `--force`.

### Finding a voice

`comfy-voices.mjs` prints every usable voice as one JSON line. For each voice it gives the
name, whether it was designed, the clip path and duration, the transcript, the description, and
`cloneArgs`, the arguments to pass to `comfy-tts`. Imported voices also carry `source`, the
contents of their `source.json`. A folder without a clip or a `text.txt` is listed under
`skipped` with the reason.

```bash
node comfy-voices.mjs                      # every voice
node comfy-voices.mjs --designed           # only designed voices
node comfy-voices.mjs --recorded           # only recorded (imported) voices
node comfy-voices.mjs --name princess_shy  # one voice; exit 2 if it does not exist
```

## Subtitles from audio

`comfy-subtitle.mjs` transcribes an audio or video file and writes the subtitles next to it:

```bash
node comfy-subtitle.mjs --audio talk.mp3                       # talk.srt
node comfy-subtitle.mjs --audio clip.mp4 --out subs/clip.vtt --language en
```

The spoken language is detected unless `--language` names it. `--hint "Valeretti, Pixal3D"` helps
with the spelling of names. Cues break at sentences, pauses and commas, with at most two lines of
42 characters (`--max-chars`, `--max-lines`). An existing subtitle file is only replaced with
`--force`, so hand corrections are safe.

- **Setup.** It needs `uv` on PATH, which installs `faster-whisper` in its own environment on the
  first run. Models come from the Hugging Face cache (`HF_HOME`) and are downloaded there if missing.
- **It runs on the CPU**, because faster-whisper has no AMD GPU support. That leaves the VRAM to
  ComfyUI, but large-v3 is slow: a 47-second clip took 78 seconds on the i5-11400. A smaller
  `--model` such as `base` is faster and makes more mistakes.
- **Two languages in one file.** Name the main one with `--language`, and put words of the other in
  `--hint`. In a Vietnamese lesson teaching English, "Vietnamese" came out as "VIẾT-NÂMÌS" until
  the hint listed it.
- **Check the text.** Whisper mishears strong accents and invented names, and tends to correct
  dialect ("I sees" became "I seize").

## Other prompts

`comfy-edit.mjs` prompts work differently. Describe the change you want and say what must stay
the same (see its `--help`). The default FLUX 3 model runs without BFL's prompt upsampler, so
spell the edit out in full. Name the object to replace and what replaces it, and which side or
hand things go on.

FLUX 3 Image Klein needs `flux3-image-klein-int8-convrot.safetensors` (diffusion_models),
`qwen3vl_4b_int8_convrot.safetensors` (text_encoders) and BFL's VAE saved as
`vae/flux3-vae.safetensors`. BFL names that file `flux2-vae.safetensors`, but it is not the
FLUX.2 VAE. All three come from the gated `black-forest-labs/flux-3-image-klein-comfy` repo on
Hugging Face.
