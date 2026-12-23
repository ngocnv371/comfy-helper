# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["faster-whisper==1.2.1", "ctranslate2==4.7.1", "av==17.0.0"]
# ///
# av is pinned because newer PyAV dropped the metadata_errors argument that faster-whisper 1.2.1 passes.
"""Speech recognition for comfy-subtitle.mjs, which runs it through uv: not meant to be called by hand.

Reads one JSON object of options on stdin. Progress goes to stderr; stdout gets one JSON object with
the language, the duration and every word with its times.
"""
import json
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from faster_whisper import WhisperModel  # noqa: E402
from faster_whisper.audio import decode_audio  # noqa: E402
from faster_whisper.utils import download_model  # noqa: E402
from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: E402
from huggingface_hub.constants import HF_HUB_CACHE  # noqa: E402
from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: E402


SAMPLE_RATE = 16000


def log(message):
    print(message, file=sys.stderr, flush=True)


def find_model(name):
    """A model folder, else the copy in the Hugging Face cache, else a download into that cache."""
    if os.path.isdir(name):
        return name
    try:
        path = download_model(name, local_files_only=True)
        # An interrupted download can leave a snapshot without its weights.
        if os.path.isfile(os.path.join(path, "model.bin")):
            return path
    except LocalEntryNotFoundError:
        pass
    log(f"downloading the Whisper model {name} into {HF_HUB_CACHE} (first use only)")
    return download_model(name)


def speech_stretches(audio):
    """(start, end) in seconds of each stretch of speech, cut at pauses of half a second."""
    found = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500, speech_pad_ms=200))
    return [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in found]


def leave_silence(words, stretches):
    """Whisper often times the first word after a pause into the pause, next to the phrase before it.
    A word that lies mostly in silence moves to where speech starts again, if that is before the next word ends."""
    for index, word in enumerate(words):
        start, end = word["start"], word["end"]
        spoken = sum(max(0, min(end, b) - max(start, a)) for a, b in stretches)
        if spoken >= (end - start) / 2:
            continue
        resumed = next(((a, b) for a, b in stretches if a > start), None)
        following = words[index + 1] if index + 1 < len(words) else None
        if resumed is None or (following and resumed[0] >= following["end"]):
            continue
        word["start"] = resumed[0]
        word["end"] = min(resumed[0] + end - start, resumed[1])
        if following:
            following["start"] = max(following["start"], word["start"])
            word["end"] = min(word["end"], following["start"])


def main():
    options = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    audio = decode_audio(options["audio"], sampling_rate=SAMPLE_RATE)
    path = find_model(options["model"])
    log(f"loading {options['model']}")
    model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=options["threads"])
    segments, info = model.transcribe(
        audio,
        language=options["language"],
        # Unlike initial_prompt, which only reaches the first 30 seconds.
        hotwords=options["hint"],
        vad_filter=options["vad"],
        word_timestamps=True,
        # Feeding earlier text back in makes Whisper repeat itself on long files.
        condition_on_previous_text=False,
    )
    log(f"language {info.language} ({info.language_probability:.0%}), {info.duration:.1f}s of audio")
    words = []
    reported = 0
    for segment in segments:
        words += [{"text": w.word, "start": float(w.start), "end": float(w.end)} for w in segment.words or []]
        percent = int(100 * segment.end / info.duration) if info.duration else 100
        if percent >= reported + 10:
            reported = percent
            log(f"{min(percent, 100)}%")
    if options["vad"]:
        leave_silence(words, speech_stretches(audio))
    result = {
        "language": info.language,
        "languageProbability": round(float(info.language_probability), 3),
        "duration": round(float(info.duration), 3),
        "words": words,
    }
    sys.stdout.buffer.write(json.dumps(result).encode("ascii"))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"error: {type(error).__name__}: {error}")
        sys.exit(1)
