"""Speech recognition for comfy-subtitle.mjs — drives a whisper.cpp server over HTTP.

Not meant to be called by hand. Reads one JSON object of options on stdin; progress goes to
stderr; stdout gets one JSON object with the language, the duration and every word with its times.

The whisper.cpp server (ROCm build) transcribes on the GPU. Its verbose_json response has per-word
timestamps; the leading-space word text is kept so subtitle-cues.mjs can glue words back together.
Word timing is cleaned with ffmpeg silencedetect — the same fix faster-whisper's VAD used to give.
"""
import json
import os
import subprocess
import sys
import urllib.request
import uuid

DEFAULT_URL = "http://127.0.0.1:8080"

_LANG = {
    "english": "en", "vietnamese": "vi", "japanese": "ja", "chinese": "zh",
    "korean": "ko", "french": "fr", "german": "de", "spanish": "es",
    "portuguese": "pt", "russian": "ru", "italian": "it", "dutch": "nl",
    "polish": "pl", "turkish": "tr", "arabic": "ar", "hindi": "hi",
    "thai": "th", "indonesian": "id", "malay": "ms", "czech": "cs",
    "swedish": "sv", "finnish": "fi", "danish": "da", "norwegian": "no",
    "hungarian": "hu", "greek": "el", "hebrew": "he", "ukrainian": "uk",
    "romanian": "ro", "bulgarian": "bg", "croatian": "hr", "serbian": "sr",
    "slovak": "sk", "slovenian": "sl", "estonian": "et", "latvian": "lv",
    "lithuanian": "lt",
}


def log(message):
    print(message, file=sys.stderr, flush=True)


def speech_stretches(audio_path):
    """(start, end) seconds of each stretch of speech, cut at pauses of half a second."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", audio_path],
        capture_output=True, text=True)
    duration = float(probe.stdout.strip())
    ffmpeg = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", audio_path,
         "-af", "silencedetect=noise=-35dB:d=0.5", "-f", "null", "-"],
        capture_output=True, text=True)
    bounds = []
    for line in ffmpeg.stderr.splitlines():
        if "silence_start:" in line:
            bounds.append(float(line.split("silence_start:")[1].split()[0]))
        elif "silence_end:" in line:
            bounds.append(float(line.split("silence_end:")[1].split()[0]))
    stretches = []
    position = 0.0
    for index in range(0, len(bounds), 2):
        start = bounds[index]
        if start > position:
            stretches.append((position, start))
        position = bounds[index + 1] if index + 1 < len(bounds) else start
    if position < duration:
        stretches.append((position, duration))
    return stretches


def leave_silence(words, stretches):
    """Whisper often times the first word after a pause into the pause, next to the phrase before
    it. A word that lies mostly in silence moves to where speech starts again, if that is before
    the next word ends."""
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


def transcribe(options):
    url = options.get("url") or os.environ.get("COMFY_WHISPER_URL") or DEFAULT_URL
    boundary = uuid.uuid4().hex
    with open(options["audio"], "rb") as handle:
        data = handle.read()
    name = os.path.basename(options["audio"])
    fields = [
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode() + data,
        (
            f"\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="response_format"\r\n\r\n'
            "verbose_json\r\n"
        ).encode(),
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="language"\r\n\r\n'
            f"{options.get('language') or 'auto'}\r\n"
        ).encode(),
        f"--{boundary}--\r\n".encode(),
    ]
    request = urllib.request.Request(
        url + "/inference", data=b"".join(fields),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    options = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    log(f"transcribing {os.path.basename(options['audio'])} on the whisper server")
    response = transcribe(options)
    segments = response.get("segments") or []
    words = []
    for segment in segments:
        for word in segment.get("words") or []:
            words.append({
                "text": word["word"],
                "start": float(word["start"]),
                "end": float(word["end"]),
            })
    if not words:
        log("error: no speech found")
        sys.exit(1)
    detected = response.get("detected_language") or response.get("language")
    language = _LANG.get(detected, detected or "en")
    log(f"language {language}, {response.get('duration', 0):.1f}s of audio, {len(words)} words")
    if options.get("vad"):
        leave_silence(words, speech_stretches(options["audio"]))
    result = {
        "language": language,
        "languageProbability": round(float(response.get("detected_language_probability", 0.0)), 3),
        "duration": round(float(response.get("duration", 0.0)), 3),
        "words": words,
    }
    sys.stdout.buffer.write(json.dumps(result).encode("ascii"))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"error: {type(error).__name__}: {error}")
        sys.exit(1)
