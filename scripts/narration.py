# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["chatterbox-tts==0.1.7", "setuptools<81"]
# ///
"""Generate French narration while preserving the Musica video edit."""

import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

DELIVERY = Path(__file__).resolve().parents[1] / "delivery"
AUDIO = DELIVERY / "MUSICA_NARRATION.m4a"
VIDEO = DELIVERY / "MUSICA_DEMONSTRATION_TP.mp4"


def cues():
    with zipfile.ZipFile(AUDIO.with_suffix(".docx")) as doc:
        root = ElementTree.fromstring(doc.read("word/document.xml"))
    lines = iter(
        "".join(t.text or "" for t in p.findall(".//{*}t")).strip() for p in root.findall(".//{*}p")
    )
    end = 0
    for line in lines:
        match = re.match(r"\d+\s+(\d+):(\d+)\s+–\s+(\d+):(\d+)", line)
        if match:
            m, s, mm, ss = map(int, match.groups())
            start = 60 * m + s
            speech = next(lines, "")
            if start != end or not speech:
                raise ValueError(line)
            end = 60 * mm + ss
            yield (
                start or 2,
                end,
                speech.replace("MLflow", "ème elle flow").replace("GuitarSet", "Guitar Set"),
            )
    if end != 180:
        raise ValueError("Incomplete timing data")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def render(folder, model, save):
    parts = [folder / "intro.wav"]
    ffmpeg("-i", AUDIO, "-t", "2", "-af", "afade=t=out:st=1.95:d=0.05", parts[0])
    for i, (start, end, speech) in enumerate(list(cues()), 1):
        raw = folder / "raw.wav"
        for temperature in (0.7, 0.65, 0.6):
            wav = model.generate(speech, language_id="fr", temperature=temperature)
            duration = wav.shape[-1] / model.sr
            speed = max(1, duration / (end - start - 0.25))
            print(f"{i:02}  {duration:.2f}s  ×{speed:.2f}", flush=True)
            if speed <= 1.35 and duration >= (end - start) * 0.45:
                break
        else:
            raise ValueError(f"Unexpected duration for segment {i}")
        save(str(raw), wav.cpu(), model.sr)
        part = folder / f"{i}.wav"
        ffmpeg(
            "-i",
            raw,
            "-af",
            f"atempo={speed},loudnorm=I=-18:TP=-2:LRA=7,aresample=48000,asetpts=N/SR/TB,apad,atrim=end_sample={(end - start) * 48000}",
            "-ar",
            "48000",
            "-ac",
            "1",
            part,
        )
        parts.append(part)
    manifest = folder / "parts.txt"
    manifest.write_text("".join(f"file {p.name}\n" for p in parts))
    audio, video = folder / AUDIO.name, folder / VIDEO.name
    ffmpeg(
        "-f",
        "concat",
        "-i",
        manifest,
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-metadata:s:a:0",
        "language=fra",
        audio,
    )
    ffmpeg(
        "-i",
        VIDEO,
        "-i",
        audio,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c",
        "copy",
        "-metadata:s:a:0",
        "language=fra",
        "-movflags",
        "+faststart",
        video,
    )
    audio.replace(AUDIO)
    video.replace(VIDEO)


if __name__ == "__main__":
    import torch
    import torchaudio
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    torch.manual_seed(42)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    with tempfile.TemporaryDirectory(dir=DELIVERY) as tmp:
        render(Path(tmp), ChatterboxMultilingualTTS.from_pretrained(device=device), torchaudio.save)
