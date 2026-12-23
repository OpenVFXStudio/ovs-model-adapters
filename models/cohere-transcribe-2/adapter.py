"""Cohere Transcribe 2 for OVS's captions: what is said, with the time of every word.

The model and its word times are those of `transformers` (cohere_asr_v2). Long sound is cut here, in quiet places, so that
an hour of it needs no more memory than a minute.
"""

from __future__ import annotations

import re

import numpy as np
import torch

REPO = "CohereLabs/cohere-transcribe-2.0"
RATE = 16000
#: The longest piece heard at once, and how far back from its end a quiet place is looked for (seconds).
PIECE, LOOK_BACK = 29, 8
#: More tokens a second than anybody says: where it would only be going round in circles.
MOST_A_SECOND = 14
#: The same words four times and more, one after the other: heard once, then said again by the model.
CIRCLE = re.compile(r"(.{6,120}?)\1{3,}", re.S)


def pieces(sound: np.ndarray) -> list[tuple[int, int]]:
    """Where the sound is cut: at the quietest tenth of a second before each piece gets too long."""
    out, at, step = [], 0, RATE // 10
    while len(sound) - at > PIECE * RATE:
        a = at + (PIECE - LOOK_BACK) * RATE
        part = sound[a : at + PIECE * RATE]
        part = part[: len(part) // step * step].reshape(-1, step)
        cut = a + int((part**2).mean(1).argmin()) * step + step // 2
        out.append((at, cut))
        at = cut
    out.append((at, len(sound)))
    return out


def timed(text: str, words: list[dict]) -> list[dict]:
    """The text cut into words with their times. The model gives no time to marks and to some characters: those go with
    the word before them, so that nothing of the text is lost."""
    found, at = [], 0
    for w in words:
        i = text.find(w["text"], at)
        if i >= 0:
            found.append((i, w["timestamp"]))
            at = i + len(w["text"])
    out, space = [], ""
    for n, (i, (start, end)) in enumerate(found):
        part = text[i if n else 0 : found[n + 1][0] if n + 1 < len(found) else len(text)]
        out.append({"text": space + part.strip(), "start": float(start), "end": float(end)})
        space = part[len(part.rstrip()) :]
    return out


def spaced(before: str, after: str) -> bool:
    """Whether two pieces' texts want a space between them: Japanese and Chinese have none."""
    return not any("\u3000" <= c <= "\u9fff" or "\uf900" <= c <= "\uffef" for c in before[-1:] + after[:1])


def together(dev: str) -> int:
    """Pieces heard at once: 6 take 6.5 GB of a card's memory, 1 takes 5.2."""
    if dev != "cuda":
        return 1
    return 6 if torch.cuda.get_device_properties(0).total_memory > 9e9 else 1


def load(dev: str):
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

    from ovs_engine.util import dtype, model_dir

    files = model_dir(REPO)
    net = CohereAsrV2ForConditionalGeneration.from_pretrained(files, dtype=dtype()).to(dev)
    net.generation_config.max_length = None  # each call says how much
    return AutoProcessor.from_pretrained(files), net.train(False)


def hear(processor, net, parts: list[np.ndarray], language: str | None) -> list[list[dict]]:
    """The words of each part, in seconds from its start."""
    asked = processor.apply_transcription_request(parts, language=language).to(net.device, dtype=net.dtype)
    most = int(max(len(p) for p in parts) / RATE * MOST_A_SECOND) + 32
    said = net.generate(**asked, max_new_tokens=most, return_alignment_logits=True)
    texts = [CIRCLE.sub(r"\1", t) for t in processor.decode(said.sequences, skip_special_tokens=True)]
    marks = processor.align_word_timestamps(texts, said.alignment_logits, asked["attention_mask"], language=language)
    return [timed(t, m["chunks"]) for t, m in zip(texts, marks)]


def generate(inputs, out, report):  # noqa: ARG001 - writes no files
    from ovs_engine.runners.asr import lines
    from ovs_engine.util import device, read_audio_16k

    sound = read_audio_16k(inputs["audio"]["path"])
    if not sound.size:
        raise RuntimeError("That clip has no sound to caption.")
    language = inputs.get("language") or "auto"
    report.progress(0.05)
    dev = device()
    processor, net = load(dev)
    report.progress(0.2)
    cuts, many, words = pieces(sound), together(dev), []
    with torch.inference_mode():
        for n in range(0, len(cuts), many):
            group = cuts[n : n + many]
            heard = hear(processor, net, [sound[a:b] for a, b in group], None if language == "auto" else language)
            for (a, _), said in zip(group, heard):
                if words and said and spaced(words[-1]["text"], said[0]["text"]):
                    said[0]["text"] = " " + said[0]["text"]
                words += [{**w, "start": w["start"] + a / RATE, "end": w["end"] + a / RATE} for w in said]
            report.progress(0.2 + 0.8 * min(1.0, (n + many) / len(cuts)))
    return {"kind": "captions", "segments": lines(words)}
