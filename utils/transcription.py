import logging
from faster_whisper import WhisperModel
import torch

# Reduce noisy prints from underlying libs
for lname in ("faster_whisper", "whisperx", "transformers"):
    try:
        logging.getLogger(lname).setLevel(logging.WARNING)
    except Exception:
        pass


def transcribe_chunks(chunk_files):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel("base", device=device)
    texts = []
    for chunk in chunk_files:
        # WhisperModel.transcribe returns generator-like result; keep it simple
        result, _ = model.transcribe(chunk)
        texts.append(" ".join([seg.text for seg in result]))
    return texts
