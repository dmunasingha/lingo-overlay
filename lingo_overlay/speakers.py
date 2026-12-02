"""Telling voices apart: "Voice 1", "Voice 2", ... for the chat log.

Each phrase is turned into a voice fingerprint (speaker embedding) by CAM++ from
3D-Speaker (Alibaba, Apache-2.0), run through sherpa-onnx (Apache-2.0). A phrase whose
fingerprint is close to a voice heard earlier gets that voice's label; otherwise it is a
new voice. Labels only last for this run: nothing about anyone's voice is saved.
"""

import os
import threading
import urllib.request
from pathlib import Path

import numpy as np

NAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{NAME}"


def ensure_model(root, log=print):
    """Return the local model path, downloading it once (~28 MB) if missing."""
    path = Path(root) / NAME
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"Voice model not found - downloading once from {URL}")
    part = path.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=30) as resp, open(part, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    os.replace(part, path)
    return path


class VoiceTracker:
    """Assigns a label to each phrase by comparing voice fingerprints.

    ``embed`` maps 16 kHz mono audio to a vector (injectable for tests). Phrases shorter
    than ``min_new_s`` are too short to fingerprint reliably: they may match a known voice
    but never start a new one ("?" instead).
    """

    def __init__(self, embed, threshold=0.5, min_new_s=1.0):
        self.embed = embed
        self.threshold = threshold
        self.min_new = int(min_new_s * 16000)
        self.voices = []  # [label, mean fingerprint (unit length), phrase count]

    def identify(self, audio):
        """Return (label, similarity) for the phrase; similarity is None for a new voice."""
        v = np.asarray(self.embed(audio), dtype=np.float32)
        v /= np.linalg.norm(v) + 1e-9
        best, score = None, -1.0
        for voice in self.voices:
            s = float(voice[1] @ v)
            if s > score:
                best, score = voice, s
        if best is not None and score >= self.threshold:
            label, mean, n = best
            n = min(n, 20)  # keep adapting a little: mics and game volume change
            mean = mean * n + v
            best[1] = mean / (np.linalg.norm(mean) + 1e-9)
            best[2] += 1
            return label, score
        if len(audio) < self.min_new:
            return "?", None
        label = f"Voice {len(self.voices) + 1}"
        self.voices.append([label, v, 1])
        return label, None


def load_voice_tracker(cfg, root, log=print):
    """VoiceTracker backed by CAM++, or None when off or unavailable."""
    if not cfg.speaker_id:
        return None
    try:
        import sherpa_onnx

        path = ensure_model(Path(root) / "models" / "speaker", log)
        ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(path), num_threads=1, provider="cpu"))
        lock = threading.Lock()

        def embed(audio):
            with lock:
                s = ext.create_stream()
                s.accept_waveform(16000, np.ascontiguousarray(audio, dtype=np.float32))
                s.input_finished()
                return ext.compute(s)

        log("Voice recognition: CAM++ (3D-Speaker, Apache-2.0)")
        return VoiceTracker(embed, threshold=cfg.speaker_threshold)
    except Exception as e:  # sherpa-onnx missing, download failed, ...: keep working
        log(f"Voice recognition unavailable ({e}).")
        return None
