import os
import shutil
import pathlib
from utils.safe_print import safe_print

# Monkey-patch pathlib to use copy instead of symlink on Windows
# This fixes [WinError 1314] when not running as Admin
def no_symlink(self, target, target_is_directory=False):
    if os.path.exists(self):
        if os.path.isdir(self):
            shutil.rmtree(self)
        else:
            os.remove(self)
    
    if os.path.isdir(target):
        shutil.copytree(target, self)
    else:
        shutil.copy2(target, self)

pathlib.Path.symlink_to = no_symlink


def diarize_audio(audio_path, hf_token=None):
    """
    Run speaker diarization using pyannote. If no HuggingFace token is provided,
    or if the pretrained model cannot be downloaded (auth error), fall back to a
    single-segment diarization so the pipeline can continue.
    Returns: (segments, speakers)
    """
    # If no token provided, skip heavy diarization and use VAD fallback
    if not hf_token:
        safe_print("No HuggingFace token provided; falling back to VAD-based segmentation.")
        try:
            from pydub import AudioSegment
            from pydub.silence import detect_nonsilent
            
            audio = AudioSegment.from_file(audio_path)
            # Use adaptive threshold (dBFS - 16) and shorter silence (300ms) for better granularity
            thresh = audio.dBFS - 16
            nonsilent_ranges = detect_nonsilent(audio, min_silence_len=300, silence_thresh=thresh)
            
            if not nonsilent_ranges:
                return [(0.0, audio.duration_seconds)], ["speaker_0"]
            
            segments = []
            speakers = []
            for i, (start_ms, end_ms) in enumerate(nonsilent_ranges):
                segments.append((start_ms / 1000.0, end_ms / 1000.0))
                speakers.append(f"segment_{i}")
            return segments, speakers
        except Exception as e:
            safe_print(f"VAD fallback failed ({e}); returning single segment.")
            # Use the built-in wave module to determine duration for WAV files
            try:
                import wave
                import contextlib
                with contextlib.closing(wave.open(audio_path, 'r')) as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    duration = frames / float(rate) if rate else 0.0
            except Exception:
                duration = 0.0
            return [(0.0, duration)], ["speaker_0"]

    try:
        # Lazy import heavy dependencies only when diarization is requested
        from pyannote.audio import Pipeline
        import torch

        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization", use_auth_token=hf_token
        )
        pipeline.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        diarization = pipeline(audio_path)
        segments = [(turn.start, turn.end) for turn, _, _ in diarization.itertracks(yield_label=True)]
        speakers = [spk for _, _, spk in diarization.itertracks(yield_label=True)]
        return segments, speakers
    except Exception as e:
        # Most common cause here is HF auth error; fall back to a VAD-based segmentation
        safe_print(f"Speaker diarization failed ({e}); falling back to VAD-based segmentation.")
        try:
            from pydub import AudioSegment
            from pydub.silence import detect_nonsilent
            
            # Load audio
            audio = AudioSegment.from_file(audio_path)
            
            # Detect non-silent chunks (min_silence_len=300ms, silence_thresh=dBFS-16)
            # Returns list of [start_ms, end_ms]
            thresh = audio.dBFS - 16
            nonsilent_ranges = detect_nonsilent(audio, min_silence_len=300, silence_thresh=thresh)
            
            if not nonsilent_ranges:
                # If no speech detected, return full duration
                return [(0.0, audio.duration_seconds)], ["speaker_0"]
            
            segments = []
            speakers = []
            for i, (start_ms, end_ms) in enumerate(nonsilent_ranges):
                segments.append((start_ms / 1000.0, end_ms / 1000.0))
                # Assign a unique speaker ID to each segment so gender detection runs independently
                speakers.append(f"segment_{i}")
                
            return segments, speakers
            
        except Exception as e2:
            safe_print(f"VAD fallback failed ({e2}); returning single segment.")
            try:
                import wave
                import contextlib
                with contextlib.closing(wave.open(audio_path, 'r')) as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    duration = frames / float(rate) if rate else 0.0
            except Exception:
                duration = 0.0
            return [(0.0, duration)], ["speaker_0"]
