from typing import List, Tuple
import torch
import librosa
import numpy as np
from utils.safe_print import safe_print

# Global cache for the model to avoid reloading
_GENDER_MODEL = None
_GENDER_EXTRACTOR = None

def load_gender_model():
    global _GENDER_MODEL, _GENDER_EXTRACTOR
    if _GENDER_MODEL is None:
        from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
        model_name = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
        safe_print(f"Loading gender detection model: {model_name}...")
        _GENDER_EXTRACTOR = AutoFeatureExtractor.from_pretrained(model_name)
        _GENDER_MODEL = AutoModelForAudioClassification.from_pretrained(model_name)

def detect_genders_ml(audio_path: str, segments: List[Tuple[float, float]]):
    """
    Detect gender using a pre-trained Wav2Vec2 model (alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech).
    This is much more accurate than embedding norm heuristics.
    """
    global _GENDER_MODEL, _GENDER_EXTRACTOR
    try:
        load_gender_model()
        
        # Load audio at 16kHz (required by the model)
        # librosa.load returns (audio_array, sr)
        y, sr = librosa.load(audio_path, sr=16000)
        
        safe_print(f"Gender detection: Processing {len(segments)} segments from {len(y)/sr:.1f}s audio")
        
        labels = []
        for start, end in segments:
            try:
                # Extract segment
                start_sample = int(start * sr)
                end_sample = int(end * sr)
                
                # Boundary checks
                if start_sample < 0: start_sample = 0
                if end_sample > len(y): end_sample = len(y)
                
                segment_audio = y[start_sample:end_sample]
                
                # Skip very short segments (< 0.5s) to avoid noise
                if len(segment_audio) < sr * 0.5:
                    labels.append('unknown')
                    continue
                
                # Limit segment to 30 seconds max for memory efficiency
                max_samples = sr * 30
                if len(segment_audio) > max_samples:
                    segment_audio = segment_audio[:max_samples]

                # Prepare input
                inputs = _GENDER_EXTRACTOR(
                    segment_audio, 
                    sampling_rate=16000, 
                    return_tensors="pt", 
                    padding=True
                )
                
                # Inference
                with torch.no_grad():
                    logits = _GENDER_MODEL(**inputs).logits
                
                # Get label with confidence
                probs = torch.softmax(logits, dim=-1)
                predicted_id = torch.argmax(logits, dim=-1).item()
                confidence = probs[0][predicted_id].item()
                label = _GENDER_MODEL.config.id2label[predicted_id] # 'male' or 'female'
                
                safe_print(f"  Segment {start:.1f}s-{end:.1f}s: {label} ({confidence*100:.1f}%)")
                labels.append(label)
            except Exception as e:
                safe_print(f"Error processing segment {start}-{end}: {e}")
                labels.append('unknown')
        
        # Cleanup to free memory (crucial for low-RAM environments)
        del _GENDER_MODEL
        del _GENDER_EXTRACTOR
        _GENDER_MODEL = None
        _GENDER_EXTRACTOR = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
            
        return labels

    except Exception as e:
        safe_print(f"Gender ML model failed: {e}")
        # Fallback to pitch-based
        try:
            from utils.gender_detection import detect_genders as pitch_detect
            return pitch_detect(audio_path, segments)
        except Exception:
            # as last resort, return unknowns
            return ['unknown' for _ in segments]
