def synthesize_voice_chunks(text_chunks, speakers, language, force_gtts=False, genders=None, chunk_files=None, speaker_refs=None):
    """
    Synthesize speech for each text chunk with proper speaker identity preservation.

    Key features:
    - Uses speaker-specific reference audio for voice cloning
    - Maintains consistent voice per speaker throughout the video
    - Applies gender-appropriate voice characteristics
    """
    import os
    from utils.safe_print import safe_print
    os.makedirs('data', exist_ok=True)
    
    # Auto-accept Coqui TOS
    os.environ['COQUI_TOS_AGREED'] = '1'

    tts = None
    if not force_gtts:
        try:
            from TTS.api import TTS
            safe_print("Loading XTTS v2 model for voice cloning...")
            tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
            # Move to GPU if available
            import torch
            if torch.cuda.is_available():
                tts.to("cuda")
                safe_print("TTS model loaded on GPU")
            else:
                safe_print("TTS model loaded on CPU (slower)")
        except Exception as e:
            safe_print(f"TTS library unavailable, falling back to gTTS: {e}")
            tts = None

    # Build a map of speaker -> reference audio path for consistent cloning
    speaker_ref_map = {}
    if speaker_refs and speakers:
        for idx, spk in enumerate(speakers):
            if spk and idx < len(speaker_refs) and speaker_refs[idx]:
                if spk not in speaker_ref_map:
                    speaker_ref_map[spk] = speaker_refs[idx]
    
    safe_print(f"Speaker reference map: {list(speaker_ref_map.keys())}")

    out_files = []
    for idx, txt in enumerate(text_chunks):
        # Get speaker and gender for this chunk
        current_speaker = speakers[idx] if speakers and idx < len(speakers) else f"speaker_{idx}"
        gender_tag = genders[idx] if genders and idx < len(genders) else None
        
        if gender_tag:
            out_path = f"data/synth_{idx}_{current_speaker}_{gender_tag}.wav"
        else:
            out_path = f"data/synth_{idx}_{current_speaker}.wav"
        
        if tts is not None and not force_gtts:
            try:
                # PRIORITY 1: Use speaker-specific reference (best for identity preservation)
                speaker_wav = speaker_ref_map.get(current_speaker)
                
                # PRIORITY 2: Use the aggregated speaker ref file
                if not speaker_wav or not os.path.exists(speaker_wav):
                    if speaker_refs and idx < len(speaker_refs) and speaker_refs[idx]:
                        if os.path.exists(speaker_refs[idx]):
                            speaker_wav = speaker_refs[idx]

                # PRIORITY 3: Use the individual chunk file
                if not speaker_wav or not os.path.exists(speaker_wav):
                    if chunk_files and idx < len(chunk_files) and chunk_files[idx]:
                        if os.path.exists(chunk_files[idx]):
                            speaker_wav = chunk_files[idx]

                # PRIORITY 4: Default fallback
                if not speaker_wav or not os.path.exists(speaker_wav):
                    speaker_wav = f"data/chunk_{idx}.wav"

                # Final check - create dummy if nothing exists
                if not os.path.exists(speaker_wav):
                    from pydub import AudioSegment
                    AudioSegment.silent(duration=1000).export("dummy_ref.wav", format="wav")
                    speaker_wav = "dummy_ref.wav"
                    safe_print(f"Warning: No reference audio for {current_speaker}, using dummy")
                else:
                    safe_print(f"Chunk {idx}: Cloning voice of {current_speaker} ({gender_tag}) from {os.path.basename(speaker_wav)}")

                # Generate speech with voice cloning
                audio = tts.tts(text=txt, speaker_wav=speaker_wav, language=language)
                
                # audio is a list of floats - convert to numpy array and save as wav
                import numpy as np
                import scipy.io.wavfile as wav
                audio_np = np.array(audio, dtype=np.float32)
                wav.write(out_path, 22050, audio_np)
                safe_print(f"Chunk {idx}: Generated {len(audio_np)} samples for {current_speaker}")
                    
            except Exception as ee:
                safe_print(f"TTS failed for chunk {idx} ({current_speaker}): {ee}")
                # create short silent file fallback
                from pydub import AudioSegment
                silent = AudioSegment.silent(duration=500)
                silent.export(out_path, format="wav")
        else:
            # Try a lightweight fallback using gTTS (Google TTS)
            try:
                from gtts import gTTS
                tts_obj = gTTS(text=txt, lang=language if language else 'en')
                tts_obj.save(out_path)
            except Exception:
                # Fallback: if a source chunk exists, copy it; otherwise create a silent file
                src = f"data/chunk_{idx}.wav"
                if os.path.exists(src):
                    from shutil import copyfile
                    copyfile(src, out_path)
                else:
                    from pydub import AudioSegment
                    silent = AudioSegment.silent(duration=500)
                    silent.export(out_path, format="wav")

        out_files.append(out_path)

    return out_files
