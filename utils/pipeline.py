from typing import Optional, List, Tuple, Dict, Any
from utils.safe_print import safe_print

def run_full_pipeline(audio_path: str,
                      video_path: Optional[str] = None,
                      hf_token: Optional[str] = None,
                      use_gender_ml: bool = False,
                      use_pitch_gender: bool = False,
                      target_language: str = 'en',
                      force_gtts: bool = False) -> Dict[str, Any]:
    """Run the end-to-end pipeline and return a dict with artifacts and logs.

    This function performs lazy imports of heavy dependencies and handles
    fallbacks gracefully. It will not raise on missing optional libraries;
    instead it includes notes in the returned 'errors' list.
    """
    results: Dict[str, Any] = {
        'segments': None,
        'speakers': None,
        'genders': None,
        'chunk_files': None,
        'transcripts': None,
        'translations': None,
        'voice_files': None,
        'final_audio': None,
        'output_video': None,
        'errors': []
    }

    # 1) Diarization
    try:
        from utils.diarization import diarize_audio
        segments, speakers = diarize_audio(audio_path, hf_token)
        results['segments'] = segments
        results['speakers'] = speakers
    except Exception as e:
        safe_print(f"Diarization failed: {e}")
        results['errors'].append(f"diarize:{e}")
        # fallback single segment
        from pydub import AudioSegment
        dur = AudioSegment.from_file(audio_path).duration_seconds
        segments, speakers = [(0.0, dur)], ['speaker_0']
        results['segments'] = segments
        results['speakers'] = speakers

    # 2) Gender detection
    genders = None
    if use_gender_ml:
        try:
            from utils.gender_ml import detect_genders_ml
            genders = detect_genders_ml(audio_path, segments)
            results['genders'] = genders
        except Exception as e:
            safe_print(f"ML gender detection failed, will try pitch-based: {e}")
            results['errors'].append(f"gender_ml:{e}")

    if genders is None and use_pitch_gender:
        try:
            from utils.gender_detection import detect_genders
            genders = detect_genders(audio_path, segments)
            results['genders'] = genders
        except Exception as e:
            safe_print(f"Pitch gender detection failed: {e}")
            results['errors'].append(f"gender_pitch:{e}")

    # 3) Split into chunks (VAD/silence based) for transcription
    # Prefer creating chunks using diarization segments so we keep speaker labels
    chunk_files = []
    chunk_speakers: List[str] = []
    try:
        # Lazy import heavy libs
        from pydub import AudioSegment
        import tempfile
        import os

        aud = AudioSegment.from_file(audio_path)
        tmpdir = tempfile.mkdtemp(prefix="chunks_")

        segs = results.get('segments') or []
        spks = results.get('speakers') or []
        
        # Store tmpdir at a higher scope for later use
        results['_tmpdir'] = tmpdir

        for i, seg in enumerate(segs):
            try:
                start, end = seg
                start_ms = int(max(0, start * 1000))
                end_ms = int(max(start_ms + 1, end * 1000))
                piece = aud[start_ms:end_ms]
                path = os.path.join(tmpdir, f"chunk_{i}.wav")
                # Ensure dir exists
                os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
                piece.export(path, format="wav")
                chunk_files.append(path)
                # map speaker label if available, else fallback
                speaker_label = spks[i] if i < len(spks) else f"speaker_{i}"
                chunk_speakers.append(speaker_label)
            except Exception:
                # skip bad segments but continue
                continue

        results['chunk_files'] = chunk_files
        # keep mapping for later stages
        results['chunk_speakers'] = chunk_speakers
        
        # Log speaker distribution
        from collections import Counter
        speaker_counts = Counter(chunk_speakers)
        safe_print(f"Speaker distribution: {dict(speaker_counts)}")
        
    except Exception as e:
        safe_print(f"Per-segment chunking failed: {e}")
        results['errors'].append(f"split_segment:{e}")
        # fallback to VAD-based splitting
        try:
            from utils.audio_processing import split_chunks
            chunk_files = split_chunks(audio_path)
            results['chunk_files'] = chunk_files
            # Assign default speaker labels when diarization unavailable
            chunk_speakers = ['speaker_0' for _ in chunk_files]
            results['chunk_speakers'] = chunk_speakers
        except Exception as e2:
            safe_print(f"Chunk splitting failed: {e2}")
            results['errors'].append(f"split:{e2}")
            chunk_files = []
            chunk_speakers = []

    # 4) Transcription per chunk
    try:
        from utils.transcription import transcribe_chunks
        transcripts = transcribe_chunks(chunk_files)
        results['transcripts'] = transcripts
        # keep transcripts aligned with chunk_speakers
        results['chunk_speakers'] = results.get('chunk_speakers', chunk_speakers)
    except Exception as e:
        safe_print(f"Transcription failed: {e}")
        results['errors'].append(f"transcribe:{e}")
        transcripts = ['' for _ in chunk_files]
        results['transcripts'] = transcripts

    # 5) Translation
    try:
        from utils.translation import parallel_translate
        translations = parallel_translate(transcripts, target_language)
        results['translations'] = translations
    except Exception as e:
        safe_print(f"Translation failed: {e}")
        results['errors'].append(f"translate:{e}")
        translations = transcripts
        results['translations'] = translations

    # 6) Voice synthesis
    try:
        from utils.voice_synthesis import synthesize_voice_chunks
        # synthesize per-chunk using chunk-level speaker labels and genders (if available)
        chunk_files = results.get('chunk_files') or []
        chunk_speakers = results.get('chunk_speakers') or []
        transcripts = results.get('transcripts') or []
        translations = results.get('translations') or transcripts
        chunk_genders = results.get('genders')

        # Validate alignment of parallel lists and truncate to minimal common length
        lengths = [len(translations), len(chunk_files), len(chunk_speakers)]
        if chunk_genders is not None:
            lengths.append(len(chunk_genders))
        min_len = min(lengths) if lengths else 0

        if any(l != min_len for l in lengths):
            results['errors'].append(f"alignment_mismatch: translations={len(translations)}, chunk_files={len(chunk_files)}, chunk_speakers={len(chunk_speakers)}, genders={len(chunk_genders) if chunk_genders is not None else 'None'} - truncating to {min_len}")

        # Truncate lists to min_len to keep alignment
        translations = translations[:min_len]
        chunk_files_trunc = chunk_files[:min_len]
        chunk_speakers = chunk_speakers[:min_len]
        if chunk_genders is not None:
            chunk_genders = chunk_genders[:min_len]

        # Build unified per-chunk metadata to reduce index fragility
        segs = results.get('segments') or []
        chunks = []
        for i in range(min_len):
            start, end = (None, None)
            if i < len(segs):
                try:
                    start, end = segs[i]
                except Exception:
                    start, end = (None, None)
            chunks.append({
                'file': chunk_files_trunc[i],
                'start': start,
                'end': end,
                'speaker': chunk_speakers[i] if i < len(chunk_speakers) else None,
                'gender': chunk_genders[i] if (chunk_genders is not None and i < len(chunk_genders)) else None,
                'transcript': transcripts[i] if i < len(transcripts) else '',
                'translation': translations[i] if i < len(translations) else '',
                'voice_file': None
            })
        results['chunks'] = chunks

        # Compute a stable gender per speaker using majority vote across chunks
        try:
            from collections import Counter, defaultdict
            speaker_votes: Dict[str, Counter] = defaultdict(Counter)
            for c in results.get('chunks', []):
                spk = c.get('speaker') or 'speaker_0'
                g = c.get('gender') or 'unknown'
                speaker_votes[spk][g] += 1

            speaker_genders: Dict[str, str] = {}
            for spk, counter in speaker_votes.items():
                # Prefer the most common non-'unknown' label; fall back to 'unknown'
                items = [(g, n) for g, n in counter.items() if g and g != 'unknown']
                if items:
                    # pick label with highest count
                    chosen = max(items, key=lambda x: x[1])[0]
                else:
                    # all votes unknown or absent
                    chosen = 'unknown'
                speaker_genders[spk] = chosen

            # Store speaker->gender map and apply smoothed gender to each chunk
            results['speaker_genders'] = speaker_genders
            for c in results.get('chunks', []):
                spk = c.get('speaker') or 'speaker_0'
                c['gender'] = speaker_genders.get(spk, 'unknown')

            # Build the final chunk_genders list aligned with chunks order
            chunk_genders_final = [c.get('gender') for c in results.get('chunks', [])]
        except Exception:
            # On any error, fall back to original chunk_genders (may be None)
            chunk_genders_final = chunk_genders
            results['speaker_genders'] = {}

        # Create aggregated speaker reference files for better cloning
        # This is CRITICAL for voice identity preservation
        chunk_ref_files = []
        speaker_ref_paths = {}
        try:
            from pydub import AudioSegment
            from collections import defaultdict
            
            # Get tmpdir from results or create new one
            tmpdir = results.get('_tmpdir')
            if not tmpdir:
                import tempfile
                tmpdir = tempfile.mkdtemp(prefix="speaker_refs_")
            
            # Group ALL chunks by speaker
            speaker_chunks = defaultdict(list)
            for i, spk in enumerate(chunk_speakers):
                if i < len(chunk_files_trunc) and os.path.exists(chunk_files_trunc[i]):
                    speaker_chunks[spk].append(chunk_files_trunc[i])
            
            safe_print(f"Creating voice profiles for {len(speaker_chunks)} unique speakers...")
            
            # Create merged audio for each speaker (up to 30 seconds for quality cloning)
            for spk, files in speaker_chunks.items():
                if not files: 
                    continue
                    
                merged = AudioSegment.empty()
                for f in files:
                    try:
                        seg = AudioSegment.from_file(f)
                        merged += seg
                        # 30 seconds is optimal for XTTS cloning
                        if len(merged) > 30000:
                            break
                    except Exception as ef:
                        safe_print(f"Error loading {f}: {ef}")
                
                if len(merged) > 0:
                    ref_path = os.path.join(tmpdir, f"ref_{spk}.wav")
                    merged.export(ref_path, format="wav")
                    speaker_ref_paths[spk] = ref_path
                    safe_print(f"  - {spk}: {len(merged)/1000:.1f}s of reference audio")
                
            # Map speaker reference files back to each chunk
            for spk in chunk_speakers:
                chunk_ref_files.append(speaker_ref_paths.get(spk))
            
            results['speaker_ref_paths'] = speaker_ref_paths
                
        except Exception as e:
            safe_print(f"Failed to create speaker refs: {e}")
            import traceback
            traceback.print_exc()
            chunk_ref_files = None

        # Call synthesizer with explicit chunk file paths so TTS cloning can use them
        safe_print(f"Starting voice synthesis for {len(translations)} chunks...")
        voice_files = synthesize_voice_chunks(
            translations, 
            chunk_speakers or results.get('speakers', []), 
            target_language, 
            force_gtts=force_gtts, 
            genders=chunk_genders_final, 
            chunk_files=chunk_files_trunc,
            speaker_refs=chunk_ref_files
        )
        results['voice_files'] = voice_files

        # attach voice files back to chunk metadata
        for i, vf in enumerate(voice_files):
            if i < len(results.get('chunks', [])):
                results['chunks'][i]['voice_file'] = vf
    except Exception as e:
        safe_print(f"Synthesis failed: {e}")
        results['errors'].append(f"synth:{e}")
        results['voice_files'] = []

    # 7) Merge audio
    try:
        from utils.video_utils import merge_audio_chunks
        final_audio = merge_audio_chunks(results['voice_files'] or [])
        results['final_audio'] = final_audio
    except Exception as e:
        safe_print(f"Merging audio failed: {e}")
        results['errors'].append(f"merge:{e}")

    # 8) If video provided, sync
    if video_path and results.get('final_audio'):
        try:
            from utils.video_utils import sync_video_audio
            out = sync_video_audio(video_path, results['final_audio'])
            results['output_video'] = out
        except Exception as e:
            safe_print(f"Syncing audio/video failed: {e}")
            results['errors'].append(f"sync:{e}")

    return results
