from utils.pipeline import run_full_pipeline
import json


def _read_hf_token(path='huggingface.txt'):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except Exception:
        return None


if __name__ == '__main__':
    hf = _read_hf_token('huggingface.txt')
    if hf:
        masked = hf[:6] + '...' + hf[-4:]
        print(f"Using HuggingFace token: {masked}")
    else:
        print("No HuggingFace token found in huggingface.txt")
    # Use force_gtts=False to enable XTTS voice cloning
    # Test with the male voice video
    res = run_full_pipeline('data/videoplayback (4)_audio.wav', video_path='data/videoplayback (4).mp4', hf_token=hf, use_gender_ml=True, use_pitch_gender=True, target_language='en', force_gtts=False)

    # Print a concise per-chunk summary when available
    chunks = res.get('chunks') or []
    if chunks:
        print('\nPer-chunk summary:')
        for i, c in enumerate(chunks):
            spk = c.get('speaker') or f'speaker_{i}'
            gender = c.get('gender') or 'unknown'
            transcript = c.get('transcript') or ''
            translation = c.get('translation') or ''
            print(f"[{i}] {spk} ({gender}): {transcript!s} -> {translation!s}")
    else:
        print('No chunk metadata available; pipeline likely fell back to VAD or failed early.')

    # Basic alignment checks
    vfs = res.get('voice_files') or []
    if chunks and vfs:
        assert len(vfs) == len(chunks), f"voice_files ({len(vfs)}) != chunks ({len(chunks)})"

    print('\nFull result:')
    print(json.dumps(res, indent=2))
