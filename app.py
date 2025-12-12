import streamlit as st
import sys
import logging

# On Windows the default console encoding can be cp1252 which raises
# UnicodeEncodeError when third-party libraries print non-ASCII text.
# Reconfigure stdout/stderr to UTF-8 where possible so prints from
# dependencies do not crash the process.
try:
    # Python 3.7+ provides reconfigure on stdio TextIOWrapper
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    # If reconfigure is not available, fall back silently
    pass

# Lower noisy loggers that sometimes print progress or non-ASCII text
for lname in ("faster_whisper", "transformers", "torchaudio", "whisperx"):
    try:
        logging.getLogger(lname).setLevel(logging.WARNING)
    except Exception:
        pass
from utils.audio_processing import download_youtube, extract_audio, split_chunks
from utils.diarization import diarize_audio
from utils.transcription import transcribe_chunks
from utils.translation import parallel_translate
from utils.voice_synthesis import synthesize_voice_chunks
from utils.video_utils import merge_audio_chunks, sync_video_audio

# optional gender detection
use_gender_detection = st.checkbox("Enable gender detection (pitch-based)", value=False)
use_gender_ml = st.checkbox("Use ML-based gender detection (recommended for accuracy)", value=True)

st.title("Multilingual Voice Translator & Cloner")

input_type = st.radio("Input Type", ["YouTube URL", "Upload File"])
source_language = st.selectbox("Source Language", ["auto", "en", "hi", "te", "kn", "ta"])
target_language = st.selectbox("Target Language", ["en", "hi", "te", "kn", "ta"])
hf_token = st.text_input("HuggingFace Token", type="password")
skip_diarization = st.checkbox("Skip diarization (use VAD/silence chunking)", value=False)
force_gtts = st.checkbox("Force gTTS synthesis (skip Coqui TTS)", value=False)

audio_path, video_path = None, None

if input_type == "YouTube URL":
    url = st.text_input("YouTube URL")
    if st.button("Download & Extract Audio") and url:
        video_path = download_youtube(url)
        audio_path = extract_audio(video_path)
        st.success("Video downloaded and audio extracted.")

elif input_type == "Upload File":
    uploaded = st.file_uploader("Upload Audio/Video", type=["mp4", "wav"])
    if uploaded:
        data_path = f"data/{uploaded.name}"
        with open(data_path, "wb") as f:
            f.write(uploaded.read())
        if uploaded.name.endswith(".mp4"):
            video_path = data_path
            audio_path = extract_audio(video_path)
        else:
            audio_path = data_path

if st.button("Run Full Pipeline") and audio_path:
    st.info("Processing started... This may take some time.")
    try:
        from utils.pipeline import run_full_pipeline
        res = run_full_pipeline(audio_path, video_path=video_path, hf_token=hf_token, use_gender_ml=use_gender_ml, use_pitch_gender=use_gender_detection, target_language=target_language, force_gtts=force_gtts)

        st.write("Pipeline results:")
        st.json({k: v for k, v in res.items() if k not in ('errors',)})
        if res.get('errors'):
            st.warning("Some steps produced warnings/errors; check logs.")
            st.write("Errors:", res.get('errors'))

        if res.get('final_audio'):
            if video_path and res.get('output_video'):
                st.video(res.get('output_video'))
                st.success("Translated video ready for download.")
            else:
                st.audio(res.get('final_audio'))
                st.success("Translated audio ready for download.")
        else:
            st.error("Pipeline did not produce final audio.")
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        st.error("An error occurred during processing. See traceback below.")
        st.text(tb)

