import yt_dlp
import ffmpeg
import os
from pydub import AudioSegment, silence
# imageio_ffmpeg provides a reliable ffmpeg executable path on many platforms.
# Make it optional to avoid import-time failures if the package isn't installed.
try:
    from utils.ffmpeg_util import find_ffmpeg_executable
except Exception:
    def get_ffmpeg_exe():
        # Fall back to a generic 'ffmpeg' command; if not available at runtime
        # the ffmpeg.run call will raise a clearer error.
        return 'ffmpeg'
from utils.safe_print import safe_print

def download_youtube(url):
    """
    Downloads a YouTube video and saves it to the data directory.
    """
    try:
        # Ensure data directory exists
        os.makedirs('data', exist_ok=True)

        ydl_opts = {
            'outtmpl': 'data/%(id)s.%(ext)s',
            'quiet': True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            return ydl.prepare_filename(info)
    except Exception as e:
        safe_print(f"Error downloading YouTube video: {e}")
        return None

def extract_audio(video_path):
    """
    Extracts audio from a given video file and saves it as a WAV file.
    Audio is converted to mono (1 channel) and sampled at 16 kHz.
    """
    # Output audio path: same name as video + "_audio.wav"
    outpath = os.path.splitext(video_path)[0] + "_audio.wav"
    # Ensure output directory exists
    out_dir = os.path.dirname(outpath) or '.'
    os.makedirs(out_dir, exist_ok=True)

    # Resolve ffmpeg executable path once at runtime
    ffmpeg_path = find_ffmpeg_executable()
    if not ffmpeg_path:
        # Helper already printed a message; return None to signal failure
        return None

    # Check if input video exists
    if not os.path.exists(video_path):
        safe_print(f"Error: Video file not found -> {video_path}")
        return None

    try:
        # Run ffmpeg command to extract audio
        (
            ffmpeg
            .input(video_path)
            .output(outpath, ac=1, ar=16000)
            .run(cmd=ffmpeg_path, overwrite_output=True, quiet=False)
        )
        safe_print(f"Audio extracted successfully: {outpath}")
        return outpath

    except ffmpeg.Error as e:
        safe_print(f"FFmpeg error: {e}")
        return None
    except Exception as e:
        safe_print(f"Unexpected error: {e}")
        return None

def split_chunks(audio_path):
    audio = AudioSegment.from_wav(audio_path)
    chunks = silence.split_on_silence(
        audio,
        min_silence_len=500,
        silence_thresh=audio.dBFS-14,
        keep_silence=500
    )
    
    chunk_paths = []
    for i, chunk in enumerate(chunks):
        path = f"data/chunk_{i}.wav"
        # Ensure data directory exists before exporting chunk
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        chunk.export(path, format="wav")
        chunk_paths.append(path)
    return chunk_paths
