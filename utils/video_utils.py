import ffmpeg
from pydub import AudioSegment
from utils.ffmpeg_util import find_ffmpeg_executable
from utils.safe_print import safe_print

def merge_audio_chunks(audio_files):
    # Ensure data directory exists
    import os
    os.makedirs('data', exist_ok=True)

    if not audio_files:
        return None

    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        return None
    outpath = "data/final_translated.wav"
    try:
        # If there's only one file, just copy/convert it to the final path
        if len(audio_files) == 1:
            inp = ffmpeg.input(audio_files[0])
            out = ffmpeg.output(inp, outpath, ar=16000, ac=1, format='wav')
            out.run(cmd=ffmpeg_exe, overwrite_output=True)
            return outpath

        inputs = [ffmpeg.input(f) for f in audio_files]
        joined = ffmpeg.concat(*inputs, v=0, a=1)
        out = ffmpeg.output(joined, outpath, ar=16000)
        out.run(cmd=ffmpeg_exe, overwrite_output=True)
        return outpath
    except ffmpeg.Error as e:
        safe_print(f"Error merging audio chunks: {e}")
        return None

def sync_video_audio(video_path, audio_path):
    # Replace audio stream in video with provided audio_path
    output_path = video_path.replace(".mp4", "_output.mp4")
    try:
        # Detect if original has a video stream
        has_video = False
        try:
            info = ffmpeg.probe(video_path)
            has_video = any(s.get('codec_type') == 'video' for s in info.get('streams', []))
        except Exception:
            has_video = False

        if has_video:
            # Use ffmpeg to map the video stream from original and audio from new file
            in_video = ffmpeg.input(video_path)
            in_audio = ffmpeg.input(audio_path)
            out = ffmpeg.output(in_video.video, in_audio.audio, output_path, vcodec='copy', acodec='aac', strict='experimental')
        else:
            # Original is audio-only: create a simple color video matching audio duration
            from pydub import AudioSegment
            audio = AudioSegment.from_file(audio_path)
            duration = max(1, int(audio.duration_seconds))
            # Create a color video (black) via lavfi and mux with audio
            color_input = ffmpeg.input(f"color=size=1280x720:duration={duration}:rate=25:color=black", f='lavfi')
            in_audio = ffmpeg.input(audio_path)
            out = ffmpeg.output(color_input, in_audio, output_path, vcodec='libx264', acodec='aac', pix_fmt='yuv420p', shortest=None)
        # Supply explicit ffmpeg executable path on Windows to avoid CreateProcess errors
        ffmpeg_exe = find_ffmpeg_executable()
        if not ffmpeg_exe:
            return None
        out.run(cmd=ffmpeg_exe, overwrite_output=True)
        return output_path
    except ffmpeg.Error as e:
        safe_print(f"Error syncing video and audio: {e}")
        return None
