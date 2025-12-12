import ffmpeg
import os
import logging
from typing import Optional, Tuple
from pathlib import Path
from utils.safe_print import safe_print

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class AudioExtractionError(Exception):
    """Custom exception for audio extraction errors"""
    pass

def get_ffmpeg_path() -> str:
    """
    Get FFmpeg path from environment variable or default Windows location
    """
    # Try to get from environment variable first
    ffmpeg_path = os.getenv('FFMPEG_PATH')
    if ffmpeg_path and os.path.exists(ffmpeg_path):
        return ffmpeg_path
    
    # Try imageio_ffmpeg which bundles ffmpeg
    try:
        import imageio_ffmpeg
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        if ffmpeg_path and os.path.exists(ffmpeg_path):
            return ffmpeg_path
    except ImportError:
        pass
    
    # Check if ffmpeg is in PATH (suppress output)
    import subprocess
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        if result.returncode == 0:
            return "ffmpeg"
    except Exception:
        pass
    
    # Check default Windows location
    default_path = r"C:\ffmpeg\bin\ffmpeg.exe"
    if os.path.exists(default_path):
        return default_path
    
    raise AudioExtractionError("FFmpeg not found. Please install FFmpeg and set FFMPEG_PATH environment variable or add to system PATH")

def validate_video_file(video_path: str) -> Tuple[bool, Optional[str]]:
    """
    Validate the video file exists and is a supported format
    Returns: (is_valid, error_message)
    """
    if not os.path.exists(video_path):
        return False, f"Video file not found: {video_path}"
    
    # Check if file is a video by extension
    supported_formats = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    if not any(video_path.lower().endswith(fmt) for fmt in supported_formats):
        return False, f"Unsupported video format. Supported formats: {', '.join(supported_formats)}"
    
    # Check if output directory is writable
    output_dir = os.path.dirname(video_path)
    if not os.access(output_dir, os.W_OK):
        return False, f"Output directory is not writable: {output_dir}"
    
    return True, None

def extract_audio(
    video_path: str,
    channels: int = 1,
    sample_rate: int = 16000,
    output_format: str = 'wav'
) -> Optional[str]:
    """
    Extracts audio from a given video file with configurable parameters.
    
    Args:
        video_path: Path to the input video file
        channels: Number of audio channels (default: 1 for mono)
        sample_rate: Audio sample rate in Hz (default: 16000)
        output_format: Output audio format (default: 'wav')
        
    Returns:
        str: Path to the extracted audio file if successful, None otherwise
        
    Raises:
        AudioExtractionError: If there's an error during audio extraction
    """
    try:
        # Validate input file
        is_valid, error_msg = validate_video_file(video_path)
        if not is_valid:
            logger.error(error_msg)
            raise AudioExtractionError(error_msg)

        # Get FFmpeg path
        ffmpeg_path = get_ffmpeg_path()
        
        # Prepare output path
        outpath = f"{os.path.splitext(video_path)[0]}_audio.{output_format}"
        
        # Run ffmpeg command to extract audio
        (
            ffmpeg
            .input(video_path)
            .output(outpath, ac=channels, ar=sample_rate)
            .run(cmd=ffmpeg_path, overwrite_output=True, capture_stderr=True)
        )
        
        logger.info(f"Audio extracted successfully: {outpath}")
        return outpath

    except ffmpeg.Error as e:
        error_message = f"FFmpeg error: {e.stderr.decode() if e.stderr else str(e)}"
        logger.error(error_message)
        raise AudioExtractionError(error_message)
    except Exception as e:
        error_message = f"Unexpected error: {str(e)}"
        logger.error(error_message)
        raise AudioExtractionError(error_message)

if __name__ == "__main__":
    # Example usage
    try:
        video_file = "path/to/your/video.mp4"
        audio_file = extract_audio(
            video_file,
            channels=1,
            sample_rate=16000,
            output_format='wav'
        )
        safe_print(f"Audio extracted to: {audio_file}")
    except AudioExtractionError as e:
        safe_print(f"Error: {e}")