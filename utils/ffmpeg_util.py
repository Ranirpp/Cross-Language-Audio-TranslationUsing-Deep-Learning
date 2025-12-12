import shutil
from utils.safe_print import safe_print

def find_ffmpeg_executable():
    """Return a path to an ffmpeg executable or None if not found.

    Tries imageio_ffmpeg.get_ffmpeg_exe() if available, otherwise falls
    back to searching the PATH for 'ffmpeg' or 'ffmpeg.exe'.
    """
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        ff = get_ffmpeg_exe()
        if ff:
            return ff
    except Exception:
        pass

    # Try PATH
    for name in ("ffmpeg", "ffmpeg.exe"):
        path = shutil.which(name)
        if path:
            return path

    # Not found
    safe_print("ffmpeg executable not found. Please install ffmpeg and ensure it is on your PATH, or install 'imageio-ffmpeg'.")
    return None
