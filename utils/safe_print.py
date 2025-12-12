import sys
import re

def safe_text(s: str) -> str:
    """Return an ASCII-safe representation of s by replacing non-encodable
    characters with '?' so Windows cp1252 console won't raise UnicodeEncodeError.
    """
    if not isinstance(s, str):
        try:
            s = str(s)
        except Exception:
            return "<unprintable>"
    # Replace control characters (except newline/tab) and non-ASCII
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "?", s)
    try:
        s.encode(sys.stdout.encoding or 'utf-8')
        return s
    except Exception:
        # Fallback: replace non-ASCII with '?'
        return s.encode('ascii', errors='replace').decode('ascii')

def safe_print(*args, sep=' ', end='\n', file=None):
    """Print using safe_text on Windows consoles to avoid encoding errors.

    Use like: from utils.safe_print import safe_print
    """
    out = (file or sys.stdout)
    try:
        text = sep.join(safe_text(a) for a in args)
        out.write(text + end)
    except Exception:
        # Last resort
        try:
            out.write("[print error]\n")
        except Exception:
            pass
