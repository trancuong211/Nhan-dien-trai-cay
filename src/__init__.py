# Fruit Recognition - Source Package
import sys


def configure_console_encoding():
    """Đảm bảo stdout/stderr in được tiếng Việt trên console Windows (cp1252/cp437)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


configure_console_encoding()
