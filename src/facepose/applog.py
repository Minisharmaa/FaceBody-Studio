"""
applog.py — the app's event log (logs/app_log.txt in the project folder).

One line per event: what the user did (open a video, switch mode, run, stop, remove), what the app did
in reply, and any error with its full traceback. Used to track down problems that only happen on one
computer. The log holds file names and settings, never pictures or measurements, and stays on this
computer. Files rotate at 2 MB (app_log.txt, app_log.txt.1 … .3).
"""
from __future__ import annotations

import logging
import platform
import sys
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG = logging.getLogger("facepose")
_PKG = str(Path(__file__).resolve().parent)


def setup(project_root, version=""):
    """Start writing the log; returns the log file path. Safe to call twice."""
    d = Path(project_root) / "logs"
    d.mkdir(exist_ok=True)
    path = d / "app_log.txt"
    if not any(isinstance(h, RotatingFileHandler) for h in LOG.handlers):
        h = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
        LOG.addHandler(h)
        LOG.setLevel(logging.INFO)
        previous = sys.excepthook

        def hook(kind, value, tb):
            LOG.error("Unhandled error: %s: %s\n%s", kind.__name__, value, "".join(traceback.format_tb(tb)))
            previous(kind, value, tb)

        sys.excepthook = hook
    LOG.info("=" * 70)
    LOG.info("App started · FaceBody Studio %s · Python %s · %s · code in %s", version, platform.python_version(),
             platform.platform(), _PKG)
    return path


def caller(depth=4):
    """The app's own functions that led here, newest last (for 'who changed the mode?')."""
    frames = [f for f in traceback.extract_stack()[:-2] if f.filename.startswith(_PKG)]
    return " > ".join(f"{Path(f.filename).stem}.{f.name}:{f.lineno}" for f in frames[-depth:]) or "Qt event"


def event(msg, *args):
    LOG.info(msg, *args)


def error(msg, *args):
    LOG.error(msg, *args)
