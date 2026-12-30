"""
gui.py — desktop interface (PySide6), version 0.3 layout.

Side panel:  mode (one video / batch), the batch list with the running video highlighted,
             the current video's details and progress, and the people's names.
Main area:   Analysis tab (options ribbon, video with live view, playback, plots),
             Results tab (summary table and files).
Every option has a tooltip; the small (i) marks explain each step.
"""
from __future__ import annotations

import json
import copy
import os
import sys
import threading
import time
import traceback
from pathlib import Path

# FFmpeg's multi-threaded decoder can abort when frames are sought while other threads decode
# ("Assertion fctx->async_lock failed"); single-threaded decoding avoids it at little cost.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")

import cv2
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QFont, QDesktopServices, QIcon, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
                               QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QStyle,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from . import __version__
from . import applog
from .au_methods import AU_NAMES, METHODS
from .batch import (VideoItem, effective_seconds, run_name, run_label, RUN_SETTINGS, LEGACY_RUN, BODY_SHORT, fmt_duration, first_frame, flag_name_checks, labelled_frame,
                    write_batch_summary)
from .engine import REGION_NAMES, Settings, find_people, run_all, run_faces, run_track, video_info
from .layout import (RunDir, new_tracking_folder, results_dir, tracking_folders, tracking_info,
                     tracking_key)
from .overlay import COLOURS_BGR, Results, export_overlay
from .quality import batch_notes, check_video, quality_table

APP_NAME = "FaceBody Studio"      # the name users see (internal code name: facepose)
APP_ICON = Path(__file__).resolve().parent / "assets" / "facebody_studio.ico"
ACCENT = "#2f6fde"
HEX = ["#%02x%02x%02x" % (c[2], c[1], c[0]) for c in COLOURS_BGR]
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv")
PRESETS = [("Mother / Infant", ("Mother", "Infant")), ("Parent / Child", ("Parent", "Child")),
           ("Therapist / Client", ("Therapist", "Client")), ("Teacher / Student", ("Teacher", "Student")),
           ("Person A / Person B", ("Person A", "Person B"))]
QUALITY_COLOUR = {"good": "#1a7f37", "check": "#bf8700", "problem": "#cf222e"}
QUALITY_WORD = {"good": "Good", "check": "Check", "problem": "Problem"}
STATUS = {   # text, dot colour
    "new": ("waiting", "#d0d7de"), "finding": ("finding people…", "#9db7e8"), "ready": ("ready", "#d0d7de"),
    "check": ("check names", "#bf8700"), "queued": ("queued", "#d0d7de"), "running": ("", ACCENT),
    "done": ("✓", "#1a7f37"), "failed": ("failed ⓘ", "#cf222e"), "stopped": ("stopped", "#8c959f"),
    "no_people": ("no two people ⓘ", "#cf222e"), "skipped": ("skipped", "#d0d7de"),
    "review": ("review crops", "#bf8700")}

STYLE = f"""
QMainWindow, QWidget#root {{ background: #f4f5f7; }}
QWidget {{ font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial; font-size: 13px; color: #1f2328; }}
QWidget#topbar {{ background: white; border-bottom: 1px solid #e3e6ea; }}
QLabel#logo {{ font-size: 16px; font-weight: 700; }}
QWidget#side {{ background: white; border-right: 1px solid #e3e6ea; }}
QFrame#sec {{ border: none; border-bottom: 1px solid #eef0f2; }}
QLabel#h {{ font-size: 11px; font-weight: 700; color: #57606a; letter-spacing: 1px; }}
QLabel#small, QLabel#hint {{ color: #656d76; font-size: 12px; }}
QLabel#key {{ color: #656d76; font-size: 12px; }}
QLabel#val {{ font-size: 12px; }}
QLabel#info {{ background: #eef1f4; color: #57606a; border-radius: 8px; font-size: 10px; font-weight: 700;
               min-width: 16px; max-width: 16px; min-height: 16px; max-height: 16px; qproperty-alignment: AlignCenter; }}
QLabel#optlabel {{ color: #656d76; font-size: 11px; }}
QFrame#card {{ background: white; border: 1px solid #e3e6ea; border-radius: 10px; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: white; border: 1px solid #d0d7de; border-radius: 6px;
               padding: 4px 7px; min-height: 22px; }}
QLineEdit:focus, QComboBox:focus {{ border: 1px solid {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: #8c959f; background: #f6f8fa; }}
QPushButton, QToolButton {{ background: white; border: 1px solid #d0d7de; border-radius: 7px; padding: 6px 12px; }}
QPushButton:hover, QToolButton:hover {{ background: #f3f4f6; }}
QPushButton:disabled, QToolButton:disabled {{ color: #a0a7af; background: #f6f7f8; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: none; font-weight: 600; padding: 7px 16px; }}
QPushButton#primary:hover {{ background: #2560c4; }}
QPushButton#primary:disabled {{ background: #9db7e8; color: white; }}
QPushButton#link {{ border: none; background: transparent; color: {ACCENT}; padding: 0; text-align: left; }}
QPushButton#link:disabled {{ color: #a0a7af; }}
QPushButton#seg {{ border: none; border-radius: 5px; background: transparent; padding: 5px; }}
QPushButton#seg:checked {{ background: #2f6fde; color: white; font-weight: 600; }}
QFrame#segbox {{ background: #eef1f4; border-radius: 7px; }}
QPushButton#chip {{ border: 1px solid #d0d7de; border-radius: 13px; padding: 3px 8px; background: #f6f8fa; }}
QPushButton#chip:checked {{ background: #e8f0fe; border-color: #9db7e8; color: #1a4fb4; }}
QProgressBar {{ background: #e3e8ee; border: none; border-radius: 3px; max-height: 6px; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QSlider::groove:horizontal {{ height: 6px; background: #d8dee4; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: white; border: 2px solid {ACCENT}; width: 14px; height: 14px;
               margin: -5px 0; border-radius: 8px; }}
QLabel#video {{ background: #111418; border-radius: 10px; color: #9aa4ae; font-size: 15px; }}
QLabel#badge {{ background: rgba(47,111,222,235); color: white; border-radius: 6px; padding: 4px 9px; font-size: 12px; }}
QListWidget {{ border: none; outline: none; background: transparent; }}
QListWidget::item {{ border: none; padding: 0; margin: 0; }}
QListWidget::item:selected {{ background: transparent; }}
QWidget#row {{ border-radius: 7px; }}
QWidget#row[cur="true"] {{ background: #e8f0fe; }}
QWidget#row[sel="true"] {{ background: #f3f4f6; }}
QWidget#row[picked="true"] {{ background: #dbeafe; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ padding: 6px 14px; margin-right: 4px; border-radius: 7px; color: #57606a; background: transparent; }}
QTabBar::tab:selected {{ background: white; border: 1px solid #e3e6ea; color: #1f2328; font-weight: 600; }}
QTabBar::tab:disabled {{ color: #a0a7af; }}
QTableWidget {{ background: white; border: 1px solid #e3e6ea; border-radius: 10px; gridline-color: #eef0f2; }}
QHeaderView::section {{ background: #f6f8fa; border: none; border-bottom: 1px solid #e3e6ea; padding: 5px;
               font-weight: 600; color: #57606a; }}
QToolTip {{ background: #1f2328; color: white; border: none; border-radius: 6px; padding: 7px 9px; font-size: 12px; }}
QScrollArea {{ border: none; background: transparent; }}
"""

TIPS = {
    "add": "Open one or more video files. Each one is added to the video list on the left.",
    "folder": "Add every video in a folder (mp4, mov, avi, mkv) to the video list.",
    "run": "Analyse the video selected in the list (the one in the player).",
    "run_all": "Analyse every video in the list, one after another, with the same settings. A check of "
               "everyone's names opens first.",
    "stop": "Stop after the current frame. What was analysed so far is saved.",
    "export": "Save a copy of the video with the face mesh, skeleton and names drawn on it.",
    "guide": "Open the guide that explains every column of the results, in plain language.",
    "mode": "One video: analyse the video you are looking at.\nBatch: analyse every video in the list, "
            "one after another, with the same settings.",
    "list": "Every video you opened. Click a video to see it in the player (and its results once analysed). "
            "The one being analysed is shown in bold. Right-click to remove a video or leave it out of "
            "'Analyse all'.",
    "current": "The video shown on the right, and how far its analysis has got.",
    "people": "Names are given from left to right, as seen in the first frame where both people are "
              "visible. Each name keeps its colour in every video and every plot.",
    "preset": "Ready-made name pairs. Choose one, or type your own names below.",
    "participants": "How many people to follow in each video. 1 person: the largest person in view is analysed "
                    "and the dyad options (swapping names, who-is-who checks) are hidden. 2 people: a dyad, such "
                    "as mother and infant, named from left to right.\n\nChanging it looks for the people in every video "
                    "again with the new number.",
    "swap": "Use this when the names are on the wrong people in this video. Only this video changes.",
    "method": "How facial action units (AUs) are measured.\n\n"
              "MediaPipe: built in and fast. Values are mapped from MediaPipe's face shapes (0 to 1) and are "
              "approximate; AU06 and AU09 never switch on.\n"
              "OpenFace 2.0: the established research tool (intensity 0 to 5). Needs OpenFace installed.\n"
              "Py-Feat: a trained AU model (probability 0 to 1). Slow on a normal computer.\n\n"
              "Whatever you choose, each face is first matched to the right person by this app.",
    "body": "Which model gives the body points (skeleton). All body models were trained mainly on images of adults; none was trained for infants.\nMediaPipe Balanced: about 2.3 times faster than "
            "Accurate, with the same results for who is who in our tests.\nMediaPipe Accurate: places a child's "
            "elbows and wrists more precisely, but can lose a person who sits side-on; "
            "check it on your own videos.\nMediaPipe Fast: for "
            "a quick first look only.\nOpenPose (BODY_25): the long-established research standard; needs OpenPose "
            "in the FaceBody Studio folder and an NVIDIA graphics card; about 1 s per frame on a laptop graphics "
            "card.\nViTPose-Base: needs PyTorch; about 0.25 s per frame on a laptop graphics card.\nLegs and "
            "arms: MediaPipe's leg points under tables and laps are often guesses; for leg movement use OpenPose or "
            "ViTPose."
            "\nUse one body model for a whole study and report it: movement values from different models are "
            "not interchangeable.\nWho is who always "
            "comes from MediaPipe's tracking; OpenPose and ViTPose then give each tracked person's points.\n"
            "Balanced + hands: MediaPipe Balanced body points plus MediaPipe's hand model, 21 points per hand "
            "(wrist and every finger joint), given to the person whose wrist is nearest. Adds finger movement "
            "(move_left_fingers, move_right_fingers). Small hands in wide shots may be missed.",
    "frames": "How many frames are analysed per second of video. Every video is analysed at this same rate, "
              "even when the videos were recorded at different frame rates (frames are picked by time; nothing "
              "is invented). Fewer frames run faster; movements shorter than the gap between frames can be "
              "missed. ★ 10 per second suits most behaviour coding. OpenFace comparisons use every frame.",
    "length": "Analyse the whole video, or only its start to try the settings quickly.",
    "crops": "Every face method works on a crop around each person's face, made after tracking who is who.\n"
             "Review first: the run stops after tracking so you can check the crops (Review crops tab), "
             "fix or exclude doubtful stretches, then press Continue.\nAutomatic: the crops are used as they "
             "are and the run goes straight through to the results.\nEither way you can open Review crops "
             "afterwards, change crops and press 'Re-analyse faces with my changes': only the face analysis "
             "runs again, tracking is kept.",
    "modules": "Choose which analyses to run. All are on by default. Switch one off to run only what your "
               "study needs; at least one must stay on.",
    "mod_face": "Facial action units, expressions and head angles for each person (with the AU method chosen).\n"
                "Off: no face crops, no review and no AU stage, which saves most of the time.",
    "mod_body": "Body movement measures (hand and torso movement) for each person.\nOff: the movement measures "
                "are not reported. Body tracking still runs in the background, because it keeps who is who and "
                "places the face crops, so switching Body off saves little time.",
    "show": "What is drawn on the video. This changes only the picture, never the numbers saved.",
    "mesh": "MediaPipe's face mesh: 468 points joined into a grey net, with the eyes, brows, lips and face "
            "outline in colour. Switched off, only the outline and features are drawn.",
    "skeleton": "MediaPipe's 33-point body skeleton. Faint lines are joints the model is unsure about.",
    "names": "Each person's name above their head, in their colour.",
    "au": "The three strongest action units for each face at this moment (after analysis).",
    "video": "During analysis this shows the frames as they are analysed (LIVE). Afterwards, play the video "
             "with the results drawn on it.",
    "plots": "Action units and hand movement over time for both people. Click a plot to jump to that moment.",
    "results_tab": "Summary numbers for the video, its files, and the overlay export.",
}


def info_mark(tip):
    lab = QLabel("i")
    lab.setObjectName("info")
    lab.setToolTip(tip)
    return lab


def heading(text, tip=None, right=None):
    row = QHBoxLayout()
    row.setSpacing(6)
    h = QLabel(text.upper())
    h.setObjectName("h")
    row.addWidget(h)
    if tip:
        row.addWidget(info_mark(tip))
    row.addStretch()
    if right is not None:
        row.addWidget(right)
    return row


def section(name="sec"):
    f = QFrame()
    f.setObjectName(name)
    v = QVBoxLayout(f)
    v.setContentsMargins(14, 12, 14, 12)
    v.setSpacing(8)
    return f, v


def small(text="", name="small"):
    lab = QLabel(text)
    lab.setObjectName(name)
    lab.setWordWrap(True)
    return lab


def to_pixmap(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def dot_icon(colour, size=10):
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    from PySide6.QtGui import QColor, QPainter
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(colour))
    p.setPen(Qt.NoPen)
    p.drawEllipse(0, 0, size, size)
    p.end()
    return pm


# ------------------------------------------------------------ background jobs
class Job(QObject):
    """Runs fn in a worker thread. Connect its signals only to MainWindow methods, never to lambdas:
    a lambda runs in the worker thread, touches widgets from there and crashes at random."""
    progress = Signal(float, str)
    frame = Signal(object)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs, self._stop = fn, args, kwargs, False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            if "progress" in self.kwargs:
                self.kwargs["progress"] = lambda f, m="": self.progress.emit(float(f), m)
            if "should_stop" in self.kwargs:
                self.kwargs["should_stop"] = lambda: self._stop
            if "preview" in self.kwargs:
                self.kwargs["preview"] = lambda img: self.frame.emit(img)
            self.finished.emit(self.fn(*self.args, **self.kwargs))
        except Exception as e:
            traceback.print_exc()
            applog.error("Error in %s: %s\n%s", getattr(self.fn, "__name__", "job"), e, traceback.format_exc())
            self.failed.emit(f"{type(e).__name__}: {e}")


# ------------------------------------------------- settings: one file per copy of the app
_INI_FORMAT = QSettings.IniFormat               # kept at import time (tests swap QSettings itself)

def settings_store(root, old=("facepose", "demo")):
    """The app's saved choices, in settings/facebody_studio.ini inside this copy's own folder, so two copies (an
    installed one and a development one, or two versions) never share or overwrite each other's settings and
    deleting the folder removes them. A development copy (no 'python' folder of its own) brings over the settings
    it kept in Windows before 25 Nov 2026, once; an installed copy starts fresh."""
    root = Path(root)
    ini = root / "settings" / "facebody_studio.ini"
    first = not ini.exists()
    try:
        ini.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return QSettings(*old)                 # folder not writable: fall back to Windows' own store
    store = QSettings(str(ini), _INI_FORMAT)
    if first and not (root / "python").exists():
        prev = QSettings(*old)
        keys = prev.allKeys()
        for k in keys:
            store.setValue(k, prev.value(k))
        store.sync()
        if keys:
            applog.event("Settings brought over from the earlier store (%d values) into %s", len(keys), ini)
    return store


# ------------------------------------------------- remembered people search (per video and number of people)
SCAN_CACHE_VERSION = 1


def _scan_cache_file(path, settings, n):
    """Cache file for one video's people search; None when the video cannot be read. The key holds the video's
    size and modified time, so a changed or replaced video is searched again."""
    import hashlib
    try:
        st = Path(path).stat()
    except OSError:
        return None
    key = f"{Path(path).resolve()}|{st.st_size}|{int(st.st_mtime)}|{n}|{Path(settings.pose_model).name}|" \
          f"{settings.rate}|{SCAN_CACHE_VERSION}"
    d = Path(__file__).resolve().parents[2] / "cache" / "people_search"
    return d / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".pkl")


def scan_cache_get(path, settings, n):
    import pickle
    f = _scan_cache_file(path, settings, n)
    if f is None or not f.exists():
        return None
    try:
        d = pickle.loads(f.read_bytes())
        people = d["people"]
        if people is not None and isinstance(people.get("image"), bytes):
            people = dict(people, image=cv2.imdecode(np.frombuffer(people["image"], np.uint8), cv2.IMREAD_COLOR))
        return d["info"], people, d["quality"]
    except Exception:
        traceback.print_exc()
        return None


def scan_cache_put(path, settings, n, info, people, quality):
    import pickle
    f = _scan_cache_file(path, settings, n)
    if f is None:
        return
    try:
        p = people
        if p is not None and isinstance(p.get("image"), np.ndarray):         # keep the file small
            p = dict(p, image=cv2.imencode(".jpg", p["image"], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(dict(info=info, people=p, quality=quality)))
        os.replace(tmp, f)
    except Exception:
        traceback.print_exc()


class ScanJob(QObject):
    """Finds the two people in each video (the labelling frame), one video after another."""
    item_started = Signal(int)
    item_found = Signal(int, object, object, object)   # index, video info, find_people result (or None), quality
    item_failed = Signal(int, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, jobs, settings):
        super().__init__()
        self.jobs, self.settings, self._stop = jobs, settings, False

    def stop(self):
        self._stop = True

    def run(self):
        for idx, path in self.jobs:
            if self._stop:
                break
            self.item_started.emit(idx)
            try:
                n = int(self.settings.extra.get("n_people", 2))
                hit = scan_cache_get(path, self.settings, n)
                if hit is not None:                        # this video was looked at before: no need to search again
                    self.item_found.emit(idx, *hit)
                    continue
                info = video_info(path)
                people = find_people(path, self.settings, n=n)
                try:
                    quality = check_video(path, self.settings.pose_model, n_people=n)
                except Exception as e:                     # a failed check must not block the video
                    traceback.print_exc()
                    quality = dict(rating="check", notes=[f"Quality check failed: {e}"])
                else:
                    scan_cache_put(path, self.settings, n, info, people, quality)
                self.item_found.emit(idx, info, people, quality)
            except Exception as e:
                traceback.print_exc()
                applog.error("Error while looking at %s:\n%s", Path(str(path)).name, traceback.format_exc())
                self.item_failed.emit(idx, f"{type(e).__name__}: {e}")
        self.finished.emit(None)


class LiveJob(QObject):
    """Camera loop for the Live tab: preview with MediaPipe drawn on it, and recording on request.
    Commands (record / stop) are set as attributes from the window; the loop picks them up."""
    frame = Signal(object)
    status = Signal(str)
    saved = Signal(object)                 # dict with the recording's files and numbers
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, camera, size, settings, labels, show, colours):
        super().__init__()
        self.camera, self.size, self.settings = camera, size, settings
        self.labels, self.show, self.colours = labels, show, colours
        self._stop = False
        self.rec_request = None            # (base path, with sound) to start recording
        self.rec_stop = False

    def stop(self):
        self._stop = True

    def run(self):
        from .live import (CfrWriter, LiveDetector, SoundRecorder, add_sound, au_line, open_camera, pair_up,
                           record_fps, write_sidecars)
        from .overlay import draw_people, live_people
        cap = None
        det = None
        try:
            cap = open_camera(self.camera, self.size)
            if not cap.isOpened():
                raise RuntimeError("The camera could not be opened (is another program using it?).")
            ok, img = cap.read()
            if not ok:
                raise RuntimeError("The camera gave no picture.")
            H, W = img.shape[:2]
            fps_cam = cap.get(cv2.CAP_PROP_FPS)
            try:
                backend = cap.getBackendName()
            except Exception:
                backend = "camera"
            self._cam_info = dict(backend=backend, fps_claimed=fps_cam)
            mods = self.settings.extra.get("modules", {"face": True, "body": True})
            det = LiveDetector(self.settings.face_model, self.settings.pose_model, len(self.labels),
                               face=mods.get("face", True), body=True)
            latest = {"img": None}
            lock = threading.Lock()

            state = {"writer": None, "rate": 0.0}

            def preview_loop():
                """Detection and drawing run here, so a slow preview never slows the recording."""
                while not self._stop:
                    with lock:
                        im = None if latest["img"] is None else latest["img"].copy()
                    if im is None:
                        time.sleep(0.01)
                        continue
                    try:
                        bodies, faces = pair_up(self.labels, *det.detect(im))
                        au = {l: au_line(f) for l, f in faces.items()} if self.show.get("au") else {}
                        view = draw_people(im, live_people(self.labels, bodies, faces), None, None,
                                           show=self.show, au_text=au, colours=self.colours)
                    except Exception:
                        traceback.print_exc()
                        view = im
                    wr = state["writer"]
                    if wr is not None:
                        el = wr.written / wr.fps
                        cv2.circle(view, (24, 24), 9, (40, 40, 230), -1, cv2.LINE_AA)
                        cv2.putText(view, f"REC {int(el // 60)}:{int(el % 60):02d}", (40, 31),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 230), 2, cv2.LINE_AA)
                    if view.shape[1] > 1280:                     # the preview does not need full size
                        view = cv2.resize(view, (1280, int(view.shape[0] * 1280 / view.shape[1])))
                    self.frame.emit(view)
                    slow = state["rate"] and state["rate"] < 0.8 * (wr.fps if wr is not None else (fps_cam or 30))
                    self.status.emit(f"{W}×{H} · camera {state['rate']:.0f} frames/s ({backend})" +
                                     (f" · recording at {wr.fps:.0f} frames/s, {wr.repeated} repeated, "
                                      f"{wr.dropped} dropped" if wr is not None else "") +
                                     (" · ⚠ the camera is giving fewer frames than planned: add light in front "
                                      "of you or choose a lower resolution" if slow else ""))
                    time.sleep(0.02)

            th = threading.Thread(target=preview_loop, daemon=True)
            th.start()
            self._th = th
            arrivals, writer, sound, base = [], None, None, None
            is_file = isinstance(self.camera, str)
            while not self._stop:
                ok, img = cap.read()
                t = time.time()
                if not ok:
                    if is_file:                       # test source: loop the file
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    raise RuntimeError("The camera stopped sending pictures.")
                if is_file:
                    time.sleep(1 / 30)
                arrivals = (arrivals + [t])[-60:]
                rate = (len(arrivals) - 1) / (arrivals[-1] - arrivals[0]) if len(arrivals) > 10 else 0
                state["rate"] = rate
                with lock:
                    latest["img"] = img
                if self.rec_request and writer is None:
                    base, with_sound = self.rec_request
                    self.rec_request = None
                    fps = record_fps(fps_cam, rate)        # the measured rate when the camera is slower
                    writer = CfrWriter(f"{base}_video_only.mp4" if with_sound else f"{base}.mp4", fps, (W, H))
                    if with_sound:
                        try:
                            sound = SoundRecorder(f"{base}_sound.wav")
                        except Exception as e:
                            self.status.emit(f"Sound could not be recorded: {e}")
                            sound = None
                    state["writer"] = writer
                if writer is not None:
                    writer.push(img, t)
                    if self.rec_stop:
                        self.rec_stop = False
                        state["writer"] = None
                        self._finish(writer, sound, base, W, H, add_sound, write_sidecars)
                        writer, sound = None, None
            if writer is not None:                   # preview stopped while recording: save what there is
                state["writer"] = None
                self._finish(writer, sound, base, W, H, add_sound, write_sidecars)
            self.finished.emit(None)
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))
        finally:
            self._stop = True
            if cap is not None:
                cap.release()
            if getattr(self, "_th", None) is not None:
                self._th.join(timeout=3)
            if det is not None:
                det.close()

    def _finish(self, writer, sound, base, W, H, add_sound, write_sidecars):
        stats = writer.close()
        snd = sound.close() if sound is not None else None
        cam = dict(camera=str(self.camera), width=W, height=H, fps=writer.fps, people=self.labels,
                   **getattr(self, "_cam_info", {}))
        write_sidecars(base, cam, stats, writer.stamps, snd)
        video = Path(writer.path)
        if snd and snd.get("sound_start_clock") and stats.get("start_clock"):
            final = Path(f"{base}.mp4")
            if add_sound(video, f"{base}_sound.wav", snd["sound_start_clock"] - stats["start_clock"], final):
                video.unlink(missing_ok=True)
                video = final
        self.saved.emit(dict(video=str(video), **stats, sound=bool(snd)))


class BatchJob(QObject):
    """Analyses videos one after another; a failure is recorded and the next video starts."""
    item_started = Signal(int)
    item_done = Signal(int, object)
    item_failed = Signal(int, str)
    item_stopped = Signal(int, str)        # an error after Stop was pressed: shown as stopped, not failed
    progress = Signal(float, str)
    frame = Signal(object)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, jobs, settings, mode="all"):
        super().__init__()
        self.jobs, self.settings, self.mode, self._stop = jobs, settings, mode, False

    def stop(self):
        self._stop = True

    def run(self):
        for idx, path, labels, out_dir, own, job_mode in self.jobs:
            if self._stop:
                break
            self.item_started.emit(idx)
            settings = own or self.settings
            mode = job_mode or self.mode
            try:
                kw = dict(progress=lambda f, m="": self.progress.emit(float(f), m), should_stop=lambda: self._stop)
                reuse = mode.startswith("reuse_")
                if mode in ("track", "reuse_track"):   # stage 1 only; the user reviews the crops next
                    summary = run_track(path, labels, out_dir, settings,
                                        preview=lambda img: self.frame.emit(img), reuse=reuse, **kw)
                elif mode == "faces":              # stage 3 on the reviewed crops
                    summary = run_faces(path, labels, out_dir, settings, **kw)
                else:
                    summary = run_all(path, labels, out_dir, settings,
                                      preview=lambda img: self.frame.emit(img), reuse=reuse, **kw)
                self.item_done.emit(idx, summary)
            except Exception as e:
                traceback.print_exc()
                applog.error("Analysis error in %s:\n%s", Path(str(path)).name, traceback.format_exc())
                if self._stop:                     # stopped part-way (e.g. before any frame): not a failure
                    self.item_stopped.emit(idx, f"{type(e).__name__}: {e}")
                else:
                    self.item_failed.emit(idx, f"{type(e).__name__}: {e}")
        self.finished.emit(None)


def start_job(owner, job):
    thread = QThread(owner)
    job.moveToThread(thread)
    thread.started.connect(job.run)
    job.finished.connect(thread.quit)
    job.failed.connect(thread.quit)
    thread.start()
    owner._threads.append((thread, job))
    return job


# ------------------------------------------------------------------- widgets
class VideoView(QLabel):
    def __init__(self):
        super().__init__("Add a video to start\n(＋ Add videos, or drop files here)")
        self.setObjectName("video")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setToolTip(TIPS["video"])
        self._pix = None
        self.badge = QLabel("", self)
        self.badge.setObjectName("badge")
        self.badge.move(10, 10)
        self.badge.hide()

    def show_frame(self, bgr):
        self._pix = to_pixmap(bgr)
        self._rescale()

    def clear_frame(self, text):
        self._pix = None
        self.clear()
        self.setText(text)

    def set_badge(self, text):
        self.badge.setVisible(bool(text))
        self.badge.setText(text)
        self.badge.adjustSize()

    def resizeEvent(self, e):
        self._rescale()
        super().resizeEvent(e)

    def _rescale(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


MEASURE_TITLES = {
    "hand_speed": ("Movement", "Both wrists"),
    "torso_speed": ("Movement", "Both shoulders"),
    **{f"move_{r}": ("Movement by region", f"{n} movement") for r, n in REGION_NAMES.items()},
    "head_yaw": ("Head", "Head turn left/right"),
    "head_pitch": ("Head", "Head tilt up/down"),
    "head_roll": ("Head", "Head tilt sideways"),
}
# unit shown once on each plot's axis (movement: the person's body size, see movement_unit in summary.csv)
MEASURE_UNITS = {**{c: "body sizes/s" for c in ("hand_speed", "torso_speed")},
                 **{f"move_{r}": "body sizes/s" for r in REGION_NAMES},
                 **{f"head_{a}": "degrees" for a in ("yaw", "pitch", "roll")}}
MAX_PLOTS = 6
# settings forgotten at every start (one video or session) and by "Reset settings to defaults" (study choices)
SESSION_KEYS = ("n_people", "name_single", "name1", "name2")
STUDY_KEYS = ("au_method", "body_model", "rate", "pyfeat_fps", "crop_mode", "keep_openface_crops",
              "pattern_set", "live_sound", "mode", "preprocess")


def plot_options(results, method_key, modules=None):
    """Everything that can be plotted for these results: (key, group, title, source, column)."""
    m = {"face": True, "body": True, **(modules or {})}
    scale = {"mediapipe": "0–1, approx.", "landmarks": "0–1, relative", "pyfeat": "probability",
             "openface": "intensity 0–5"}.get(method_key, "")
    opts = []
    if m["face"] and results.aus:
        cols = sorted({c for t in results.aus.values() for c in t.columns if len(c) == 4 and c.startswith("AU")})
        for a in cols:
            if all(t[a].notna().sum() == 0 for t in results.aus.values() if a in t):
                continue                                  # never measured with this method
            note = " — never activates with MediaPipe" if method_key == "mediapipe" and a in ("AU06", "AU09") else ""
            opts.append((f"au:{a}", "Action units", f"{a} {AU_NAMES.get(a, '')} ({scale}){note}", "au", a))
        exprs = sorted({c for t in getattr(results, "expressions", {}).values() for c in t.columns
                        if c not in ("frame", "time_s", "face_found", "top_score")})
        for e in exprs:
            if e.endswith("_like"):
                opts.append((f"expr:{e}", "Expression patterns",
                             f"{e[:-5].replace('_', ' ').capitalize()}-like pattern (AU combination match, 0–1)", "expr", e))
            elif e.startswith("pyfeat_emotion_"):
                opts.append((f"expr:{e}", "Py-Feat emotion model",
                             f"{e[15:].capitalize()} (Py-Feat's own emotion model, probability)", "expr", e))
            else:                                         # earlier results
                opts.append((f"expr:{e}", "Expression estimates", f"{e.capitalize()} (estimate from AUs, 0–1)", "expr", e))
    meas = sorted({c for t in results.measures.values() for c in t.columns})
    for c, (group, title) in MEASURE_TITLES.items():
        if c in meas and ((group.startswith("Movement") and m["body"]) or (group == "Head" and m["face"])):
            opts.append((f"measures:{c}", group, title, "measures", c))
    return opts


def default_plots(method_key, modules=None):
    m = {"face": True, "body": True, **(modules or {})}
    keys = []
    if m["face"]:
        keys += ["au:AU12", "au:AU26", "au:AU01"] if method_key == "mediapipe" else ["au:AU12", "au:AU06", "au:AU04"]   # landmarks, OpenFace, Py-Feat measure AU06
    if m["body"]:
        keys += ["measures:hand_speed"] + ([] if m["face"] else ["measures:torso_speed"])
    return keys


class Plots(FigureCanvasQTAgg):
    seek = Signal(float)

    def __init__(self):
        self.fig = Figure(figsize=(8, 2.6), facecolor="white")
        super().__init__(self.fig)
        self.axes, self.cursors = [], []
        self.mpl_connect("button_press_event", self._click)
        self.setToolTip(TIPS["plots"])

    def plot(self, results: Results, colours_hex, rows):
        """rows: list of (source, column, title) chosen in the Plots menu (source: au, expr or measures)."""
        self.fig.clear()
        self.axes, self.cursors = [], []
        if not rows:
            self.fig.text(0.5, 0.5, "No plots chosen: use 'Plots ▾' to pick what to show.", ha="center",
                          va="center", fontsize=9, color="#8b949e")
            self.draw_idle()
            return
        for i, (src, col, title) in enumerate(rows):
            ax = self.fig.add_subplot(len(rows), 1, i + 1, sharex=self.axes[0] if self.axes else None)
            for li, lab in enumerate(results.labels):
                table = {"au": results.aus, "expr": getattr(results, "expressions", {}),
                         "measures": results.measures}[src].get(lab)
                if table is not None and col in table:
                    y = table[col].rolling(5, min_periods=1, center=True).mean()
                    ax.plot(table.time_s, y, color=colours_hex.get(lab, HEX[li % 2]), lw=1.2, label=lab)
            ax.text(0.005, 0.92, title, transform=ax.transAxes, fontsize=8, va="top", color="#1f2328",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
            if src == "measures" and col in MEASURE_UNITS:
                ax.set_ylabel(MEASURE_UNITS[col], fontsize=7, color="#57606a")
            ax.tick_params(labelsize=7, colors="#57606a")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#d0d7de")
            ax.grid(alpha=0.25)
            ax.margins(x=0)
            if i < len(rows) - 1:
                ax.tick_params(labelbottom=False)
            self.cursors.append(ax.axvline(0, color="#d62728", lw=1))
            self.axes.append(ax)
        self.axes[-1].set_xlabel("time (s)", fontsize=8, color="#57606a")
        self.axes[0].legend(loc="upper right", ncol=2, fontsize=8, frameon=True, framealpha=0.9, edgecolor="#e3e6ea")
        units = any(src == "measures" and col in MEASURE_UNITS for src, col, _ in rows)
        self.fig.subplots_adjust(left=0.075 if units else 0.05, right=0.99, top=0.98, bottom=0.15, hspace=0.15)
        self.draw_idle()

    def clear(self):
        self.fig.clear()
        self.axes, self.cursors = [], []
        self.draw_idle()

    def set_time(self, t):
        for c in self.cursors:
            c.set_xdata([t, t])
        self.draw_idle()

    def _click(self, event):
        if event.xdata is not None:
            self.seek.emit(float(event.xdata))


class RateCombo(QComboBox):
    """A list of rates that answers .value() like the number box it replaced."""

    def value(self):
        return float(self.currentData())


class Row(QWidget):
    """One video in the batch list: status dot, file name, status text."""

    def __init__(self):
        super().__init__()
        self.setObjectName("row")
        self.setAttribute(Qt.WA_StyledBackground, True)
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 6, 8, 6)
        h.setSpacing(8)
        self.dot = QLabel()
        self.name = QLabel()
        self.name.setMinimumWidth(40)
        self.name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.state = QLabel()
        self.state.setObjectName("small")
        self.qmark = QLabel()
        self.qmark.setFixedWidth(14)
        h.addWidget(self.dot)
        h.addWidget(self.name, 1)
        h.addWidget(self.state)
        h.addWidget(self.qmark)

    def update_from(self, it: VideoItem, current: bool, selected: bool, picked: bool = False):
        text, colour = STATUS.get(it.status, ("", "#d0d7de"))
        if it.status == "running":
            text = f"{100 * it.progress:.0f}%"
        elif it.status == "done" and it.summary:
            text = f"✓ {fmt_duration(it.summary.get('analysed_seconds'))}"
        left_out = not it.include and it.status != "running"
        if left_out:
            text = "not included" if it.status != "done" else f"{text} · not included"
            colour = "#eef1f4"
        self.dot.setPixmap(dot_icon(colour))
        f = self.name.font()
        f.setBold(current)
        self.name.setFont(f)
        grey = "color:#8c959f;" if left_out else ""
        self.name.setStyleSheet(grey + ("font-style:italic;" if left_out else ""))
        self.state.setStyleSheet(grey)
        self.name.setText(self.name.fontMetrics().elidedText(it.name, Qt.ElideMiddle, max(80, self.width() - 110)))
        self.state.setText(text)
        q = it.extra.get("quality") or {}
        if q.get("rating"):
            self.qmark.setText(f"<span style='color:{QUALITY_COLOUR[q['rating']]}'>◆</span>")
        else:
            self.qmark.setText("")
        tip = it.name + (f"\n{it.note}" if it.note else "")
        if q.get("rating"):
            tip += f"\nVideo quality: {QUALITY_WORD[q['rating']]}\n– " + "\n– ".join(q.get("notes", []))
        self.setToolTip(tip)
        for prop, val in (("cur", current and not picked), ("sel", selected and not current and not picked),
                          ("picked", picked)):
            self.setProperty(prop, "true" if val else "false")
        self.style().unpolish(self)
        self.style().polish(self)


class ReviewDialog(QDialog):
    """Grid of every video's labelling frame with the names drawn on, to confirm or swap before a batch."""

    def __init__(self, parent, items, names, colours_bgr):
        super().__init__(parent)
        self.setWindowTitle("Check who is who before analysing" + (" all videos" if len(items) > 1 else ""))
        self.resize(1100, 720)
        self.items, self.names, self.colours = items, names, colours_bgr
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        n_check = sum(1 for it in items if it.status == "check")
        one = len(names) == 1
        intro = small((f"{len(items)} videos. " if len(items) > 1 else "") + ("The person followed in each video is boxed. " if one else
                                                    "Names go from left to right. ")
                      + (f"<b style='color:#9a6700'>{n_check} marked 'check names'</b>: the sizes of the two "
                         "people differ from most videos, or are too alike to be sure. " if n_check else "")
                      + ("Untick a video to leave it out." if one else
                         "Swap names where they are on the wrong person, or untick a video to leave it out."), "hint")
        intro.setTextFormat(Qt.RichText)
        v.addWidget(intro)
        self.all_box = QCheckBox("Include all")
        self.all_box.setTristate(True)
        self.all_box.setToolTip("Tick to include every video that can be analysed; untick to leave them all out.")
        self.all_box.clicked.connect(self._all_clicked)
        v.addWidget(self.all_box)
        grid_w = QWidget()
        self.grid = QGridLayout(grid_w)
        self.grid.setSpacing(12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(grid_w)
        v.addWidget(scroll, 1)
        self.tiles = []
        cols = 4
        for k, it in enumerate(items):
            tile = QFrame()
            tile.setObjectName("card")
            tile.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            tv = QVBoxLayout(tile)
            tv.setContentsMargins(8, 8, 8, 8)
            tv.setSpacing(5)
            pic = QLabel()
            pic.setFixedSize(240, 135)
            pic.setAlignment(Qt.AlignCenter)
            pic.setStyleSheet("background:#111418; border-radius:6px; color:#9aa4ae;")
            tv.addWidget(pic)
            name = QLabel(it.name)
            name.setToolTip(it.name)
            name.setText(name.fontMetrics().elidedText(it.name, Qt.ElideMiddle, 230))
            tv.addWidget(name)
            row = QHBoxLayout()
            inc = QCheckBox("Include")
            inc.setChecked(it.include and it.people is not None)
            inc.setEnabled(it.people is not None)
            swap = QPushButton("⇄ Swap names")
            swap.setEnabled(it.people is not None)
            swap.setVisible(it.people is None or len(it.people.get("people", [])) > 1)
            swap.setToolTip(TIPS["swap"])
            row.addWidget(inc)
            row.addStretch()
            row.addWidget(swap)
            tv.addLayout(row)
            flag = small("", "small")
            flag.setTextFormat(Qt.RichText)
            tv.addWidget(flag)
            self.tiles.append((it, pic, inc, flag))
            inc.toggled.connect(self._update_count)
            swap.clicked.connect(self._swapper(k))
            self.grid.addWidget(tile, k // cols, k % cols)
            self._draw(k)
        self.grid.setRowStretch((len(items) - 1) // cols + 1, 1)
        self.grid.setColumnStretch(cols, 1)
        btns = QHBoxLayout()
        btns.addWidget(small("Tip: hover a tile's note for the reason it is marked.", "hint"))
        btns.addStretch()
        self.count_lbl = small("", "hint")
        btns.addWidget(self.count_lbl)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        go = QPushButton("Start analysing")
        self.go_btn = go
        go.setObjectName("primary")
        go.clicked.connect(self._accept)
        btns.addWidget(cancel)
        btns.addWidget(go)
        v.addLayout(btns)
        self._update_count()

    def _usable(self):
        return [inc for _, _, inc, _ in self.tiles if inc.isEnabled()]

    def _all_clicked(self, *_):
        on = self.all_box.checkState() != Qt.Unchecked     # a click on a half-tick includes all
        for inc in self._usable():
            inc.blockSignals(True)
            inc.setChecked(on)
            inc.blockSignals(False)
        self._update_count()

    def _update_count(self, *_):
        usable = self._usable()
        n = sum(inc.isChecked() for inc in usable)
        self.all_box.blockSignals(True)
        self.all_box.setCheckState(Qt.Checked if usable and n == len(usable) else
                                   Qt.Unchecked if n == 0 else Qt.PartiallyChecked)
        self.all_box.blockSignals(False)
        self.all_box.setEnabled(bool(usable))
        self.count_lbl.setText(f"{n} of {len(self.tiles)} videos included")
        self.go_btn.setEnabled(n > 0)

    def _swapper(self, k):
        def swap():
            it = self.tiles[k][0]
            it.swapped = not it.swapped
            it.extra.pop("names_from_run", None)     # the user's choice wins
            it.extra.pop("names_by_size", None)
            it.extra["swapped_by_user"] = it.swapped
            if it.status == "check":
                it.status, it.note = "ready", "Names checked by you."
            self._draw(k)
        return swap

    def _draw(self, k):
        it, pic, inc, flag = self.tiles[k]
        img = labelled_frame(it, self.names, self.colours, width=480)
        if img is None:
            pic.setText("No two people found\nin the first 20 s")
        else:
            pic.setPixmap(to_pixmap(img).scaled(pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        q = it.extra.get("quality") or {}
        qtxt = (f" · <span style='color:{QUALITY_COLOUR[q['rating']]}'>◆ quality: {QUALITY_WORD[q['rating']].lower()}</span>"
                if q.get("rating") and q["rating"] != "good" else "")
        if it.people is None:
            flag.setText("<span style='color:#cf222e'>Cannot be analysed: two people were not found.</span>")
        elif it.status == "check":
            flag.setText("<span style='color:#9a6700'>⚠ check names</span>" + qtxt)
        else:
            flag.setText(("swapped by you" if it.swapped else "") + qtxt)
        flag.setToolTip("\n".join(filter(None, [it.note] + list(q.get("notes", [])))))

    def _accept(self):
        for it, _, inc, _ in self.tiles:
            it.include = inc.isChecked()
            if it.include:
                it.extra["names_checked"] = True        # saved with the run: not asked again for this video
            if it.status == "check" and it.include:
                it.status, it.note = "ready", "Names checked by you."
        self.accept()



class PlotChooser(QDialog):
    """Tick which action units, expression estimates and movement measures appear under the video."""

    def __init__(self, parent, options, selected):
        super().__init__(parent)
        self.setWindowTitle("Choose plots")
        self.resize(460, 560)
        self.options = options
        v = QVBoxLayout(self)
        v.addWidget(small(f"Tick up to {MAX_PLOTS} rows to show under the video, for both people. Your choice is "
                          "remembered.", "hint"))
        inner = QWidget()
        iv = QVBoxLayout(inner)
        iv.setSpacing(2)
        self.boxes = {}
        group = None
        for key, grp, title, _, _ in options:
            if grp != group:
                group = grp
                h = QLabel(grp.upper())
                h.setObjectName("h")
                iv.addSpacing(6)
                iv.addWidget(h)
            cb = QCheckBox(title)
            cb.setChecked(key in selected)
            cb.toggled.connect(self._count)
            iv.addWidget(cb)
            self.boxes[key] = cb
        iv.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        v.addWidget(scroll, 1)
        self.count = small("", "hint")
        v.addWidget(self.count)
        row = QHBoxLayout()
        b_def = QPushButton("Default")
        b_def.setToolTip("The suggested set for this AU method.")
        b_def.clicked.connect(self._defaults)
        b_none = QPushButton("Clear")
        b_none.clicked.connect(lambda: [c.setChecked(False) for c in self.boxes.values()])
        ok = QPushButton("Show")
        ok.setObjectName("primary")
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        for b in (b_def, b_none):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(cancel)
        row.addWidget(ok)
        v.addLayout(row)
        self._defaults_keys = []
        self._count()

    def set_defaults(self, keys):
        self._defaults_keys = keys

    def _defaults(self):
        for k, c in self.boxes.items():
            c.setChecked(k in self._defaults_keys)

    def _count(self, *_):
        n = len(self.chosen())
        self.count.setText(f"{n} chosen" + (f" — only the first {MAX_PLOTS} will be shown" if n > MAX_PLOTS else ""))

    def chosen(self):
        return [k for k, c in self.boxes.items() if c.isChecked()]


class PatternDialog(QDialog):
    """Expression patterns: choose a built-in set or write your own AU combinations, per face method.
    Returns 1 = apply to this video, 2 = apply to all finished videos."""

    METHOD_NAMES = {"openface": "OpenFace", "mediapipe": "MediaPipe (built-in)", "landmarks": "MediaPipe landmarks (experimental)",
                    "pyfeat": "Py-Feat"}

    def __init__(self, parent, user_sets, current_name, method):
        super().__init__(parent)
        from .patterns import BUILTIN
        self.setWindowTitle("Expression patterns")
        self.resize(940, 600)
        self.sets = [dict(s) for s in BUILTIN] + [dict(s) for s in user_sets]
        v = QVBoxLayout(self)
        v.addWidget(small("A pattern is one or more AU combinations, e.g. <b>anger: 4+5|7 ; 4+5+7+23|24</b> "
                          "(+ together, | either AU, ; another combination). Scores are 0-1 on each person's own AU "
                          "scale. They describe facial configurations, not what a person feels.", "hint"))
        top = QHBoxLayout()
        top.addWidget(QLabel("Pattern set:"))
        self.set_box = QComboBox()
        top.addWidget(self.set_box, 1)
        self.copy_btn = QPushButton("Copy to edit")
        self.copy_btn.setToolTip("Make your own editable copy of this set.")
        self.copy_btn.clicked.connect(self._copy)
        self.new_btn = QPushButton("New set")
        self.new_btn.clicked.connect(self._new)
        self.del_btn = QPushButton("Delete")
        self.del_btn.clicked.connect(self._delete)
        for b in (self.copy_btn, self.new_btn, self.del_btn):
            top.addWidget(b)
        v.addLayout(top)
        row = QHBoxLayout()
        row.addWidget(QLabel("Name:"))
        self.name = QLineEdit()
        row.addWidget(self.name, 1)
        row.addWidget(QLabel("Face method:"))
        self.method = QComboBox()
        for k, n in self.METHOD_NAMES.items():
            self.method.addItem(n, k)
        self.method.setCurrentIndex(max(0, self.method.findData(method)))
        self.method.setToolTip("The AU list and the checks below follow this method. When the dialog is opened from "
                               "results, it starts with the method those results used.")
        row.addWidget(self.method)
        row.addWidget(QLabel("'No clear pattern' below:"))
        self.thr = QDoubleSpinBox()
        self.thr.setRange(0.05, 0.95)
        self.thr.setSingleStep(0.05)
        self.thr.setToolTip("When the strongest pattern scores below this, the frame is 'no clear pattern'.")
        row.addWidget(self.thr)
        v.addLayout(row)

        mid = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(small("AUs this method measures (double-click to add):", "hint"))
        self.au_list = QListWidget()
        self.au_list.setMaximumWidth(300)
        self.au_list.setStyleSheet("QListWidget::item:selected { background: #ddf4ff; color: #1f2328; }")
        self.au_list.itemDoubleClicked.connect(self._insert_au)
        left.addWidget(self.au_list)
        mid.addLayout(left)
        from PySide6.QtWidgets import QPlainTextEdit
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("happiness: 12 ; 6+12\nduchenne smile: 6+12")
        f = self.text.font()
        f.setFamily("Consolas")
        self.text.setFont(f)
        mid.addWidget(self.text, 1)
        v.addLayout(mid, 1)
        self.checks = small("", "hint")
        self.checks.setWordWrap(True)
        self.checks.setTextFormat(Qt.RichText)
        v.addWidget(self.checks)
        btns = QHBoxLayout()
        btns.addStretch()
        self.apply_one = QPushButton("Apply to this video")
        self.apply_all = QPushButton("Apply to all finished videos")
        cancel = QPushButton("Cancel")
        self.apply_one.clicked.connect(lambda: self._done(1))
        self.apply_all.clicked.connect(lambda: self._done(2))
        cancel.clicked.connect(self.reject)
        for b in (self.apply_one, self.apply_all, cancel):
            btns.addWidget(b)
        v.addLayout(btns)
        for s_ in self.sets:
            self.set_box.addItem(s_["name"] + ("  (built-in)" if s_.get("builtin") else ""))
        self.set_box.currentIndexChanged.connect(self._show_set)
        self.method.currentIndexChanged.connect(lambda *_: (self._fill_aus(), self._check()))
        self.text.textChanged.connect(self._check)
        self.name.textChanged.connect(self._check)
        k = next((i for i, s_ in enumerate(self.sets) if s_["name"] == current_name), 0)
        self.set_box.setCurrentIndex(k)
        self._show_set(k)
        self._fill_aus()

    def _cur(self):
        return self.sets[self.set_box.currentIndex()]

    def _show_set(self, k):
        from .patterns import to_text
        st = self.sets[k]
        self.text.blockSignals(True)
        self.text.setPlainText(to_text(st))
        self.text.blockSignals(False)
        ro = bool(st.get("builtin"))
        self.text.setReadOnly(ro)
        self.name.setText(st["name"])
        self.name.setReadOnly(ro)
        self.thr.setValue(float(st.get("threshold", 0.5)))
        self.thr.setEnabled(not ro)
        self.del_btn.setEnabled(not ro)
        self._check()

    def _fill_aus(self):
        from .patterns import METHOD_AUS, METHOD_NOTES
        from .au_methods import AU_NAMES
        self.au_list.clear()
        for a in METHOD_AUS.get(self.method.currentData(), []):
            it = QListWidgetItem(f"{a}  {AU_NAMES.get(a, '')}")
            it.setData(Qt.UserRole, a)
            self.au_list.addItem(it)
        self.au_list.setToolTip(METHOD_NOTES.get(self.method.currentData(), ""))

    def _insert_au(self, item):
        if self.text.isReadOnly():
            self.checks.setText("<b>Built-in sets cannot be changed.</b> Press 'Copy to edit' to make your own copy.")
            return
        num = str(int(item.data(Qt.UserRole)[2:]))
        cur = self.text.textCursor()
        cur.movePosition(cur.MoveOperation.Left, cur.MoveMode.KeepAnchor)
        prev = cur.selectedText()
        cur.clearSelection()
        cur.movePosition(cur.MoveOperation.Right)
        cur = self.text.textCursor()
        cur.insertText(("+" if prev.isdigit() else "") + num)
        self.text.setFocus()

    def _copy(self):
        st = dict(self._cur())
        st.update(builtin=False, name=self._free_name(st["name"].split(" (")[0] + " (my copy)"),
                  patterns={k: list(v) for k, v in st["patterns"].items()})
        self._add(st)

    def _new(self):
        self._add(dict(name=self._free_name("My patterns"), builtin=False, threshold=0.5,
                       patterns={"duchenne smile": ["6+12"]}, source="Written by the user."))

    def _free_name(self, base):
        names, n, name = {s_["name"] for s_ in self.sets}, 2, base
        while name in names:
            name, n = f"{base} {n}", n + 1
        return name

    def _add(self, st):
        self.sets.append(st)
        self.set_box.addItem(st["name"])
        self.set_box.setCurrentIndex(len(self.sets) - 1)

    def _delete(self):
        k = self.set_box.currentIndex()
        if self.sets[k].get("builtin"):
            return
        self.sets.pop(k)
        self.set_box.removeItem(k)

    def _check(self):
        """Live check of the text for the chosen face method."""
        from .patterns import check, parse_text
        st = self._cur()
        pats, problems = parse_text(self.text.toPlainText())
        if not st.get("builtin"):
            st["patterns"], st["threshold"] = pats, round(self.thr.value(), 2)
            new = self.name.text().strip() or st["name"]
            if new != st["name"] and new not in {s_["name"] for s_ in self.sets if s_ is not st}:
                st["name"] = new
                self.set_box.setItemText(self.set_box.currentIndex(), new)
        usable, notes = check({"patterns": pats}, self.method.currentData())
        lines = [f"<span style='color:#cf222e'>{p}</span>" for p in problems]
        lines += notes
        n = len(usable)
        head = (f"<b>{n} of {len(pats)} patterns can be measured with "
                f"{self.METHOD_NAMES.get(self.method.currentData())}.</b> ") if pats else "<b>No patterns yet.</b> "
        fit = ""
        if str(st.get("name", "")).startswith("Matsumoto"):     # which methods this set suits
            fit = ("<span style='color:#9a6700'>Matsumoto set: best with OpenFace or Py-Feat. With MediaPipe only fear, "
                   "sadness and surprise can be scored (no AU6, AU9 or AU10), and anger needs AU22 + AU23 + AU24, "
                   "which only the experimental landmark method measures.</span><br>")
        self.checks.setText(fit + head + ("<br>".join(lines[:8]) + (" …" if len(lines) > 8 else "")))
        ok = n > 0 and not problems
        self.apply_one.setEnabled(ok)
        self.apply_all.setEnabled(ok)

    def _done(self, code):
        self.done(code)

    def chosen(self):
        st = dict(self._cur())
        st["threshold"] = round(self.thr.value(), 2) if not st.get("builtin") else st.get("threshold", 0.5)
        return st

    def user_sets(self):
        return [s_ for s_ in self.sets if not s_.get("builtin")]


class ClickView(QLabel):
    """Shows a frame scaled to fit; reports clicks in the frame's own pixel coordinates."""
    clicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setObjectName("video")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(420, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._pix, self._size = None, None

    def show_frame(self, bgr):
        self._size = (bgr.shape[1], bgr.shape[0])
        self._pix = to_pixmap(bgr)
        self._rescale()

    def resizeEvent(self, e):
        self._rescale()
        super().resizeEvent(e)

    def _rescale(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def mousePressEvent(self, e):
        if self._pix is None or self.pixmap() is None:
            return
        pm = self.pixmap()
        ox, oy = (self.width() - pm.width()) / 2, (self.height() - pm.height()) / 2
        x, y = e.position().x() - ox, e.position().y() - oy
        if 0 <= x <= pm.width() and 0 <= y <= pm.height():
            self.clicked.emit(x * self._size[0] / pm.width(), y * self._size[1] / pm.height())


REVIEW_TIP = ("Each small picture is what the face model will see for a 2-second stretch.\n"
              "Orange = the software is unsure (reason shown when you click it). Click a picture to check it:\n"
              "Approve (A) keeps it, Exclude (X) leaves the stretch out, or click on the face in the large\n"
              "picture to move the box and use the size slider, then Apply. Unchecked stretches are used as they are;\n"
              "'Approve all the rest' marks every stretch you have not decided on as checked, in one click.\n"
              "To decide on several stretches at once, Ctrl-click or Shift-click them (blue frame), then press\n"
              "Approve, Exclude or Reset.\n"
              "Frame by frame: under the large picture, step through every analysed frame of the stretch with the\n"
              "slider, the ◀ ▶ buttons or the arrow keys. 'Leave frame out' (F) drops just that frame; 'Range from\n"
              "here' then 'Leave range out' drops a run of frames (it can cross stretches). Frames left out are empty\n"
              "in the face results, like an excluded stretch; body pose is not affected. Reset puts them back.")
SEG_COLOURS = {"auto": "#ffffff", "flagged": "#fff1d6", "approved": "#e6f4ea", "edited": "#e8f0fe",
               "excluded": "#eceff1"}
SEG_MARK = {"auto": "", "approved": " ✓", "edited": " ✎", "excluded": " ✕"}


class ReviewPanel(QWidget):
    """The 'Review crops' tab: each person's crop for every 2-second stretch, flagged ones in orange."""
    continue_requested = Signal()

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.item = self.labels = None
        self.person = 0
        self.segs, self.sel = [], None
        self.pending = None                         # (dx, dy) from a click, before Apply
        self.cap = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(8)
        top = QHBoxLayout()
        self.title = small("Nothing to review yet: after a video is tracked, its face crops appear here.",
                           "hint")
        self.title.setTextFormat(Qt.RichText)
        top.addWidget(self.title, 1)
        v.addLayout(top)
        bar = QHBoxLayout()
        box = QFrame()
        box.setObjectName("segbox")
        bh = QHBoxLayout(box)
        bh.setContentsMargins(3, 3, 3, 3)
        self.person_btns = []
        self.person_group = QButtonGroup(self)
        for i in range(2):
            b = QPushButton(f"Person {i + 1}")
            b.setObjectName("seg")
            b.setCheckable(True)
            self.person_group.addButton(b, i)
            bh.addWidget(b)
            self.person_btns.append(b)
        self.person_group.idClicked.connect(self._person_changed)
        bar.addWidget(box)
        self.approve_rest = QPushButton("Approve all the rest")
        self.approve_rest.setToolTip("After excluding or fixing the stretches you want, approve every stretch you "
                                     "have not decided on yet, for both people, in one click. Excluded and "
                                     "edited stretches stay as they are.")
        self.approve_rest.clicked.connect(self._approve_rest)
        bar.addWidget(self.approve_rest)
        self.next_flag = QPushButton("Next flagged ▸")
        self.next_flag.setToolTip("Jump to the next orange stretch.")
        self.next_flag.clicked.connect(self._goto_next_flag)
        bar.addWidget(self.next_flag)
        bar.addWidget(info_mark(REVIEW_TIP))
        bar.addStretch()
        self.cont = QPushButton("Continue: analyse faces ▶")
        self.cont.setObjectName("primary")
        self.cont.setToolTip("Run the face analysis on the crops as they are now, for every video waiting for review.")
        self.cont.clicked.connect(self.continue_requested.emit)
        bar.addWidget(self.cont)
        v.addLayout(bar)
        split = QSplitter()
        self.grid = QListWidget()
        self.grid.setViewMode(QListWidget.IconMode)
        self.grid.setIconSize(QSize(104, 104))
        self.grid.setGridSize(QSize(122, 140))
        self.grid.setResizeMode(QListWidget.Adjust)
        self.grid.setMovement(QListWidget.Static)
        self.grid.setSpacing(4)
        self.grid.setToolTip(REVIEW_TIP)
        self.grid.currentRowChanged.connect(self._pick)
        self.grid.setSelectionMode(QAbstractItemView.ExtendedSelection)    # Ctrl/Shift-click: several stretches
        self.grid.setStyleSheet("QListWidget::item:selected { border: 3px solid #0969da; border-radius: 6px; "
                                "color: #1f2328; }")
        self.grid.itemSelectionChanged.connect(self._selection_changed)
        split.addWidget(self.grid)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 0, 0, 0)
        self.big = ClickView()
        self.big.setToolTip("Click on the face to move the box there.")
        self.big.clicked.connect(self._clicked)
        rv.addWidget(self.big, 1)
        self.step_hint = small("<b>Frame by frame:</b> the small pictures show one frame per 2-second stretch; here you "
                               "can go through every analysed frame of the chosen stretch with ◀ ▶ or the ← → keys "
                               "(past the end it moves on to the next stretch). <b>Leave frame out (F)</b> drops the "
                               "frame shown. For several frames in a row: go to the first one, press <b>Start range "
                               "here</b>, step to the last one, then press <b>Leave … frames out</b>.", "hint")
        self.step_hint.setTextFormat(Qt.RichText)
        self.step_hint.setWordWrap(True)
        rv.addWidget(self.step_hint)
        step = QHBoxLayout()                          # frame by frame inside the stretch
        self.f_prev = QPushButton("◀")
        self.f_prev.setToolTip("Previous frame (Left arrow). At the first frame, goes to the previous stretch.")
        self.f_prev.clicked.connect(lambda: self._step(-1))
        self.f_slider = QSlider(Qt.Horizontal)
        self.f_slider.setToolTip("Every analysed frame of this stretch. Left / Right arrows step one frame.")
        self.f_slider.valueChanged.connect(self._frame_moved)
        self.f_next = QPushButton("▶")
        self.f_next.setToolTip("Next frame (Right arrow). At the last frame, goes to the next stretch.")
        self.f_next.clicked.connect(lambda: self._step(1))
        self.f_lbl = QLabel("")
        self.f_lbl.setMinimumWidth(150)
        for b in (self.f_prev, self.f_next):
            b.setFixedWidth(44)
        for w in (self.f_prev, self.f_slider, self.f_next, self.f_lbl):
            step.addWidget(w, 1 if w is self.f_slider else 0)
        rv.addLayout(step)
        frow = QHBoxLayout()
        self.b_fout = QPushButton("Leave frame out (F)")
        self.b_fout.setToolTip("Drop only this frame from the face analysis (for example a hand over the face). "
                               "Press again to put it back.")
        self.b_fout.clicked.connect(self._toggle_frame)
        self.b_rstart = QPushButton("Start range here")
        self.b_rstart.setToolTip("Marks the frame shown as the first frame of a range. Then step with ◀ ▶ (or the arrow "
                                 "keys) to the last frame you want and press 'Leave … frames out'. The range can go on "
                                 "into the next stretches.")
        self.b_rstart.clicked.connect(self._range_start)
        self.b_rout = QPushButton("Leave range out")
        self.b_rout.clicked.connect(lambda: self._range_apply(True))
        self.b_rin = QPushButton("Put range back")
        self.b_rin.clicked.connect(lambda: self._range_apply(False))
        self.b_rcancel = QPushButton("Cancel range")
        self.b_rcancel.clicked.connect(self._range_cancel)
        for b in (self.b_fout, self.b_rstart, self.b_rout, self.b_rin, self.b_rcancel):
            frow.addWidget(b)
        frow.addStretch()
        rv.addLayout(frow)
        self.frame_pos, self.range_from = 0, None
        self._range_buttons()
        self.seg_info = small("", "hint")
        self.seg_info.setTextFormat(Qt.RichText)
        rv.addWidget(self.seg_info)
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Box size"))
        self.size = QSlider(Qt.Horizontal)
        self.size.setRange(50, 200)
        self.size.setValue(100)
        self.size.setToolTip("Make the crop box smaller or larger (100% = as found). Press Apply to keep it.")
        self.size.valueChanged.connect(self._size_changed)
        size_row.addWidget(self.size, 1)
        self.size_lbl = QLabel("100%")
        size_row.addWidget(self.size_lbl)
        rv.addLayout(size_row)
        btns = QHBoxLayout()
        self.b_apply = QPushButton("Apply change")
        self.b_apply.setToolTip("Keep the moved / resized box for this whole stretch.")
        self.b_apply.clicked.connect(self._apply)
        self.b_ok = QPushButton("Approve (A)")
        self.b_ok.clicked.connect(lambda: self._decide("approve"))
        self.b_ex = QPushButton("Exclude (X)")
        self.b_ex.setToolTip("Leave this stretch out of the face analysis for this person.")
        self.b_ex.clicked.connect(lambda: self._decide("exclude"))
        self.b_reset = QPushButton("Reset")
        self.b_reset.setToolTip("Undo your decision and changes for this stretch.")
        self.b_reset.clicked.connect(lambda: self._decide("reset"))
        for b in (self.b_apply, self.b_ok, self.b_ex, self.b_reset):
            btns.addWidget(b)
        rv.addLayout(btns)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        v.addWidget(split, 1)
        QShortcut(QKeySequence("A"), self, activated=lambda: self._decide("approve"))
        QShortcut(QKeySequence("X"), self, activated=lambda: self._decide("exclude"))
        QShortcut(QKeySequence("F"), self, activated=self._toggle_frame)
        QShortcut(QKeySequence(Qt.Key_Left), right, activated=lambda: self._step(-1),
                  context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence(Qt.Key_Right), right, activated=lambda: self._step(1),
                  context=Qt.WidgetWithChildrenShortcut)
        self._enable(False)

    # -------------------------------------------------------------- loading
    def _enable(self, on):
        for w in (self.grid, self.big, self.size, self.b_apply, self.b_ok, self.b_ex, self.b_reset,
                  self.approve_rest, self.next_flag, *self.person_btns, self.f_prev, self.f_slider, self.f_next,
                  self.b_fout, self.b_rstart):
            w.setEnabled(on)
        if not on:
            self.range_from = None
            self._range_buttons()

    def clear(self, text=None):
        self.item = None
        self.cont.setText("Continue: analyse faces ▶")
        self.grid.clear()
        self.big.clear()
        self.big._pix = None
        self.seg_info.setText("")
        self.title.setText(text or "Nothing to review for this video.")
        self._enable(False)

    def load(self, item, labels, note=""):
        from .crops import load_crops
        if self.cap is not None:
            self.cap.release()
        self.item, self.labels = item, list(labels)
        self.run_note = note
        self.cap = cv2.VideoCapture(str(item.path))
        if any(load_crops(item.out_dir, l) is None for l in labels):
            self.clear("No crops for this video yet: run the tracking first.")
            return
        hexes = self.owner.colours_hex(labels)
        for i, b in enumerate(self.person_btns):
            b.setVisible(i < len(labels))
            b.setText(labels[i] if i < len(labels) else "")
            b.setStyleSheet(f"color: {hexes.get(labels[i], '#1f2328')};" if i < len(labels) else "")
        self.person_btns[self.person].setChecked(True)
        again = item.status in ("done", "stopped")
        self.cont.setText("Re-analyse faces with my changes ▶" if again else "Continue: analyse faces ▶")
        self.cont.setToolTip(
            "Run the face analysis again on this video's crops as they are now, with the face method chosen "
            "above. Tracking is kept; only the face results are replaced." if again else
            "Run the face analysis on the crops as they are now, for every video waiting for review.")
        self._enable(True)
        self._load_person()

    def _person_changed(self, i):
        self.person = i
        self._load_person()

    def _load_person(self):
        from .crops import load_crops, segments
        lab = self.labels[self.person]
        self.segs = segments(load_crops(self.item.out_dir, lab))
        n_flag = sum(s["flagged"] for s in self.segs)
        others = sum(s["flagged"] for l in self.labels if l != lab
                     for s in segments(load_crops(self.item.out_dir, l)))
        self.title.setText(getattr(self, "run_note", "") + f"<b>{self.item.name}</b> · {lab}: {len(self.segs)} stretches, "
                           f"<span style='color:#9a6700'><b>{n_flag} flagged</b></span>"
                           + (f" · other person: {others} flagged" if self.labels and len(self.labels) > 1 else ""))
        self.grid.clear()
        for sg in self.segs:
            it = QListWidgetItem(self._caption(sg))
            it.setSizeHint(QSize(118, 136))
            it.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            self._paint(it, sg)
            self.grid.addItem(it)
        self.sel = None
        self.range_from = None
        self._range_buttons()
        self.f_lbl.setText("")
        self.big.clear()
        self.big._pix = None
        self.seg_info.setText("Click a picture to look at that stretch.")
        job = start_job(self.owner, Job(self._thumbs_for, self.item.path, self.item.out_dir, lab, self.segs))
        job.finished.connect(self._thumbs_ready)

    @staticmethod
    def _thumbs_for(video, out_dir, lab, segs):
        from .crops import thumbnails
        return str(video), str(out_dir), lab, thumbnails(video, out_dir, lab, segs)

    def _thumbs_ready(self, res):
        video, out, lab, imgs = res
        if (self.item is None or video != str(self.item.path) or out != str(self.item.out_dir)
                or lab != self.labels[self.person] or len(imgs) != self.grid.count()):
            return                                       # pictures of a video or person no longer shown
        for i, img in enumerate(imgs):
            self.grid.item(i).setIcon(QIcon(to_pixmap(img)))

    @staticmethod
    def _caption(sg):
        m, sec = divmod(int(sg["start_s"]), 60)
        return (f"{m}:{sec:02d}" + SEG_MARK.get(sg["status"], "")
                + (" ⚠" if sg["flagged"] and sg["status"] == "auto" else "")
                + (f" −{sg['n_out']}" if sg.get("n_out") and sg["status"] != "excluded" else ""))

    @staticmethod
    def _paint(item, sg):
        from PySide6.QtGui import QColor
        key = "flagged" if sg["flagged"] and sg["status"] == "auto" else sg["status"]
        item.setBackground(QColor(SEG_COLOURS.get(key, "#ffffff")))
        item.setToolTip(("\n".join(sg["reasons"]) or "No warnings") + f"\nStatus: {sg['status']}"
                        + (f"\n{sg['n_out']} single frame(s) left out" if sg.get("n_out") else ""))

    # -------------------------------------------------------------- one stretch
    def _pick(self, row):
        if self.item is None or row < 0 or row >= len(self.segs):
            return
        self.sel = row
        self.pending = None
        self.size.blockSignals(True)
        self.size.setValue(100)
        self.size.blockSignals(False)
        self.size_lbl.setText("100%")
        self._set_frames(self.segs[row]["frames"].index(self.segs[row]["mid_frame"])
                         if getattr(self, "_enter_at", None) is None else self._enter_at)
        self._enter_at = None
        self.f_slider.setFocus()                     # so Left / Right step frames straight away
        self._draw()

    # -------------------------------------------------------------- frame by frame
    def _set_frames(self, pos):
        n = len(self.segs[self.sel]["frames"])
        pos = n - 1 if pos < 0 else min(pos, n - 1)
        self.frame_pos = pos
        self.f_slider.blockSignals(True)
        self.f_slider.setRange(0, max(n - 1, 0))
        self.f_slider.setValue(pos)
        self.f_slider.blockSignals(False)

    def _frame(self):
        if self.sel is None or self.sel >= len(self.segs):
            return None
        fr = self.segs[self.sel]["frames"]
        return fr[min(self.frame_pos, len(fr) - 1)]

    def _frame_moved(self, v):
        self.frame_pos = v
        self.pending = None
        self._draw()

    def _step(self, d):
        if self.item is None or self.sel is None:
            return
        n = len(self.segs[self.sel]["frames"])
        p = self.frame_pos + d
        if 0 <= p < n:
            self.f_slider.setValue(p)
        elif p < 0 and self.sel > 0:                 # cross into the neighbouring stretch
            self._enter_at = -1
            self.grid.setCurrentRow(self.sel - 1)
        elif p >= n and self.sel + 1 < len(self.segs):
            self._enter_at = 0
            self.grid.setCurrentRow(self.sel + 1)

    def _frame_is_out(self, fr):
        from .crops import frame_out, load_crops
        c = load_crops(self.item.out_dir, self.labels[self.person])
        hit = frame_out(c)[c.frame == fr]
        return bool(len(hit) and hit.iloc[0] == 1)

    def _toggle_frame(self):
        from .crops import set_frames
        fr = self._frame()
        if self.item is None or fr is None:
            return
        out = not self._frame_is_out(fr)
        lab = self.labels[self.person]
        if set_frames(self.item.out_dir, lab, [fr], out=out) == 0 and out:
            QMessageBox.information(self, APP_NAME, "This frame has no face crop, so there is nothing to leave out.")
            return
        applog.event("Review: frame %d %s · %s · %s", fr, "left out" if out else "put back", self.item.name, lab)
        self._refresh_frames()

    def _range_buttons(self):
        on = self.range_from is not None
        for b in (self.b_rout, self.b_rin, self.b_rcancel):
            b.setVisible(on)
        self.b_rstart.setVisible(not on)

    def _range_start(self):
        fr = self._frame()
        if fr is None:
            return
        self.range_from = fr
        self._range_buttons()
        self._draw()

    def _range_cancel(self):
        self.range_from = None
        self._range_buttons()
        self._draw()

    def _range_apply(self, out):
        from .crops import load_crops, set_frames
        fr = self._frame()
        if self.range_from is None or fr is None:
            return
        a, b = sorted((self.range_from, fr))
        lab = self.labels[self.person]
        c = load_crops(self.item.out_dir, lab)
        frames = c.frame[(c.frame >= a) & (c.frame <= b)].tolist()
        n = set_frames(self.item.out_dir, lab, frames, out=out)
        applog.event("Review: frames %d-%d %s (%d changed) · %s · %s", a, b, "left out" if out else "put back", n,
                     self.item.name, lab)
        self.range_from = None
        self._range_buttons()
        self._refresh_frames()

    def _refresh_frames(self):
        """After frames were left out or put back: update the captions of every stretch and redraw."""
        from .crops import load_crops, segments
        pos, sel = self.frame_pos, self.sel
        self.segs = segments(load_crops(self.item.out_dir, self.labels[self.person]))
        for r, sg in enumerate(self.segs):
            it = self.grid.item(r)
            if it is not None:
                it.setText(self._caption(sg))
                self._paint(it, sg)
        self.sel, self.frame_pos = sel, pos
        self._draw()

    def _draw(self, preview=None):
        from .crops import review_frame
        if self.item is None or self.sel is None or self.sel >= len(self.segs):
            return
        sg = self.segs[self.sel]
        lab = self.labels[self.person]
        other = next((l for l in self.labels if l != lab), None)
        col = self.owner.colours_bgr(self.labels).get(lab, COLOURS_BGR[0])
        fr = self._frame()
        img, box = review_frame(self.item.path, self.item.out_dir, lab, sg, colour=col, other_label=other,
                                cap=self.cap, frame=fr)
        if img is None:
            return
        out = box is not None and self._frame_is_out(fr)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        t = fr / fps
        self.f_lbl.setText(f"frame {self.frame_pos + 1} of {len(sg['frames'])} · {int(t) // 60}:{t % 60:05.2f}"
                           + (" · <b>left out</b>" if out else "") + (" · no crop" if box is None else ""))
        self.f_lbl.setTextFormat(Qt.RichText)
        self.b_fout.setText("Put frame back (F)" if out else "Leave frame out (F)")
        self.b_fout.setEnabled(box is not None)
        if self.range_from is not None:
            from .crops import load_crops
            a, b = sorted((self.range_from, fr))
            c = load_crops(self.item.out_dir, lab)
            n_in = int(((c.frame >= a) & (c.frame <= b) & (c.source != "none")).sum())
            ta, tb = a / fps, b / fps
            self.b_rout.setText(f"Leave these {n_in} frames out")
            self.b_rin.setText(f"Put these {n_in} frames back")
            self.b_rout.setToolTip(f"Frames {a}–{b} ({int(ta) // 60}:{ta % 60:05.2f} to {int(tb) // 60}:{tb % 60:05.2f}).")
            self.f_lbl.setText(self.f_lbl.text() + f" · <b style='color:#0969da'>range: {n_in} frames</b>")
        if box is None:                               # no crop on this frame: nothing to move
            self._box = None
            self.big.show_frame(img)
            self.seg_info.setText("No face crop on this frame (no face or body found).")
            return
        self._box = box
        if preview is not None:                       # show the moved / resized box before Apply
            cx, cy, s = preview
            cv2.rectangle(img, (int(cx - s / 2), int(cy - s / 2)), (int(cx + s / 2), int(cy + s / 2)),
                          (255, 255, 255), 2, cv2.LINE_AA)
        self.big.show_frame(img)
        m, sec = divmod(int(sg["start_s"]), 60)
        why = "; ".join(sg["reasons"]) if sg["reasons"] else "no warnings"
        self.seg_info.setText(f"<b>{m}:{sec:02d}–{int(sg['end_s']) // 60}:{int(sg['end_s']) % 60:02d}</b> · "
                              f"status: <b>{sg['status']}</b> · {why}. Grey cross = the other person's head."
                              + (f" · {sg['n_out']} frame(s) left out" if sg.get("n_out") else "")
                              + (f" · <b style='color:#0969da'>range started at frame {self.range_from}: step to its "
                                 "last frame, then press 'Leave … frames out'</b>" if self.range_from is not None else "")
                              + (" <b>White box = your change; press Apply.</b>" if preview is not None else ""))

    def _clicked(self, x, y):
        if self.sel is None or getattr(self, "_box", None) is None:
            return
        cx, cy, s = self._box
        self.pending = (x, y)
        self._draw(preview=(x, y, s * self.size.value() / 100.0))

    def _size_changed(self, v):
        self.size_lbl.setText(f"{v}%")
        if self.sel is None or getattr(self, "_box", None) is None:
            return
        cx, cy, s = self._box
        x, y = self.pending if self.pending else (cx, cy)
        self._draw(preview=(x, y, s * v / 100.0))

    def _apply(self):
        from .crops import load_crops, set_segment
        if self.sel is None or (self.pending is None and self.size.value() == 100):
            return
        lab = self.labels[self.person]
        sg = self.segs[self.sel]
        c = load_crops(self.item.out_dir, lab)
        hit = c[(c.frame == self._frame()) & (c.source != "none")]      # the frame shown when you clicked
        row = hit.iloc[0] if len(hit) else c[c.frame == sg["mid_frame"]].iloc[0]
        base_x, base_y = float(row.cx), float(row.cy)
        x, y = self.pending if self.pending else (base_x + float(row.edit_dx), base_y + float(row.edit_dy))
        scale = float(row.edit_scale) * self.size.value() / 100.0
        set_segment(self.item.out_dir, lab, sg, "edit", dx=x - base_x, dy=y - base_y, scale=scale)
        self._after_decision()

    def _picked_rows(self):
        return sorted(self.grid.row(x) for x in self.grid.selectedItems())

    def _selection_changed(self):
        n = len(self._picked_rows())
        many = f" {n}" if n > 1 else ""
        self.b_ok.setText(f"Approve{many} (A)")
        self.b_ex.setText(f"Exclude{many} (X)")
        self.b_reset.setText(f"Reset{many}")
        self.b_apply.setEnabled(self.item is not None and n <= 1)    # moving a box is for one stretch at a time

    def _decide(self, action):
        from .crops import set_segment
        if self.sel is None or self.item is None:
            return
        rows = self._picked_rows()
        if len(rows) > 1:                                   # the same decision for every selected stretch
            lab = self.labels[self.person]
            for r in rows:
                set_segment(self.item.out_dir, lab, self.segs[r], action)
            applog.event("Review: %s %d stretches · %s · %s", action, len(rows), self.item.name, lab)
            self._after_many(rows)
            return
        set_segment(self.item.out_dir, self.labels[self.person], self.segs[self.sel], action)
        self._after_decision(advance=action in ("approve", "exclude"))

    def _after_many(self, rows):
        from .crops import load_crops, segments, thumbnails
        lab = self.labels[self.person]
        self.segs = segments(load_crops(self.item.out_dir, lab))
        pics = thumbnails(self.item.path, self.item.out_dir, lab, [self.segs[r] for r in rows])
        for r, pic in zip(rows, pics):
            it = self.grid.item(r)
            it.setText(self._caption(self.segs[r]))
            self._paint(it, self.segs[r])
            it.setIcon(QIcon(to_pixmap(pic)))
        self._draw()

    def _after_decision(self, advance=False):
        from .crops import load_crops, segments, thumbnails
        lab = self.labels[self.person]
        self.segs = segments(load_crops(self.item.out_dir, lab))
        sg = self.segs[self.sel]
        it = self.grid.item(self.sel)
        it.setText(self._caption(sg))
        self._paint(it, sg)
        it.setIcon(QIcon(to_pixmap(thumbnails(self.item.path, self.item.out_dir, lab, [sg])[0])))
        self.pending = None
        self.size.blockSignals(True)
        self.size.setValue(100)
        self.size.blockSignals(False)
        self.size_lbl.setText("100%")
        if advance and self.sel + 1 < len(self.segs):
            self.grid.setCurrentRow(self.sel + 1)
        else:
            self._draw()

    def _approve_rest(self):
        from .crops import approve_rest, load_crops, segments
        if self.item is None:
            return
        flagged = sum(1 for lab in self.labels for sg in segments(load_crops(self.item.out_dir, lab))
                      if sg["status"] == "auto" and sg["flagged"])
        if flagged and QMessageBox.question(
                self, APP_NAME, f"{flagged} flagged (orange) stretch{'es' if flagged != 1 else ''} you have not "
                "looked at will be approved too.\n\nApprove all the rest?",
                QMessageBox.Yes | QMessageBox.Cancel) != QMessageBox.Yes:
            return
        n = sum(approve_rest(self.item.out_dir, lab)[0] for lab in self.labels)
        applog.event("Review: approved all the rest · %s · %d stretch(es), %d flagged", self.item.name, n, flagged)
        self._load_person()

    def _approve_unflagged(self):
        from .crops import approve_unflagged
        if self.item is None:
            return
        for lab in self.labels:
            approve_unflagged(self.item.out_dir, lab)
        self._load_person()

    def _goto_next_flag(self):
        start = (self.sel + 1) if self.sel is not None else 0
        for k in list(range(start, len(self.segs))) + list(range(0, start)):
            sg = self.segs[k]
            if sg["flagged"] and sg["status"] == "auto":
                self.grid.setCurrentRow(k)
                return
        QMessageBox.information(self, APP_NAME, "No unchecked flagged stretches left for this person.")


LIVE_TIP = ("Live camera: a quick preview with the face mesh and skeleton drawn by MediaPipe, and recording. "
            "The recording keeps the plain camera picture at a steady frame rate, with the computer's clock time "
            "for every frame (to line it up with fNIRS, EEG or other recordings) and, if ticked, the sound. "
            "Analyse the recording afterwards like any video: the preview is not the analysis. Recordings stay on "
            "this computer.")


class LivePanel(QWidget):
    """The 'Live camera' tab."""

    def __init__(self, owner):
        super().__init__()
        self.owner, self.job, self.last_saved = owner, None, None
        self.rec_started = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(8)
        bar = QFrame()
        bar.setObjectName("card")
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 8, 12, 8)
        h.setSpacing(8)
        self.cam = QComboBox()
        self.cam.setFixedWidth(150)
        self.cam.setToolTip("Which camera to use.")
        self.find_btn = QPushButton("Find cameras")
        self.find_btn.setToolTip("Look for cameras connected to this computer.")
        self.find_btn.clicked.connect(self.find)
        self.res = QComboBox()
        for w_, h_ in ((640, 480), (1280, 720), (1920, 1080)):
            self.res.addItem(f"{w_}×{h_}", (w_, h_))
        self.res.setCurrentIndex(1)
        self.res.setToolTip("Picture size asked from the camera (it may give the nearest size it supports).")
        self.sound = QCheckBox("Record sound")
        self.sound.setToolTip("Record the microphone too (saved as a separate WAV file and, when possible, inside the "
                              "video).")
        self.folder_btn = QPushButton("Change…")
        self.folder_btn.setToolTip("Choose the folder for recordings and their results.")
        self.folder_btn.clicked.connect(self.choose_folder)
        self.open_folder_btn = QPushButton("Open folder")
        self.open_folder_btn.setToolTip("Open the recordings folder in File Explorer.")
        self.open_folder_btn.clicked.connect(self.open_folder)
        self.preview_btn = QPushButton("Start preview")
        self.preview_btn.setObjectName("primary")
        self.preview_btn.clicked.connect(self.toggle_preview)
        self.rec_btn = QPushButton("●  Record")
        self.rec_btn.setToolTip("Start or stop recording. The preview keeps running.")
        self.rec_btn.clicked.connect(self.toggle_record)
        for w in (QLabel("Camera"), self.cam, self.find_btn, QLabel("Size"), self.res, self.sound):
            h.addWidget(w)
        h.addWidget(info_mark(LIVE_TIP))
        h.addStretch()
        h.addWidget(self.preview_btn)
        h.addWidget(self.rec_btn)
        v.addWidget(bar)
        frow = QHBoxLayout()
        frow.setContentsMargins(12, 0, 12, 0)
        self.folder_lbl = small("", "hint")
        self.folder_lbl.setTextFormat(Qt.RichText)
        self.folder_lbl.setWordWrap(True)
        frow.addWidget(self.folder_lbl, 1)
        frow.addWidget(self.folder_btn)
        frow.addWidget(self.open_folder_btn)
        v.addLayout(frow)
        self.view = VideoView()
        self.view.clear_frame("Press 'Find cameras', then 'Start preview'.")
        self.view.setToolTip(LIVE_TIP)
        v.addWidget(self.view, 1)
        row = QHBoxLayout()
        self.info = small("", "hint")
        self.info.setTextFormat(Qt.RichText)
        self.info.setWordWrap(True)
        row.addWidget(self.info, 1)
        self.analyse_btn = QPushButton("Analyse this recording ▶")
        self.analyse_btn.setToolTip("Add the last recording to the list and open it in the Analysis tab.")
        self.analyse_btn.clicked.connect(self.analyse_last)
        self.analyse_btn.setVisible(False)
        row.addWidget(self.analyse_btn)
        self.saved_folder_btn = QPushButton("Open folder")
        self.saved_folder_btn.setToolTip("Open the folder with this recording (its results will be saved next to it).")
        self.saved_folder_btn.clicked.connect(self.open_folder)
        self.saved_folder_btn.setVisible(False)
        row.addWidget(self.saved_folder_btn)
        v.addLayout(row)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._update_folder_tip()
        self._buttons()

    def folder(self):
        d = self.owner.prefs.value("live_folder", "")
        if not d:
            d = str(Path.home() / "Videos" / "FaceBody Studio recordings")
        return Path(d)

    def folder_chosen(self):
        return bool(self.owner.prefs.value("live_folder", ""))

    def _update_folder_tip(self):
        d = self.folder()
        note = "" if self.folder_chosen() else " <i>(not chosen yet; you will be asked at the first recording)</i>"
        self.folder_lbl.setText(f"Recordings and their results are saved in: <b>{d}</b>{note}. "
                                "Each recording's results go into a <code>&lt;recording name&gt;_facepose</code> "
                                "folder next to it.")
        self.folder_lbl.setToolTip(str(d))

    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Where should recordings and their results be saved?",
                                             str(self.folder()))
        if d:
            self.owner.prefs.setValue("live_folder", d)
            self._update_folder_tip()
        return bool(d)

    def open_folder(self):
        d = self.folder()
        if self.last_saved and Path(self.last_saved).exists() and self.sender() is self.saved_folder_btn:
            d = Path(self.last_saved).parent
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def find(self):
        from .live import find_cameras, microphone_available
        self.find_btn.setEnabled(False)
        self.info.setText("Looking for cameras…")
        QApplication.processEvents()
        cams = find_cameras()
        self.cam.clear()
        for c in cams:
            self.cam.addItem(f"Camera {c + 1}" if isinstance(c, int) else Path(c).name, c)
        mic = microphone_available()
        self.sound.setEnabled(mic)
        self.sound.setChecked(mic and self.owner.prefs.value("live_sound", True) in (True, "true"))
        self.info.setText(f"{len(cams)} camera(s) found." if cams else "No camera found. Is one connected, and is "
                          "the app allowed to use it (Windows Settings → Privacy → Camera)?")
        if not mic:
            self.sound.setToolTip("No microphone found, or the sounddevice package is not installed.")
        self.find_btn.setEnabled(True)
        self._buttons()

    def running(self):
        return self.job is not None

    def _buttons(self):
        run = self.running()
        self.preview_btn.setText("Stop preview" if run else "Start preview")
        self.preview_btn.setEnabled(run or self.cam.count() > 0)
        self.rec_btn.setEnabled(run)
        self.rec_btn.setText("■  Stop recording" if self.rec_started else "●  Record")
        for w in (self.cam, self.find_btn, self.res, self.folder_btn):
            w.setEnabled(not run)
        self.sound.setEnabled(not self.rec_started and self.sound.isEnabled() if run else self.sound.isEnabled())

    def toggle_preview(self):
        if self.running():
            self.stop()
            return
        o = self.owner
        if o.busy():
            QMessageBox.information(self, APP_NAME, "An analysis is running. The live camera can start when it ends.")
            return
        labels = o.names()
        self.job = start_job(o, LiveJob(self.cam.currentData(), self.res.currentData(), o.settings(), labels,
                                        dict(o.show_opts), o.colours_bgr(labels)))
        self.job.frame.connect(o._live_frame)
        self.job.status.connect(o._live_status)
        self.job.saved.connect(o._live_saved)
        self.job.finished.connect(o._live_ended)
        self.job.failed.connect(o._live_failed)
        self.view.set_badge("LIVE · preview only")
        self._buttons()

    def toggle_record(self):
        if not self.running():
            return
        if self.rec_started:
            self.job.rec_stop = True
            self.rec_started = None
            self.timer.stop()
        else:
            if not self.folder_chosen() and not self.choose_folder():
                self.info.setText("Recording not started: choose where recordings and their results should be saved.")
                return
            d = self.folder()
            d.mkdir(parents=True, exist_ok=True)
            base = d / f"recording_{time.strftime('%Y-%m-%d_%H%M%S')}"
            self.owner.prefs.setValue("live_sound", self.sound.isChecked())
            self.job.rec_request = (str(base), self.sound.isChecked() and self.sound.isEnabled())
            self.rec_started = time.time()
            self.timer.start(500)
            self.view.set_badge("● RECORDING")
        self._buttons()

    def _tick(self):
        if self.rec_started:
            el = time.time() - self.rec_started
            self.view.set_badge(f"● RECORDING {int(el // 60)}:{int(el % 60):02d}")

    def stop(self):
        if self.job is not None:
            self.job.stop()

    def ended(self):
        self.job = None
        self.rec_started = None
        self.timer.stop()
        self.view.set_badge("")
        self._buttons()

    def analyse_last(self):
        if self.last_saved and Path(self.last_saved).exists():
            self.owner.add_paths([self.last_saved])
            self.owner.tabs.setCurrentIndex(0)


# --------------------------------------------------------------- main window
PREP_TIP = ("Clean the body signals before synchrony. Nothing is cleaned until you press Apply; raw files are never "
            "changed. Cleaned files go to the run's results\\preprocessed folder, with every setting, the references "
            "and a Python script that rebuilds them.")

# step number -> (plain definition, what researchers commonly use)
PREP_HELP = {
    1: ("Each point has the model's own 0-1 score for how sure it is. Below the cut-off the point counts as missing.",
        "Common values: MediaPipe 0.5 (Kayis 2026). OpenPose 0.3 (duet, Efthimiou 2025), 0.8 (McNaughton 2026). "
        "ViTPose: no published value (0.6 is FaceBody Studio's own setting). DeepLabCut 0.2 (Passmore 2024)."),
    2: ("Swaps back left and right labels that flipped for a moment (mostly legs).",
        "No common value: none of the behavioural studies we read used this step. Left/right mix-ups are about as "
        "common as jitter, mostly on legs (Ronchi & Perona 2017)."),
    3: ("A point that leaps far away for a moment and comes back is a tracking glitch; it is removed.",
        "Our rule, judged against the person's own size like Passmore 2024's outlier check (which was scaled to the "
        "infant). Other studies checked by eye (Rocha 2022, duet, McNaughton 2026). A leap that does not come back is "
        "a real move and is kept."),
    4: ("A limb cannot suddenly get much longer; the point that caused it is removed.",
        "Used mainly in 3D and depth-camera work, not in the behavioural studies we read. In 2D video a limb looks "
        "shorter when it turns toward the camera, so only lengthening is checked."),
    5: ("A short gap is bridged with a straight line (or a smooth curve); longer gaps stay empty. Frames you "
        "excluded in Review stay empty unless you tick 'also frames excluded in Review'.",
        "Common values: up to 0.2 s (Passmore 2024), 0.33 s (Kayis 2026). Rocha 2022, duet and McNaughton 2026 set no "
        "limit (McNaughton filled gaps of up to 14 s)."),
    6: ("For handheld video: turns each frame so the trunk keeps its usual angle.",
        "Passmore 2024 (phone videos). Leave off for a fixed camera: it also removes real leaning."),
    7: ("Removes very slow wandering of the points. Only matters for the vertical-position measure.",
        "Common values: 0.01 Hz (Passmore 2024); below 1 Hz (Rocha 2022)."),
    8: ("Removes tiny frame-to-frame shaking that would otherwise count as movement.",
        "Common: Butterworth 5 Hz (Passmore 2024, at 25 frames/s); Gaussian over 8 frames (Rosales 2024, 30 frames/s); "
        "One Euro filter (Kayis 2026). A filter only works below half the frames analysed per second: at 10 frames/s, "
        "5 Hz removes very little; use 2-3 Hz for stronger smoothing."),
    9: ("Measures movement in the person's own body size (upper-arm length), so people filmed at different distances "
        "can be compared.",
        "Body size: Passmore 2024 (crown to mid-hip), Rosales 2024 (shoulder width), Gama 2025 (torso length), Reich "
        "2021. Pixels: duet, McNaughton 2026, Grinspun 2024."),
    10: ("Marks movement values far above the person's usual range.", "rMEA (Kleinbub & Ramseyer 2020): above 10 SD."),
    11: ("A second, MEA-style smoothing of the movement values.", "rMEA: 0.5 s moving average."),
    12: ("Warns when too little of a person or body region is usable.",
         "Common values: 80% (Kayis 2026, McNaughton 2026, duet), 70% (Passmore 2024)."),
}


class PreprocessPanel(QWidget):
    """The Preprocessing tab: twelve body steps, a plot the researcher controls, apply, export."""

    REGIONS = ("right_arm", "left_arm", "head", "torso", "right_hand", "left_hand", "right_leg", "left_leg", "whole_body")
    HELP = PREP_HELP

    def __init__(self, owner):
        super().__init__()
        from . import preprocess as P
        self.P = P
        self.owner = owner
        self.item = None
        self.labels = []
        self.model = "mediapipe"
        self.shown = False
        self._data = {}
        self._loading = False
        self.cfg_ = P.merge((owner.preprocess_settings() or {}).get("body"))
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.draw)
        top = QVBoxLayout(self)
        top.setContentsMargins(0, 6, 0, 0)
        top.setSpacing(8)

        top.addWidget(self._status_bar(0))

        body = QHBoxLayout()
        body.setSpacing(12)
        top.addLayout(body, 1)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 4, 0)
        lv.setSpacing(8)
        w = self.w = {}

        def spin(lo, hi, step, suf, dec=2):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setSuffix(suf)
            s.valueChanged.connect(self._changed)
            return s

        c0, g0 = self._card("Before cleaning · your Review crops decisions")
        cb = QCheckBox("Leave out frames excluded in Review crops")
        f0 = cb.font()
        f0.setWeight(QFont.DemiBold)
        cb.setFont(f0)
        cb.toggled.connect(self._changed)
        nb0 = QWidget()
        h0 = QHBoxLayout(nb0)
        h0.setContentsMargins(0, 0, 0, 0)
        h0.setSpacing(6)
        h0.addWidget(cb)
        h0.addWidget(self._info("Recommended. When you exclude a stretch or leave frames out for a person in Review "
                                "crops (for example because the two people were mixed up there), that person's body "
                                "points in those frames are left out too, before any other step, and the gaps are "
                                "not filled (unless you tick 'also frames excluded in Review' in step 5). The hands are left out with the body. Untick only if you excluded "
                                "frames for reasons that concern the face alone (say, a hand over the face) and want "
                                "to keep the body there."))
        h0.addStretch()
        g0.addWidget(nb0, 0, 0, 1, 2)
        self.review_lbl = small("", "hint")
        self.review_lbl.setWordWrap(True)
        g0.addWidget(self.review_lbl, 1, 0, 1, 2)
        cb._ctrls = []
        w["review_on"] = cb
        lv.addWidget(c0)

        c1, g1 = self._card("1 · Clean the tracking points")
        w["conf"] = spin(0.05, 1.0, 0.05, "")
        self.conf_lbl = QLabel("cut-off")
        w["conf_on"] = self._row(g1, 0, 1, "Remove unsure points", [self.conf_lbl, w["conf"]])
        w["swaps_on"] = self._row(g1, 1, 2, "Fix left/right swaps", [])
        w["jump_size"] = spin(0.2, 5.0, 0.1, " body size", 1)
        w["jump_back"] = spin(0.1, 2.0, 0.1, " s", 1)
        w["jumps_on"] = self._row(g1, 2, 3, "Remove sudden jumps", ["over", w["jump_size"], "back in", w["jump_back"]])
        w["limb_pct"] = spin(10, 200, 10, " % longer", 0)
        w["limbs_on"] = self._row(g1, 3, 4, "Check limb lengths", ["over", w["limb_pct"], "than usual"])
        w["gap_max"] = spin(0.0, 60.0, 0.05, " s")
        w["gap_any"] = QCheckBox("any length")
        w["gap_any"].setToolTip("Fill gaps of any length that have values on both sides. Not recommended: published "
                                "limits are 0.2-0.33 s, and long filled stretches are estimates, not measurements. "
                                "The report warns when gaps over 1 s are filled.")
        w["gap_any"].toggled.connect(self._changed)
        w["gap_method"] = QComboBox()
        w["gap_method"].addItem("straight line", "linear")
        w["gap_method"].addItem("smooth curve (PCHIP)", "pchip")
        w["gap_method"].setToolTip("Straight line: linear interpolation between the values on either side (the usual "
                                   "choice). Smooth curve: shape-preserving cubic interpolation (PCHIP; Fritsch & "
                                   "Carlson 1980; Fritsch & Butland 1984), which follows the trend on both sides and never overshoots them.")
        w["gap_method"].currentIndexChanged.connect(self._changed)
        w["gap_ex"] = QCheckBox("also frames excluded in Review")
        w["gap_ex"].setToolTip("Off (recommended): frames you excluded in Review crops stay empty. On: short stretches "
                               "you excluded are filled like any other gap (same length limit); they are marked "
                               "review_excluded+filled.")
        w["gap_ex"].toggled.connect(self._changed)
        w["gaps_on"] = self._row(g1, 4, 5, "Fill short gaps", ["up to", w["gap_max"], w["gap_any"], "by",
                                                            w["gap_method"], w["gap_ex"]])
        w["camera_on"] = self._row(g1, 5, 6, "Correct camera movement", [])
        w["drift_hz"] = spin(0.01, 2.0, 0.01, " Hz")
        w["drift_on"] = self._row(g1, 6, 7, "Remove slow drift", ["slower than", w["drift_hz"]])
        w["smooth_hz"] = spin(0.5, 15.0, 0.5, " Hz", 1)
        w["smooth_on"] = self._row(g1, 7, 8, "Smooth the points", ["keep below", w["smooth_hz"]])
        lv.addWidget(c1)

        c2, g2 = self._card("2 · Movement signal")
        w["measure"] = QComboBox()
        for k, text in (("speed", "speed"), ("motion_energy", "motion energy"), ("vertical", "vertical position")):
            w["measure"].addItem(text, k)
        w["measure"].currentIndexChanged.connect(self._changed)
        nb = QWidget()
        hl = QHBoxLayout(nb)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(6)
        lab = QLabel("Measure")
        f = lab.font()
        f.setWeight(QFont.DemiBold)
        lab.setFont(f)
        hl.addWidget(lab)
        hl.addWidget(self._info("What one value per frame means.\nSpeed: how fast the region's points move (Kayis 2026, "
                                "duet).\nMotion energy: summed movement of the region's points, like MEA (rMEA, duet)."
                                "\nVertical position: height of the region, e.g. head bounce (Grinspun 2024, Rocha 2022)."))
        hl.addStretch()
        g2.addWidget(nb, 0, 0)
        mw = QWidget()
        ml = QHBoxLayout(mw)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(w["measure"])
        ml.addStretch()
        g2.addWidget(mw, 0, 1)
        g2.addWidget(small("What one value per frame means.", "hint"), 1, 0, 1, 2)
        w["scale_on"] = self._row(g2, 1, 9, "Scale to body size", [])
        w["ext_sd"] = spin(3, 30, 1, " SD", 0)
        w["ext_remove"] = QCheckBox("remove them")
        w["ext_remove"].toggled.connect(self._changed)
        w["ext_on"] = self._row(g2, 2, 10, "Flag extreme values", ["above", w["ext_sd"], w["ext_remove"]])
        w["sm_win"] = spin(0.1, 3.0, 0.1, " s", 1)
        w["sm_on"] = self._row(g2, 3, 11, "Smooth the movement signal", ["over", w["sm_win"]])
        lv.addWidget(c2)

        c3, g3 = self._card("3 · Usability")
        w["us_min"] = QSpinBox()
        w["us_min"].setRange(0, 100)
        w["us_min"].setSuffix(" %")
        w["us_min"].valueChanged.connect(self._changed)
        w["us_on"] = self._row(g3, 0, 12, "Warn when usable data is below", [w["us_min"]])
        c3.layout().addWidget(small("Putting both people on one scale (z-score, or rMEA's own-SD scaling) happens in the "
                                    "synchrony step, so these files keep real units.", "hint"))
        lv.addWidget(c3)
        lv.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(560)
        body.addWidget(scroll, 11)

        body.addWidget(self._plot_card("Body region…", [("removed", "Shade where no value is left after cleaning."),
                                                         ("filled", "Dots where a short gap was filled."),
                                                         ("flagged", "Triangles at extreme values (step 10).")],
                                       ["Person", "Excluded", "Unsure", "Swapped", "Jumps", "Limbs", "Filled", "Flagged", "Usable"],
                                       "For this body region: % of frames excluded in Review crops; % of its points each "
                                       "step removed (unsure, jumps, limbs), "
                                       "swapped back or filled; number of flagged extreme values; % of frames with a "
                                       "usable value.", 8), 10)
        from .engine import REGION_NAMES
        for r in self.REGIONS:
            self.region.addItem(REGION_NAMES.get(r, r.replace("_", " ").capitalize()), r)

        top.addLayout(self._footer("Save a stand-alone Python script (numpy, pandas, scipy) with these exact steps and "
                                   "settings for the selected video. It gives the same numbers as the app."))

        self._set_cfg(self.cfg_)
        self.load(None)

    # ------------------------------------------------------------------ building blocks
    def _status_bar(self, side):
        """Slim status line: Body | Face switch, video, cleaned or not, Defaults."""
        st = QFrame()
        st.setObjectName("prepstatus")
        self.status_frame = st
        sh = QHBoxLayout(st)
        sh.setContentsMargins(8, 2, 6, 2)
        sh.setSpacing(10)
        st.setStyleSheet("QPushButton#seg { padding: 2px 8px; font-size: 12px; } "
                         "QPushButton#slim { padding: 2px 10px; font-size: 12px; } QLabel { font-size: 12px; }")
        seg = QFrame()
        seg.setObjectName("segbox")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(2, 2, 2, 2)
        sl.setSpacing(2)
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        for i, nm in enumerate(("Body", "Face")):
            b = QPushButton(nm)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setChecked(i == side)
            b.setToolTip(f"Clean the {nm.lower()} signals.")
            b.clicked.connect(lambda _=False, i=i: self.owner.prep_side(i))
            grp.addButton(b)
            sl.addWidget(b)
        self.side_buttons = grp
        sh.addWidget(seg)
        self.video_lbl = QLabel("")
        sh.addWidget(self.video_lbl)
        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        sh.addWidget(self.status_lbl, 1)
        b = QPushButton("Defaults")
        b.setObjectName("slim")
        b.setToolTip("Back to the recommended steps and values (from the published studies we read).")
        b.clicked.connect(self.defaults)
        sh.addWidget(b)
        return st

    def _plot_card(self, choose_text, marks, headers, table_tip, steps_n=None):
        """The PLOT card: who, what, which step, Show; raw/cleaned and marks; figure; table; note."""
        right = QFrame()
        right.setObjectName("card")
        rv = QVBoxLayout(right)
        rv.setContentsMargins(14, 10, 14, 10)
        rv.setSpacing(6)
        right.setStyleSheet("QCheckBox, QComboBox, QLabel { font-size: 12px; } QPushButton#seg { padding: 3px 9px; "
                            "font-size: 12px; } QPushButton#slim { padding: 3px 10px; font-size: 12px; } "
                            "QComboBox { min-height: 18px; padding: 2px 6px; }")
        h = QLabel("PLOT")
        h.setObjectName("h")
        rv.addWidget(h)
        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self.who_box = QFrame()
        self.who_box.setObjectName("segbox")
        self.who_l = QHBoxLayout(self.who_box)
        self.who_l.setContentsMargins(2, 2, 2, 2)
        self.who_l.setSpacing(2)
        self.who_group = QButtonGroup(self)
        self.who_group.setExclusive(True)
        self.who_group.buttonClicked.connect(lambda _: self._view_changed())
        r1.addWidget(self.who_box)
        r1.addSpacing(6)
        self.region = QComboBox()
        self.region.addItem(choose_text, None)
        self.region.currentIndexChanged.connect(lambda _: self._view_changed())
        r1.addWidget(self.region)
        self.step = QComboBox()
        self.step.addItem("after all steps", 12)
        self.step.addItem("raw only", 0)
        for n, _, name in self.P.STEPS[:steps_n or 11]:
            self.step.addItem(f"after step {n}: {name.lower()}", n)
        self.step.setToolTip("Show the cleaned signal as it is after a given step, to see what each step does.")
        self.step.currentIndexChanged.connect(lambda _: self._view_changed())
        r1.addWidget(self.step)
        r1.addStretch()
        self.b_show = QPushButton("Show")
        self.b_show.setObjectName("primary")
        self.b_show.setToolTip("Draw the signal with the settings on the left. Nothing is saved.")
        self.b_show.clicked.connect(self.show_plot)
        r1.addWidget(self.b_show)
        rv.addLayout(r1)
        r2 = QHBoxLayout()
        r2.setSpacing(12)
        self.draw_raw = QCheckBox("Raw")
        self.draw_clean = QCheckBox("Cleaned")
        r2.addWidget(self.draw_raw)
        r2.addWidget(self.draw_clean)
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #d0d7de;")
        r2.addWidget(sep)
        self.mark = {}
        for k, tip in marks:
            self.mark[k] = QCheckBox(k.capitalize())
            self.mark[k].setToolTip(tip)
            r2.addWidget(self.mark[k])
        for c in [self.draw_raw, self.draw_clean] + list(self.mark.values()):
            c.setChecked(True)
            c.toggled.connect(lambda _: self._view_changed())
        r2.addStretch()
        self.b_save = QPushButton("Save image…")
        self.b_save.setObjectName("slim")
        self.b_save.setToolTip("Save the plot as PNG, PDF or SVG (300 dpi).")
        self.b_save.clicked.connect(self.save_plot)
        r2.addWidget(self.b_save)
        rv.addLayout(r2)
        self.fig = Figure(figsize=(6, 4.2), dpi=100, facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(300)
        self.canvas.setToolTip("Scroll to zoom in time · drag to move · double-click to see the whole video")
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_drag)
        self.canvas.mpl_connect("button_release_event", lambda e: setattr(self, "_drag", None))
        self._drag = None
        rv.addWidget(self.canvas, 1)
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setFixedHeight(84)
        self.table.setStyleSheet("QTableWidget { font-size: 11px; } QHeaderView::section { font-size: 11px; padding: 3px; }")
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setToolTip(table_tip)
        rv.addWidget(self.table)
        self.note = small("", "hint")
        rv.addWidget(self.note)
        return right

    def _footer(self, export_tip):
        foot = QHBoxLayout()
        self.b_export = QPushButton("Export pipeline as Python…")
        self.b_export.setToolTip(export_tip)
        self.b_export.clicked.connect(self.export)
        foot.addWidget(self.b_export)
        self.b_open = QPushButton("Open preprocessed folder")
        self.b_open.clicked.connect(self.open_folder)
        foot.addWidget(self.b_open)
        foot.addStretch()
        foot.addWidget(small("Files are written only when you apply.", "hint"))
        self.b_one = QPushButton("Apply to this video")
        self.b_one.clicked.connect(lambda: self.apply(False))
        foot.addWidget(self.b_one)
        self.b_all = QPushButton("Apply to all analysed videos")
        self.b_all.setObjectName("primary")
        self.b_all.clicked.connect(lambda: self.apply(True))
        foot.addWidget(self.b_all)
        return foot

    def _who_buttons(self):
        for b in list(self.who_group.buttons()):
            self.who_group.removeButton(b)
            self.who_l.removeWidget(b)
            b.setParent(None)
            b.deleteLater()
        for nm in self.labels + (["Both"] if len(self.labels) > 1 else []):
            b = QPushButton(nm)
            b.setObjectName("seg")
            b.setCheckable(True)
            self.who_group.addButton(b)
            self.who_l.addWidget(b)

    @staticmethod
    def _info(tip):
        q = QLabel("?")
        q.setObjectName("info")
        q.setToolTip(tip)
        return q

    @staticmethod
    def _card(title):
        fr = QFrame()
        fr.setObjectName("card")
        v = QVBoxLayout(fr)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(6)
        h = QLabel(title.upper())
        h.setObjectName("h")
        v.addWidget(h)
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(2)
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        return fr, g

    def _row(self, g, r, n, name, ctrls):
        plain, common = self.HELP[n]
        cb = QCheckBox(f"{n}  {name}")
        f = cb.font()
        f.setWeight(QFont.DemiBold)
        cb.setFont(f)
        cb.toggled.connect(self._changed)
        nb = QWidget()
        hl = QHBoxLayout(nb)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(6)
        hl.addWidget(cb)
        hl.addWidget(self._info(common))
        hl.addStretch()
        g.addWidget(nb, 2 * r, 0)
        wrap = QWidget()
        cl = QHBoxLayout(wrap)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(6)
        made = []
        for c in ctrls:
            if isinstance(c, str):
                c = QLabel(c)
            cl.addWidget(c)
            made.append(c)
        cl.addStretch()
        g.addWidget(wrap, 2 * r, 1)
        g.addWidget(small(plain, "hint"), 2 * r + 1, 0, 1, 2)
        cb._ctrls = made
        return cb

    # ------------------------------------------------------------------ settings <-> widgets
    def _set_cfg(self, c):
        self._loading = True
        w = self.w
        w["review_on"].setChecked(c["review"]["on"])
        w["conf_on"].setChecked(c["conf"]["on"])
        w["conf"].setValue(float(c["conf"]["values"].get(self.model, 0.5)))
        w["swaps_on"].setChecked(c["swaps"]["on"])
        w["jumps_on"].setChecked(c["jumps"]["on"])
        w["jump_size"].setValue(float(c["jumps"]["size"]))
        w["jump_back"].setValue(float(c["jumps"]["back_s"]))
        w["limbs_on"].setChecked(c["limbs"]["on"])
        w["limb_pct"].setValue(float(c["limbs"]["pct"]))
        w["gaps_on"].setChecked(c["gaps"]["on"])
        w["gap_max"].setValue(float(c["gaps"]["max_s"]))
        w["gap_any"].setChecked(bool(c["gaps"].get("any_length", False)))
        w["gap_method"].setCurrentIndex(max(0, w["gap_method"].findData(c["gaps"].get("method", "linear"))))
        w["gap_ex"].setChecked(bool(c["gaps"].get("fill_excluded", False)))
        w["camera_on"].setChecked(c["camera"]["on"])
        w["drift_on"].setChecked(c["drift"]["on"])
        w["drift_hz"].setValue(float(c["drift"]["cutoff_hz"]))
        w["smooth_on"].setChecked(c["smooth_points"]["on"])
        w["smooth_hz"].setValue(float(c["smooth_points"]["cutoff_hz"]))
        w["measure"].setCurrentIndex(max(0, w["measure"].findData(c["measure"]["kind"])))
        w["scale_on"].setChecked(c["scale"]["on"])
        w["ext_on"].setChecked(c["extremes"]["on"])
        w["ext_sd"].setValue(float(c["extremes"]["sd"]))
        w["ext_remove"].setChecked(bool(c["extremes"]["remove"]))
        w["sm_on"].setChecked(c["smooth_movement"]["on"])
        w["sm_win"].setValue(float(c["smooth_movement"]["win_s"]))
        w["us_on"].setChecked(c["usability"]["on"])
        w["us_min"].setValue(int(c["usability"]["min_pct"]))
        self._loading = False
        self._enable()

    def cfg(self):
        w = self.w
        c = self.P.merge(self.cfg_)
        c["review"]["on"] = w["review_on"].isChecked()
        c["conf"]["on"] = w["conf_on"].isChecked()
        c["conf"]["values"][self.model] = round(w["conf"].value(), 2)
        c["swaps"]["on"] = w["swaps_on"].isChecked()
        c["jumps"].update(on=w["jumps_on"].isChecked(), size=round(w["jump_size"].value(), 1),
                          back_s=round(w["jump_back"].value(), 1))
        c["limbs"].update(on=w["limbs_on"].isChecked(), pct=round(w["limb_pct"].value(), 0))
        c["gaps"].update(on=w["gaps_on"].isChecked(), max_s=round(w["gap_max"].value(), 2),
                         any_length=w["gap_any"].isChecked(), method=w["gap_method"].currentData(),
                         fill_excluded=w["gap_ex"].isChecked())
        c["camera"]["on"] = w["camera_on"].isChecked()
        c["drift"].update(on=w["drift_on"].isChecked(), cutoff_hz=round(w["drift_hz"].value(), 2))
        c["smooth_points"].update(on=w["smooth_on"].isChecked(), cutoff_hz=round(w["smooth_hz"].value(), 1))
        c["measure"]["kind"] = w["measure"].currentData()
        c["scale"]["on"] = w["scale_on"].isChecked()
        c["extremes"].update(on=w["ext_on"].isChecked(), sd=round(w["ext_sd"].value(), 0), remove=w["ext_remove"].isChecked())
        c["smooth_movement"].update(on=w["sm_on"].isChecked(), win_s=round(w["sm_win"].value(), 1))
        c["usability"].update(on=w["us_on"].isChecked(), min_pct=float(w["us_min"].value()))
        return c

    def _enable(self):
        for k in ("conf_on", "swaps_on", "jumps_on", "limbs_on", "gaps_on", "camera_on", "drift_on", "smooth_on",
                  "scale_on", "ext_on", "sm_on", "us_on"):
            for c in self.w[k]._ctrls:
                c.setEnabled(self.w[k].isChecked())
        self.w["gap_max"].setEnabled(self.w["gaps_on"].isChecked() and not self.w["gap_any"].isChecked())
        busy = self.owner.busy()
        has = bool(self.labels)
        self.b_one.setEnabled(has and not busy)
        self.b_export.setEnabled(has)
        self.b_open.setEnabled(has and self.P.out_folder(self._dir(self.item)).exists())
        self.b_all.setEnabled(not busy and any(self._has_body(it) for it in self.owner.items))
        self.b_show.setEnabled(has and self.region.currentData() is not None and self.who_group.checkedButton() is not None)
        self.b_save.setEnabled(self.shown)

    def _changed(self, *_):
        if self._loading:
            return
        self.cfg_ = self.cfg()
        self.owner.save_preprocess_settings(self.cfg_, "body")
        self._enable()
        self._update_status()
        if self.shown:
            self._timer.start(250)

    def _view_changed(self):
        self._enable()
        if self.shown:
            self._timer.start(150)

    def defaults(self):
        self.cfg_ = self.P.merge({})
        self._set_cfg(self.cfg_)
        self._changed()

    # ------------------------------------------------------------------ video
    MODULE = "body"

    def _dir(self, it):
        """The run folder this side works on: the run shown in the app if it has this side's results (body or
        face), otherwise the newest run of the video that has them. None when no run has them."""
        if it is None:
            return None
        key = (str(it.path), it.run)
        cache = self.__dict__.setdefault("_dirs", {})
        if key in cache:
            return cache[key][0]
        import copy as _copy
        names = [it.run] + [n for n, _ in it.runs() if n != it.run] if it.run is not None else [n for n, _ in it.runs()]
        found = (None, None)
        for name in names:
            try:
                x = _copy.copy(it)
                x.run = name
                d = x.out_dir
                summ = json.loads((d / "summary.json").read_text())
                if summ.get("stage", "done") != "done" or not (summ.get("modules") or {}).get(self.MODULE, True):
                    continue
                if self.MODULE == "face" and not any((d / f"au_{l}.csv").exists() for l in summ.get("labels", [])):
                    continue
                found = (d, name)
                break
            except Exception:
                continue
        cache[key] = found
        return found[0]

    def _run_name(self, it):
        self._dir(it)
        return self.__dict__.get("_dirs", {}).get((str(it.path), it.run), (None, None))[1] if it is not None else None

    def _run_note(self, it):
        """Shown when this side uses another run than the one chosen in the Results tab."""
        name = self._run_name(it)
        if name is None or name == it.run:
            return ""
        return f" · <span style='color:#656d76'>from run {run_label(name)}</span>"

    def _has_body(self, it):
        """This video has results for this side (in the shown run or an earlier one)."""
        return it is not None and it.status == "done" and self._dir(it) is not None

    def load(self, it):
        """A video was selected: nothing is drawn until the researcher chooses and presses Show."""
        self._dirs = {}
        self.item = it
        self.labels = []
        self._data = {}
        self.shown = False
        if self._has_body(it):
            try:
                summ = json.loads((self._dir(it) / "summary.json").read_text())
                self.labels = list(summ.get("labels") or [])
                self.model = self.P.model_key(summ)
            except Exception:
                self.labels = []
        self._who_buttons()
        self._loading = True
        self.w["conf"].setValue(float(self.cfg_["conf"]["values"].get(self.model, 0.5)))
        self.conf_lbl.setText(f"{self.P.MODEL_NAMES.get(self.model, self.model)} cut-off")
        self._loading = False
        name = self.P.MODEL_NAMES.get(self.model, self.model)
        if it is not None and self.labels:
            rate = (it.info or {}).get("fps")
            self.video_lbl.setText(f"<b>{it.name}</b> · body points: {name}" + self._run_note(it))
        else:
            self.video_lbl.setText(f"<b>{it.name}</b>" if it is not None else "")
        self.table.setRowCount(0)
        self.note.setText("")
        self._update_status()
        self._enable()
        if it is None:
            self._message("No video selected", "Select an analysed video in the list on the left.")
        elif not self.labels:
            self._message("No body results for this video", "No run of this video has body results. Analyse it with "
                                                              "Body switched on, then come back.")
        else:
            self._message("Nothing shown yet", "Choose who and which body region, tick what to draw,\nthen press "
                                               "Show. Nothing is saved until you press Apply.")

    def _update_status(self):
        it = self.item
        if it is None or not self.labels:
            self.status_lbl.setText("")
            self.status_frame.setStyleSheet(self.status_frame.styleSheet().split("QFrame#prepstatus")[0]
                                            + "QFrame#prepstatus { background: white; border: 1px solid #e3e6ea; "
                                              "border-radius: 6px; }")
            return
        info = self.P.saved_info(self._dir(it))
        cfg_now = self.cfg()
        body_side = hasattr(self, "review_lbl")      # the Face side shares this status line
        now = {lab: len(self.P.review_excluded_frames(self._dir(it), lab)) for lab in self.labels} if body_side else {}
        if not body_side:
            pass
        elif any(now.values()):
            self.review_lbl.setText("Excluded in Review crops: " + ", ".join(f"{lab} {n} frame{'s' if n != 1 else ''}"
                                                                            for lab, n in now.items() if n)
                                    + ("." if cfg_now["review"]["on"] else " (kept in the body results: box unticked)."))
        else:
            self.review_lbl.setText("Nothing was excluded in Review crops for this video, so this changes nothing here.")
        if info is None:
            txt, col = ("<span style='color:#bf8700'>●</span> Not cleaned yet <span style='color:#656d76'>· settings "
                        "are applied only when you press Apply</span>"), "#bf8700"
        else:
            when = str(info.get("made", ""))[:16].replace("T", " ")
            saved_ex = {lab: int((info.get("people", {}).get(lab) or {}).get("review_excluded_frames", 0) or 0)
                        for lab in self.labels} if body_side else {}
            want_ex = (now if cfg_now["review"]["on"] else {lab: 0 for lab in self.labels}) if body_side else {}
            if saved_ex != want_ex and json.dumps(self.P.merge(info.get("settings")), sort_keys=True) == \
                    json.dumps(cfg_now, sort_keys=True):
                txt, col = (f"<span style='color:#bf8700'>●</span> Cleaned {when}, before your latest Review crops "
                            f"changes <span style='color:#656d76'>· press Apply to update the files</span>"), "#bf8700"
            elif json.dumps(self.P.merge(info.get("settings")), sort_keys=True) == json.dumps(cfg_now, sort_keys=True):
                txt, col = (f"<span style='color:#1a7f37'>●</span> Cleaned {when} <span style='color:#656d76'>· with "
                            f"these settings</span>"), "#1a7f37"
            else:
                txt, col = (f"<span style='color:#bf8700'>●</span> Cleaned {when} with other settings "
                            f"<span style='color:#656d76'>· press Apply to update the files</span>"), "#bf8700"
        self.status_lbl.setText(txt)
        self.status_frame.setStyleSheet(self.status_frame.styleSheet().split("QFrame#prepstatus")[0]
                                        + f"QFrame#prepstatus {{ background: white; border: 1px solid #e3e6ea; "
                                          f"border-left: 3px solid {col}; border-radius: 6px; }}")

    def _message(self, title, text):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.56, title, ha="center", fontsize=13, color="#57606a", weight="bold")
        ax.text(0.5, 0.45, text, ha="center", va="top", fontsize=10, color="#656d76")
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ plot
    def show_plot(self):
        self.shown = True
        self._enable()
        self.draw()

    def _person_data(self, lab):
        if lab not in self._data:
            self._data[lab] = self.P.load_person(self._dir(self.item), lab)
        return self._data[lab]

    def draw(self):
        if not self.shown or not self.labels:
            return
        who = self.who_group.checkedButton()
        region = self.region.currentData()
        if who is None or region is None:
            return
        people = self.labels if who.text() == "Both" else [who.text()]
        step = self.step.currentData()
        cfg = self.cfg()
        self.fig.clear()
        axes = self.fig.subplots(len(people), 1, sharex=True, squeeze=False)[:, 0]
        colours = self.owner.colours_hex(self.labels)
        self.table.setRowCount(0)
        warns = []
        for ax, lab in zip(axes, people):
            try:
                d = self._person_data(lab)
                r = self.P.preview(self._dir(self.item), lab, cfg, region, step=step, data=d)
            except Exception as e:
                traceback.print_exc()
                r, d = None, None
                warns.append(f"{lab}: could not draw ({e})")
            ax.set_title(f"{lab} · {self.region.currentText()}", fontsize=10, loc="left")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r is None:
                ax.text(0.5, 0.5, "No body points for this person.", ha="center", transform=ax.transAxes, color="#656d76")
                continue
            if r["warning"]:
                warns.append(f"{lab}: {r['warning']}")
            t = r["t"]
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
            gone = ~np.isfinite(r["clean"]) & np.isfinite(r["raw"])
            if self.mark["removed"].isChecked() and self.draw_clean.isChecked():
                for s, e in self.P.nan_runs(gone):
                    ax.axvspan(t[s] - dt / 2, t[min(e, len(t)) - 1] + dt / 2, color="#cf222e", alpha=0.12, lw=0)
            if self.draw_raw.isChecked():                # wide light line under the cleaned one: visible everywhere
                ax.plot(t, r["raw"], color="#b8c0c8", lw=2.6, alpha=0.8, label="raw", zorder=1)
            if self.draw_clean.isChecked():
                ax.plot(t, r["clean"], color=colours.get(lab, ACCENT), lw=1.2, zorder=2,
                        label="cleaned" if step == 12 else ("raw only" if step == 0 else f"after step {step}"))
                f = np.flatnonzero(r["filled"] & np.isfinite(r["clean"]))
                if self.mark["filled"].isChecked() and len(f):
                    ax.plot(t[f], r["clean"][f], "o", ms=3, mfc="white", mec="#bf8700", label="filled")
                x = np.flatnonzero(r["extreme"] & np.isfinite(r["clean"]))
                if self.mark["flagged"].isChecked() and len(x):
                    ax.plot(t[x], r["clean"][x], "^", ms=5, color="#cf222e", label="flagged")
            ax.set_ylabel(r["unit"], fontsize=9)
            ax.tick_params(labelsize=8)
            hs, ls = ax.get_legend_handles_labels()
            if self.mark["removed"].isChecked() and self.draw_clean.isChecked() and gone.any():
                from matplotlib.patches import Patch
                hs.append(Patch(facecolor="#cf222e", alpha=0.25, lw=0))
                ls.append("shaded: no value left after cleaning")
            if hs:
                leg = ax.legend(hs, ls, frameon=False, fontsize=8, ncol=len(hs) if len(hs) < 5 else 3, loc="upper right")
                leg.set_in_layout(False)
            s = r["stats"]
            row = self.table.rowCount()
            self.table.insertRow(row)
            lim = cfg["usability"]["min_pct"]
            vals = [lab, f"{s.get('review_excluded_pct', 0):.1f}%", f"{s.get('unsure_pct', 0):.1f}%",
                    f"{s.get('swapped_pct', 0):.1f}%", f"{s.get('jump_pct', 0):.1f}%",
                    f"{s.get('limb_pct', 0):.1f}%", f"{s.get('filled_pct', 0):.1f}%", str(int(s.get('extreme_values', 0))),
                    f"{s.get('usable_pct', 0):.0f}%" + ("  ⚠" if cfg["usability"]["on"] and s.get("usable_pct", 0) < lim else "")]
            for j, v in enumerate(vals):
                self.table.setItem(row, j, QTableWidgetItem(v))
        axes[-1].set_xlabel("time (s)", fontsize=9)
        self._full_x = axes[-1].get_xlim()
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.note.setText(" ".join(warns) if warns else "Scroll on the plot to zoom in time, drag to move, double-click "
                                                        "to see the whole video. Nothing is saved until you apply.")

    def _on_scroll(self, e):
        if not self.shown or e.inaxes is None or e.xdata is None:
            return
        lo, hi = e.inaxes.get_xlim()
        f = 0.8 if e.button == "up" else 1.25
        full = getattr(self, "_full_x", (lo, hi))
        lo, hi = e.xdata - (e.xdata - lo) * f, e.xdata + (hi - e.xdata) * f
        lo, hi = max(lo, full[0]), min(hi, full[1])
        if hi - lo > 0.5:
            e.inaxes.set_xlim(lo, hi)
            self.canvas.draw_idle()

    def _on_press(self, e):
        if not self.shown or e.inaxes is None:
            return
        if e.dblclick:
            if hasattr(self, "_full_x"):
                e.inaxes.set_xlim(*self._full_x)
                self.canvas.draw_idle()
            return
        self._drag = (e.xdata, e.inaxes.get_xlim())

    def _on_drag(self, e):
        if self._drag is None or e.inaxes is None or e.xdata is None:
            return
        x0, (lo, hi) = self._drag
        d = x0 - e.xdata
        full = getattr(self, "_full_x", (lo, hi))
        d = max(full[0] - lo, min(full[1] - hi, d))
        e.inaxes.set_xlim(lo + d, hi + d)
        self.canvas.draw_idle()

    def save_plot(self):
        if not self.shown or self.item is None:
            return
        start = self.P.out_folder(self._dir(self.item))
        start.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save plot as image", str(start / "preprocessing_plot.png"),
                                              "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            self.fig.savefig(path, dpi=300, bbox_inches="tight")
            self.note.setText(f"Plot saved: {Path(path).name}")

    # ------------------------------------------------------------------ actions
    def apply(self, all_videos):
        if self.owner.busy():
            return
        items = [it for it in self.owner.items if self._has_body(it)] if all_videos else [self.item]
        cfg = self.cfg()
        done, failed, warns = 0, [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for it in items:
                if it is None:
                    continue
                try:
                    labels = json.loads((self._dir(it) / "summary.json").read_text()).get("labels") or []
                    info = self.P.run_body(self._dir(it), labels, cfg)
                    warns += [f"{it.name} · {w}" for w in info.get("warnings", [])]
                    done += 1
                    applog.event("Preprocessing applied to %s", it.name)
                except Exception as e:
                    traceback.print_exc()
                    failed.append(f"{it.name}: {e}")
                QApplication.processEvents()
        finally:
            QApplication.restoreOverrideCursor()
        self._update_status()
        self._enable()
        msg = f"Cleaned body signals saved for {done} video{'s' if done != 1 else ''} (results\\preprocessed); raw and cleaned averages side by side in summary_raw_vs_cleaned.csv."
        if failed or warns:
            QMessageBox.warning(self, "Preprocessing", msg + ("\n\nCould not preprocess:\n" + "\n".join(failed) if failed else "")
                                + ("\n\nWarnings:\n" + "\n".join(warns) if warns else ""))
        self.note.setText(msg)

    def export(self):
        it = self.item
        if it is None:
            return
        start = self.P.out_folder(self._dir(it))
        start.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Export pipeline as Python", str(start / "preprocessing_pipeline.py"),
                                              "Python script (*.py)")
        if not path:
            return
        try:
            res = self.P.export_for(self._dir(it), self.labels, self.cfg(), path)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "Export pipeline", f"Could not export the pipeline: {e}")
            return
        if res is None:
            QMessageBox.information(self, "Export pipeline", "This video has no body points to export a pipeline for.")
            return
        applog.event("Preprocessing pipeline exported: %s", path)
        self.note.setText(f"Pipeline saved: {Path(path).name}. Run it with Python to get the same files.")

    def open_folder(self):
        if self.item is not None:
            d = self.P.out_folder(self._dir(self.item))
            if d.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))


# face step number -> (plain definition, values used in published studies only)
PREP_HELP_FACE = {
    1: ("The face method's own 0-1 score for how sure it is. Below the cut-off the frame counts as missing. Only "
        "OpenFace saves this score.",
        "Published values: OpenFace 0.7 (Tanaka 2025), 0.75 (Hsu & Sato 2023); Py-Feat 0.75 (Hsu & Sato 2023); "
        "FaceReader 0.6 (Hsu & Sato 2023)."),
    2: ("Frames where the face was lost, or every AU is exactly zero, count as missing, not as a neutral face.",
        "All-zero rows treated as missing: Fora 2026. Hsu & Sato 2023 found 45% of OpenFace AU12 trials all zero and "
        "removed them."),
    3: ("Frames where the app was unsure who was who (two faces close together) are left out.",
        "No published value: FaceBody Studio's own check of who is who."),
    4: ("Faces narrower than the limit give unreliable AUs and are left out.",
        "No published cut-off for face width."),
    5: ("The face jumps away for a moment and comes back: a tracking glitch, for example the other person's face "
        "picked up. A move that does not come back is kept.",
        "No published value; the same leap-and-return rule as the body steps, in face widths."),
    6: ("Face much wider or narrower than this person's usual size: often a wrong face. Infants move closer and "
        "further away, so this can remove real frames.",
        "No published value."),
    7: ("Head turned sideways beyond the limit; AUs are not reliable then. A person whose face is turned in most "
        "frames gets a warning: their AUs cannot be measured from that camera angle.",
        "Published values: FaceReader stops at 30 degrees (Zaharieva 2024); Py-Feat loses accuracy at 45 degrees "
        "(Cheong 2023)."),
    8: ("A short gap is bridged with a straight line (or a smooth curve); longer gaps stay empty. Frames you "
        "excluded in Review stay empty unless you tick 'also frames excluded in Review'.",
        "None of the face studies we read filled gaps (Zaharieva 2024, Ahn 2023, Trinhammer 2026, Tanaka 2025). "
        "Blasberg 2025 filled gaps with random values."),
    9: ("Moving average over the AU values. Smoothing delays the signal, which matters for synchrony.",
        "Published values: 3 s (Tanaka 2025); 10 frames (Blasberg 2025). AU12 already lags muscle activity by "
        "33-333 ms (Hsu & Sato 2023)."),
    10: ("Compresses large values: ln(1 + x).", "Blasberg 2025 (before smoothing and synchrony)."),
    11: ("Adds an on/off column per AU (AUxx_on) next to its value.",
         "Probability 0.5 (Ahn 2023; Onal Ertugrul 2022). For OpenFace intensity, 0.5 is just below FACS level A."),
    12: ("Warns when too little of a person's face is usable.",
         "Trinhammer 2026 excluded recordings more than 25% uncodable (75% usable); Fora 2026 required at least 60 s "
         "of overlapping data."),
}


class FacePreprocessPanel(PreprocessPanel):
    """The Face side of the Preprocessing tab: twelve AU steps, plot, apply, export."""

    HELP = PREP_HELP_FACE

    def __init__(self, owner):
        QWidget.__init__(self)
        from . import preprocess_face as F
        self.P = F
        self.owner = owner
        self.item = None
        self.labels = []
        self.model = "openface"
        self.shown = False
        self._data = {}
        self._loading = False
        self.cfg_ = F.merge((owner.preprocess_settings() or {}).get("face"))
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.draw)
        top = QVBoxLayout(self)
        top.setContentsMargins(0, 6, 0, 0)
        top.setSpacing(8)
        top.addWidget(self._status_bar(1))

        body = QHBoxLayout()
        body.setSpacing(12)
        top.addLayout(body, 1)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 4, 0)
        lv.setSpacing(8)
        w = self.w = {}

        def spin(lo, hi, step, suf, dec=2):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setSuffix(suf)
            s.valueChanged.connect(self._changed)
            return s

        c1, g1 = self._card("1 · Clean the face frames")
        w["conf"] = spin(0.05, 1.0, 0.05, "")
        self.conf_lbl = QLabel("cut-off")
        w["conf_on"] = self._row(g1, 0, 1, "Remove unsure frames", [self.conf_lbl, w["conf"]])
        w["failed_on"] = self._row(g1, 1, 2, "Failed frames as missing", [])
        w["identity_on"] = self._row(g1, 2, 3, "Remove uncertain identity", [])
        w["small_px"] = spin(5, 400, 5, " px", 0)
        w["small_on"] = self._row(g1, 3, 4, "Remove too-small faces", ["narrower than", w["small_px"]])
        w["jump_size"] = spin(0.2, 5.0, 0.1, " face width", 1)
        w["jump_back"] = spin(0.1, 2.0, 0.1, " s", 1)
        w["jumps_on"] = self._row(g1, 4, 5, "Remove tracking jumps", ["over", w["jump_size"], "back in", w["jump_back"]])
        w["size_pct"] = spin(5, 100, 5, " %", 0)
        w["size_on"] = self._row(g1, 5, 6, "Check face size", ["over", w["size_pct"], "from usual"])
        w["turn_deg"] = spin(5, 90, 5, "°", 0)
        w["turned_on"] = self._row(g1, 6, 7, "Remove turned-away frames", ["over", w["turn_deg"]])
        w["gap_max"] = spin(0.0, 60.0, 0.05, " s")
        w["gap_any"] = QCheckBox("any length")
        w["gap_any"].setToolTip("Fill gaps of any length that have values on both sides. Not recommended: published "
                                "limits are 0.2-0.33 s, and long filled stretches are estimates, not measurements. "
                                "The report warns when gaps over 1 s are filled.")
        w["gap_any"].toggled.connect(self._changed)
        w["gap_method"] = QComboBox()
        w["gap_method"].addItem("straight line", "linear")
        w["gap_method"].addItem("smooth curve (PCHIP)", "pchip")
        w["gap_method"].setToolTip("Straight line: linear interpolation between the values on either side (the usual "
                                   "choice). Smooth curve: shape-preserving cubic interpolation (PCHIP; Fritsch & "
                                   "Carlson 1980; Fritsch & Butland 1984), which follows the trend on both sides and never overshoots them.")
        w["gap_method"].currentIndexChanged.connect(self._changed)
        w["gap_ex"] = QCheckBox("also frames excluded in Review")
        w["gap_ex"].setToolTip("Off (recommended): frames you excluded in Review crops stay empty. On: short stretches "
                               "you excluded are filled like any other gap (same length limit); they are marked "
                               "review_excluded+filled.")
        w["gap_ex"].toggled.connect(self._changed)
        w["gaps_on"] = self._row(g1, 7, 8, "Fill short gaps", ["up to", w["gap_max"], w["gap_any"], "by",
                                                            w["gap_method"], w["gap_ex"]])
        lv.addWidget(c1)
        c2, g2 = self._card("2 · AU signal")
        w["smooth_win"] = spin(0.1, 10.0, 0.1, " s", 1)
        w["smooth_on"] = self._row(g2, 0, 9, "Smooth the AU values", ["over", w["smooth_win"]])
        w["log_on"] = self._row(g2, 1, 10, "Log transform", [])
        w["present_thr"] = spin(0.05, 5.0, 0.05, " or more")
        w["present_on"] = self._row(g2, 2, 11, "Mark AU as present", ["at", w["present_thr"]])
        lv.addWidget(c2)
        c3, g3 = self._card("3 · Usability")
        w["us_min"] = QSpinBox()
        w["us_min"].setRange(0, 100)
        w["us_min"].setSuffix(" %")
        w["us_min"].valueChanged.connect(self._changed)
        w["us_on"] = self._row(g3, 0, 12, "Warn when usable frames are below", [w["us_min"]])
        lv.addWidget(c3)
        lv.addWidget(small("AU values outside the method's range (OpenFace 0-5, others 0-1) are always removed and "
                           "counted.", "hint"))
        lv.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(560)
        body.addWidget(scroll, 11)
        body.addWidget(self._plot_card("AU or pattern…", [("removed", "Shade where no value is left after cleaning."),
                                                          ("present", "Dotted line at the 'present' threshold "
                                                                      "(step 11).")],
                                       ["Person", "Excluded", "Unsure", "No face", "Identity", "Small", "Jumps", "Out of range", "Usable"],
                                       "For this person: % of frames each step left out (Excluded = excluded in Review crops; "
                                       "No face = face lost or every AU zero), "
                                       "AU values outside the method's range, and % of frames with a usable face."), 10)
        self.region.setSizeAdjustPolicy(QComboBox.AdjustToContents)      # long names: "happiness-like pattern"
        top.addLayout(self._footer("Save a stand-alone Python script (numpy, pandas) with these exact face steps and "
                                   "settings for the selected video. It gives the same numbers as the app."))
        self._set_cfg(self.cfg_)
        self.load(None)

    # ------------------------------------------------------------------ settings <-> widgets
    def _set_cfg(self, c):
        self._loading = True
        w = self.w
        w["conf_on"].setChecked(c["conf"]["on"])
        w["conf"].setValue(float(c["conf"]["values"].get("openface", 0.7)))
        w["failed_on"].setChecked(c["failed"]["on"])
        w["identity_on"].setChecked(c["identity"]["on"])
        w["small_on"].setChecked(c["small"]["on"])
        w["small_px"].setValue(float(c["small"]["min_px"]))
        w["jumps_on"].setChecked(c["jumps"]["on"])
        w["jump_size"].setValue(float(c["jumps"]["size"]))
        w["jump_back"].setValue(float(c["jumps"]["back_s"]))
        w["size_on"].setChecked(c["size_change"]["on"])
        w["size_pct"].setValue(float(c["size_change"]["pct"]))
        w["turned_on"].setChecked(c["turned"]["on"])
        w["turn_deg"].setValue(float(c["turned"]["deg"]))
        w["gaps_on"].setChecked(c["gaps"]["on"])
        w["gap_max"].setValue(float(c["gaps"]["max_s"]))
        w["gap_any"].setChecked(bool(c["gaps"].get("any_length", False)))
        w["gap_method"].setCurrentIndex(max(0, w["gap_method"].findData(c["gaps"].get("method", "linear"))))
        w["gap_ex"].setChecked(bool(c["gaps"].get("fill_excluded", False)))
        w["smooth_on"].setChecked(c["smooth"]["on"])
        w["smooth_win"].setValue(float(c["smooth"]["win_s"]))
        w["log_on"].setChecked(c["log"]["on"])
        w["present_on"].setChecked(c["present"]["on"])
        w["present_thr"].setValue(float(c["present"]["thr"]))
        w["us_on"].setChecked(c["usability"]["on"])
        w["us_min"].setValue(int(c["usability"]["min_pct"]))
        self._loading = False
        self._enable()

    def cfg(self):
        w = self.w
        c = self.P.merge(self.cfg_)
        c["conf"]["on"] = w["conf_on"].isChecked()
        c["conf"]["values"]["openface"] = round(w["conf"].value(), 2)
        c["failed"]["on"] = w["failed_on"].isChecked()
        c["identity"]["on"] = w["identity_on"].isChecked()
        c["small"].update(on=w["small_on"].isChecked(), min_px=round(w["small_px"].value(), 0))
        c["jumps"].update(on=w["jumps_on"].isChecked(), size=round(w["jump_size"].value(), 1),
                          back_s=round(w["jump_back"].value(), 1))
        c["size_change"].update(on=w["size_on"].isChecked(), pct=round(w["size_pct"].value(), 0))
        c["turned"].update(on=w["turned_on"].isChecked(), deg=round(w["turn_deg"].value(), 0))
        c["gaps"].update(on=w["gaps_on"].isChecked(), max_s=round(w["gap_max"].value(), 2),
                         any_length=w["gap_any"].isChecked(), method=w["gap_method"].currentData(),
                         fill_excluded=w["gap_ex"].isChecked())
        c["smooth"].update(on=w["smooth_on"].isChecked(), win_s=round(w["smooth_win"].value(), 1))
        c["log"]["on"] = w["log_on"].isChecked()
        c["present"].update(on=w["present_on"].isChecked(), thr=round(w["present_thr"].value(), 2))
        c["usability"].update(on=w["us_on"].isChecked(), min_pct=float(w["us_min"].value()))
        return c

    def _enable(self):
        for k in ("conf_on", "failed_on", "identity_on", "small_on", "jumps_on", "size_on", "turned_on", "gaps_on",
                  "smooth_on", "log_on", "present_on", "us_on"):
            for c in self.w[k]._ctrls:
                c.setEnabled(self.w[k].isChecked())
        self.w["gap_max"].setEnabled(self.w["gaps_on"].isChecked() and not self.w["gap_any"].isChecked())
        has_conf = self.model in self.P.HAS_CONF or not self.labels
        self.w["conf_on"].setEnabled(has_conf)
        self.w["conf"].setEnabled(has_conf and self.w["conf_on"].isChecked())
        busy = self.owner.busy()
        has = bool(self.labels)
        self.b_one.setEnabled(has and not busy)
        self.b_export.setEnabled(has)
        self.b_open.setEnabled(has and self.P.out_folder(self._dir(self.item)).exists())
        self.b_all.setEnabled(not busy and any(self._has_body(it) for it in self.owner.items))
        self.b_show.setEnabled(has and self.region.currentData() is not None and self.who_group.checkedButton() is not None)
        self.b_save.setEnabled(self.shown)

    def _changed(self, *_):
        if self._loading:
            return
        self.cfg_ = self.cfg()
        self.owner.save_preprocess_settings(self.cfg_, "face")
        self._enable()
        self._update_status()
        if self.shown:
            self._timer.start(250)

    # ------------------------------------------------------------------ video
    MODULE = "face"

    def load(self, it):
        self._dirs = {}
        self.item = it
        self.labels = []
        self._data = {}
        self.shown = False
        if self._has_body(it):
            try:
                summ = json.loads((self._dir(it) / "summary.json").read_text())
                self.labels = list(summ.get("labels") or [])
                self.model = self.P.method_key(self._dir(it), summ)
            except Exception:
                self.labels = []
        self._who_buttons()
        name = self.P.METHOD_NAMES.get(self.model, self.model)
        self._loading = True
        self.region.clear()
        self.region.addItem("AU or pattern…", None)
        if self.labels:
            try:
                d = self._person_data(self.labels[0])
                aus = self.P.au_columns(d) if d else []
            except Exception:
                aus = []
            if "AU06" in aus and "AU12" in aus:
                self.region.addItem("Duchenne smile (AU06 + AU12)", "duchenne")
            for a in aus:
                self.region.addItem(f"{a} {AU_NAMES.get(a, '')}".strip(), a)
            pats = []
            try:
                from .patterns import set_for
                base = self.P.rules_for(self._dir(it))
                for lab in self.labels:                  # union: an infant may have the infant set
                    dd = self._person_data(lab)
                    for p in (self.P.pattern_names(dd, set_for(base, lab)) if dd else []):
                        if p not in pats:
                            pats.append(p)
            except Exception:
                traceback.print_exc()
            for key, label in pats:
                self.region.addItem(label, f"pattern:{key}")
        self.conf_lbl.setText(f"{name} cut-off" if self.model in self.P.HAS_CONF else f"{name}: no confidence saved")
        self._loading = False
        self.video_lbl.setText((f"<b>{it.name}</b> · face: {name}" + self._run_note(it) if self.labels
                                else f"<b>{it.name}</b>") if it is not None else "")
        self.table.setRowCount(0)
        self.note.setText("")
        self._update_status()
        self._enable()
        if it is None:
            self._message("No video selected", "Select an analysed video in the list on the left.")
        elif not self.labels:
            self._message("No face results for this video", "No run of this video has face results. Analyse it with "
                                                              "Face switched on, then come back.")
        else:
            self._message("Nothing shown yet", "Choose who and which AU, then press Show.\n"
                                               "Nothing is saved until you press Apply.")

    # ------------------------------------------------------------------ plot
    def draw(self):
        if not self.shown or not self.labels:
            return
        who = self.who_group.checkedButton()
        name = self.region.currentData()
        if who is None or name is None:
            return
        people = self.labels if who.text() == "Both" else [who.text()]
        step = self.step.currentData()
        cfg = self.cfg()
        self.fig.clear()
        axes = self.fig.subplots(len(people), 1, sharex=True, squeeze=False)[:, 0]
        colours = self.owner.colours_hex(self.labels)
        self.table.setRowCount(0)
        warns = []
        for ax, lab in zip(axes, people):
            try:
                d = self._person_data(lab)
                r = self.P.preview(self._dir(self.item), lab, cfg, name, step=step, data=d)
            except Exception as e:
                traceback.print_exc()
                r = None
                warns.append(f"{lab}: could not draw ({e})")
            ax.set_title(f"{lab} · {self.region.currentText()}", fontsize=10, loc="left")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r is None:
                ax.text(0.5, 0.5, "No values for this person.", ha="center", transform=ax.transAxes, color="#656d76")
                continue
            if r["warning"]:
                warns.append(f"{lab}: {r['warning']}")
            t = r["t"]
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
            gone = ~np.isfinite(r["clean"]) & np.isfinite(r["raw"])
            if self.mark["removed"].isChecked() and self.draw_clean.isChecked():
                for s, e in self.P.nan_runs(gone):
                    ax.axvspan(t[s] - dt / 2, t[min(e, len(t)) - 1] + dt / 2, color="#cf222e", alpha=0.12, lw=0)
            if self.draw_raw.isChecked():                # wide light line under the cleaned one: visible everywhere
                ax.plot(t, r["raw"], color="#b8c0c8", lw=2.6, alpha=0.8, label="raw", zorder=1)
            if self.draw_clean.isChecked():
                ax.plot(t, r["clean"], color=colours.get(lab, ACCENT), lw=1.2, zorder=2,
                        label="cleaned" if step == 12 else ("raw only" if step == 0 else f"after step {step}"))
            is_pattern = str(name).startswith("pattern:")
            if self.mark["present"].isChecked() and (is_pattern or (cfg["present"]["on"] and name != "duchenne"
                                                                    and not cfg["log"]["on"])):
                ax.axhline(r["thr"], color="#57606a", lw=0.8, ls=":",
                           label=(f"clear pattern ≥ {r['thr']:g}" if is_pattern else f"present ≥ {r['thr']:g}"))
            ax.set_ylabel(r["scale"] + (" (log)" if cfg["log"]["on"] and step >= 10 else ""), fontsize=9)
            ax.tick_params(labelsize=8)
            hs, ls = ax.get_legend_handles_labels()
            if self.mark["removed"].isChecked() and self.draw_clean.isChecked() and gone.any():
                from matplotlib.patches import Patch
                hs.append(Patch(facecolor="#cf222e", alpha=0.25, lw=0))
                ls.append("shaded: no value left after cleaning")
            if hs:
                ncol = min(len(hs), 3)
                leg = ax.legend(hs, ls, frameon=False, fontsize=8, ncol=ncol, loc="lower left", bbox_to_anchor=(0, 1.0))
                leg.set_in_layout(False)                 # a long legend must not squeeze the plot
            rows = -(-len(hs) // 3) if hs else 0
            from .patterns import infant_unreliable
            ax.set_title(f"{lab} · {self.region.currentText()}", fontsize=10, loc="left", pad=12 + 12 * rows)
            if infant_unreliable(lab, name):
                ax.set_title("⚠ not validated in infants", fontsize=9, loc="right", color="#bf8700", pad=12 + 12 * rows)
                warns.append(f"{lab}: {self.region.currentText()} is not validated in infants; only smile-related values "
                             "(AU6, AU12, Duchenne smile, happiness-like) are reliable for infants.")
            s = r["stats"]
            row = self.table.rowCount()
            self.table.insertRow(row)
            lim = cfg["usability"]["min_pct"]
            vals = [lab, f"{s.get('review_excluded_pct', 0):.1f}%", f"{s.get('unsure_pct', 0):.1f}%",
                    f"{s.get('failed_pct', 0) + s.get('no_face_pct', 0):.1f}%",
                    f"{s.get('identity_pct', 0):.1f}%", f"{s.get('small_pct', 0):.1f}%", f"{s.get('jump_pct', 0):.1f}%",
                    str(int(s.get("out_of_range_values", 0))),
                    f"{s.get('usable_pct', 0):.0f}%" + ("  ⚠" if cfg["usability"]["on"] and s.get("usable_pct", 0) < lim else "")]
            for j, v in enumerate(vals):
                self.table.setItem(row, j, QTableWidgetItem(v))
        axes[-1].set_xlabel("time (s)", fontsize=9)
        self._full_x = axes[-1].get_xlim()
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.note.setText(" ".join(warns) if warns else "Scroll on the plot to zoom in time, drag to move, double-click "
                                                        "to see the whole video. Nothing is saved until you apply.")

    # ------------------------------------------------------------------ actions
    def apply(self, all_videos):
        if self.owner.busy():
            return
        items = [it for it in self.owner.items if self._has_body(it)] if all_videos else [self.item]
        cfg = self.cfg()
        done, failed, warns = 0, [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for it in items:
                if it is None:
                    continue
                try:
                    labels = json.loads((self._dir(it) / "summary.json").read_text()).get("labels") or []
                    info = self.P.run_face(self._dir(it), labels, cfg)
                    warns += [f"{it.name} · {w}" for w in info.get("warnings", [])]
                    done += 1
                    applog.event("Face preprocessing applied to %s", it.name)
                except Exception as e:
                    traceback.print_exc()
                    failed.append(f"{it.name}: {e}")
                QApplication.processEvents()
        finally:
            QApplication.restoreOverrideCursor()
        self._update_status()
        self._enable()
        msg = f"Cleaned face signals saved for {done} video{'s' if done != 1 else ''} (results\\preprocessed); raw and cleaned averages side by side in summary_raw_vs_cleaned.csv."
        if failed or warns:
            QMessageBox.warning(self, "Preprocessing", msg + ("\n\nCould not preprocess:\n" + "\n".join(failed) if failed else "")
                                + ("\n\nWarnings:\n" + "\n".join(warns) if warns else ""))
        self.note.setText(msg)

    def export(self):
        it = self.item
        if it is None:
            return
        start = self.P.out_folder(self._dir(it))
        start.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Export face pipeline as Python",
                                              str(start / "face_preprocessing_pipeline.py"), "Python script (*.py)")
        if not path:
            return
        try:
            res = self.P.export_for(self._dir(it), self.labels, self.cfg(), path)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "Export pipeline", f"Could not export the pipeline: {e}")
            return
        if res is None:
            QMessageBox.information(self, "Export pipeline", "This video has no face results to export a pipeline for.")
            return
        applog.event("Face preprocessing pipeline exported: %s", path)
        self.note.setText(f"Pipeline saved: {Path(path).name}. Run it with Python to get the same files.")


class MainWindow(QMainWindow):
    def __init__(self, models_dir: Path):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME}  {__version__}")
        self.resize(1440, 880)
        self.setAcceptDrops(True)
        self.prefs = settings_store(Path(__file__).resolve().parents[2])
        for k in SESSION_KEYS:              # each start: 2 people, default names (study choices are kept)
            self.prefs.remove(k)
        self._threads = []
        self.models_dir = models_dir
        self.items: list[VideoItem] = []
        self.cur = None                # index of the video shown
        self.running = None            # index being analysed
        self.batch_job = self.scan_job = None
        self._scan_gen = 0
        self.scanning = False
        self._open_review_after_scan = False
        self._run_list = []
        self.results = self.cap = None
        self.info = None
        self.frame_idx, self._next_pos, self.method_key = 0, None, "mediapipe"
        self.show_opts = {"mesh": True, "skeleton": True, "names": True, "au": False}
        for k in self.show_opts:
            self.show_opts[k] = self.prefs.value(f"show_{k}", self.show_opts[k]) in (True, "true")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        root = QWidget()
        root.setObjectName("root")
        rv = QVBoxLayout(root)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)
        rv.addWidget(self._build_topbar())
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_side())
        body.addWidget(self._build_main(), 1)
        rv.addLayout(body, 1)
        self.setCentralWidget(root)

        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle_play)
        self._run_all_flag = False         # True only while 'Analyse all' is being prepared
        self.mode_single.setChecked(True)
        self._mode_changed()
        last = self.prefs.value("au_method", "mediapipe")
        self.method.setCurrentIndex(max(0, self.method.findData(last)))
        self._method_changed()
        self._modules_changed()
        self._apply_people_mode()
        self._refresh_all()

    # =========================================================== build UI
    def _build_topbar(self):
        bar = QWidget()
        bar.setObjectName("topbar")
        bar.setFixedHeight(54)
        h = QHBoxLayout(bar)
        h.setContentsMargins(14, 0, 14, 0)
        h.setSpacing(8)
        if APP_ICON.exists():                       # the app's logo next to its name
            mark = QLabel()
            mark.setPixmap(QIcon(str(APP_ICON)).pixmap(28, 28))
            h.addWidget(mark)
        logo = QLabel(f"FaceBody <span style='color:{ACCENT}'>Studio</span>")
        logo.setObjectName("logo")
        logo.setTextFormat(Qt.RichText)
        h.addWidget(logo)
        h.addSpacing(16)
        self.add_btn = QPushButton("＋  Open videos")
        self.add_btn.setToolTip(TIPS["add"])
        self.add_btn.clicked.connect(self.add_videos)
        self.folder_add_btn = QPushButton("Add folder")
        self.folder_add_btn.setToolTip(TIPS["folder"])
        self.folder_add_btn.clicked.connect(self.add_folder)
        self.run_btn = QPushButton("▶  Analyse this video")
        self.run_btn.setObjectName("primary")
        self.run_btn.setToolTip(TIPS["run"])
        self.run_btn.clicked.connect(self.run_this)
        self.run_all_btn = QPushButton("▶▶  Analyse all")
        self.run_all_btn.setToolTip(TIPS["run_all"])
        self.run_all_btn.clicked.connect(self.run_all)
        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.setToolTip(TIPS["stop"])
        self.stop_btn.clicked.connect(self.stop)
        for b in (self.add_btn, self.folder_add_btn, self.run_btn, self.run_all_btn, self.stop_btn):
            h.addWidget(b)
        h.addStretch()
        self.export_btn = QPushButton("Export video")
        self.export_btn.setToolTip(TIPS["export"])
        self.export_btn.clicked.connect(self.export_video)
        self.guide_btn = QPushButton("How to read results")
        self.guide_btn.setToolTip(TIPS["guide"])
        self.guide_btn.clicked.connect(self.open_guide)
        help_btn = QToolButton()
        help_btn.setText("?")
        help_btn.setToolTip("Help")
        help_btn.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(help_btn)
        for text, slot in (("Open existing results…", self.open_results), ("Open results folder", self.open_folder),
                           ("How to read the results", self.open_guide), ("About", self.about)):
            act = QAction(text, self)
            act.triggered.connect(slot)
            menu.addAction(act)
        menu.addSeparator()
        self.keep_crops_act = QAction("Keep OpenFace videos (face crops and OpenFace's landmark video)", self)
        self.keep_crops_act.setCheckable(True)
        self.keep_crops_act.setChecked(self.prefs.value("keep_openface_crops", False) in (True, "true"))
        self.keep_crops_act.setToolTip("Off (default): the videos of each person's face made for OpenFace, and "
                                       "OpenFace's own video with its landmark points, are deleted after the run, "
                                       "because they show the participants' faces. On: both are kept in the run's "
                                       "work\\openface_work folder.")
        self.keep_crops_act.toggled.connect(lambda on: self.prefs.setValue("keep_openface_crops", bool(on)))
        menu.addAction(self.keep_crops_act)
        menu.addSeparator()
        reset_act = QAction("Reset settings to defaults…", self)
        reset_act.triggered.connect(self.reset_settings)
        menu.addAction(reset_act)
        help_btn.setMenu(menu)
        for b in (self.export_btn, self.guide_btn, help_btn):
            h.addWidget(b)
        return bar

    def _build_side(self):
        side = QWidget()
        side.setObjectName("side")
        side.setFixedWidth(310)
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # mode
        sec, s = section()
        s.addLayout(heading("Mode", TIPS["mode"]))
        box = QFrame()
        box.setObjectName("segbox")
        bh = QHBoxLayout(box)
        bh.setContentsMargins(3, 3, 3, 3)
        bh.setSpacing(3)
        self.mode_single, self.mode_batch = QPushButton("One video"), QPushButton("Batch")
        self.mode_group = QButtonGroup(self)
        for b in (self.mode_single, self.mode_batch):
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setToolTip(TIPS["mode"])
            self.mode_group.addButton(b)
            bh.addWidget(b)
        self.mode_group.buttonClicked.connect(self._mode_changed)
        s.addWidget(box)
        v.addWidget(sec)
        sec.setVisible(False)          # 0.6.0: no mode switch; one list, two Analyse buttons

        # batch list
        self.batch_sec, s = section()
        self.batch_count = small("")
        self.batch_title = QLabel("VIDEOS")
        self.batch_title.setObjectName("h")
        hr = QHBoxLayout()
        hr.addWidget(self.batch_title)
        hr.addWidget(info_mark(TIPS["list"]))
        hr.addStretch()
        hr.addWidget(self.batch_count)
        s.addLayout(hr)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)   # Ctrl/Shift-click to pick several
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.list.setSpacing(1)
        self.list.itemClicked.connect(self._list_clicked)
        self.list.itemSelectionChanged.connect(lambda: self._refresh_rows())
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._list_menu)
        s.addWidget(self.list, 1)
        self.batch_hint = small("Open one or more videos, or a whole folder. They are listed here; click one to "
                                "see it. Analyse it alone, or all of them together.", "hint")
        s.addWidget(self.batch_hint)
        v.addWidget(self.batch_sec, 1)
        self.single_spacer = QWidget()
        v.addWidget(self.single_spacer, 1)

        # current video
        sec, s = section()
        s.addLayout(heading("Current video", TIPS["current"]))
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        self.kv = {}
        for r, key in enumerate(("File", "Length", "Quality", "Status", "Time left")):
            k = QLabel(key)
            k.setObjectName("key")
            val = QLabel("–")
            val.setObjectName("val")
            val.setWordWrap(True)
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(k, r, 0, Qt.AlignTop)
            grid.addWidget(val, r, 1)
            val.setTextFormat(Qt.RichText if key == "Quality" else Qt.AutoText)
            self.kv[key] = val
        grid.setColumnStretch(1, 1)
        s.addLayout(grid)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        s.addWidget(self.progress)
        v.addWidget(sec)

        # people
        sec, s = section()
        self.preset = QComboBox()
        for text, names in PRESETS:
            self.preset.addItem(text, names)
        self.preset.addItem("Custom names", None)
        self.preset.setToolTip(TIPS["preset"])
        s.addLayout(heading("People", TIPS["people"]))
        self.n_people = QComboBox()
        self.n_people.addItem("1 person", 1)
        self.n_people.addItem("2 people (dyad)", 2)
        self.n_people.setToolTip(TIPS["participants"])
        self.n_people.setCurrentIndex(max(0, self.n_people.findData(int(self.prefs.value("n_people", 2)))))
        prow = QHBoxLayout()
        plab = QLabel("Participants")
        plab.setObjectName("key")
        prow.addWidget(plab)
        prow.addWidget(self.n_people, 1)
        s.addLayout(prow)
        s.addWidget(self.preset)
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        self.name_edits = []
        saved = [self.prefs.value("name1", "Mother"), self.prefs.value("name2", "Infant")]
        for i in range(2):
            d = QLabel()
            d.setPixmap(dot_icon(HEX[i], 10))
            e = QLineEdit(saved[i])
            e.setPlaceholderText(f"Person {i + 1}")
            e.setToolTip(("Left" if i == 0 else "Right") + " person's name (in the first frame where both "
                         "are visible). Shown in this colour everywhere.")
            e.textEdited.connect(self._names_edited)
            g.addWidget(d, i, 0)
            g.addWidget(e, i, 1)
            self.name_edits.append(e)
        s.addLayout(g)
        self.swap_btn = QPushButton("⇄  Swap names for this video")
        self.swap_btn.setToolTip(TIPS["swap"])
        self.swap_btn.clicked.connect(self.swap_current)
        s.addWidget(self.swap_btn)
        self.people_lbl = small("", "hint")
        s.addWidget(self.people_lbl)
        self._sync_preset()
        self.preset.currentIndexChanged.connect(self._preset_chosen)
        self.n_people.currentIndexChanged.connect(self._n_people_changed)
        self._name_rows = [(g.itemAtPosition(i, 0).widget(), self.name_edits[i]) for i in range(2)]
        v.addWidget(sec)
        return side

    def _opt(self, label, tip, widget):
        box = QVBoxLayout()
        box.setSpacing(3)
        row = QHBoxLayout()
        row.setSpacing(4)
        lab = QLabel(label)
        lab.setObjectName("optlabel")
        row.addWidget(lab)
        row.addWidget(info_mark(tip))
        row.addStretch()
        box.addLayout(row)
        if isinstance(widget, QWidget):
            widget.setToolTip(tip)
            box.addWidget(widget)
        else:
            box.addLayout(widget)
        return box

    def _build_main(self):
        main = QWidget()
        mv = QVBoxLayout(main)
        mv.setContentsMargins(14, 10, 14, 12)
        mv.setSpacing(8)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        mv.addWidget(self.tabs)

        # ---------------- Analysis tab
        tab = QWidget()
        tv = QVBoxLayout(tab)
        tv.setContentsMargins(0, 8, 0, 0)
        tv.setSpacing(10)
        ribbon = QFrame()
        ribbon.setObjectName("card")
        rh = QHBoxLayout(ribbon)
        rh.setContentsMargins(12, 8, 12, 10)
        rh.setSpacing(10)

        self.method = QComboBox()
        for key, m in METHODS.items():
            self.method.addItem(m.name, key)
        self.method.currentIndexChanged.connect(self._method_changed)
        mrow = QHBoxLayout()
        mrow.setSpacing(6)
        mrow.addWidget(self.method)
        self.of_btn = QPushButton("Locate OpenFace…")
        self.of_btn.setToolTip("Point to FeatureExtraction.exe inside your OpenFace folder.")
        self.of_btn.clicked.connect(self.set_openface)
        mrow.addWidget(self.of_btn)
        self.pf_rate = RateCombo()
        self.pf_rate.addItem("Every analysed frame", 0.0)
        for r in (15, 10, 5, 2, 1):
            self.pf_rate.addItem(f"{r} faces/s", float(r))
        saved = float(self.prefs.value("pyfeat_fps", 5.0))
        self.pf_rate.setCurrentIndex(max(0, self.pf_rate.findData(saved)))
        self.pf_rate.setToolTip("Py-Feat is slow (about 1.5 s per face on a normal processor, as its authors "
                                "report), so it can look at fewer faces than the frames analysed. 'Every analysed "
                                "frame' scores exactly the frames the other methods score (best for comparing "
                                "methods); fewer faces per second run faster but can miss expressions shorter than "
                                "about half a second.")
        self.pf_rate.currentIndexChanged.connect(lambda *_: self._pf_hint())
        QTimer.singleShot(0, lambda: (self.speed.currentIndexChanged.connect(lambda *_: (self._pf_hint(), self._rate_hint())),
                                      self.length.currentIndexChanged.connect(lambda *_: (self._pf_hint(), self._rate_hint())),
                                      self.n_people.currentIndexChanged.connect(lambda *_: self._pf_hint())))
        mrow.addWidget(self.pf_rate)
        self.pf_time = small("", "hint")
        mrow.addWidget(self.pf_time)
        self.method.setToolTip(TIPS["method"])
        rh.addLayout(self._opt("Face / AU method", TIPS["method"], mrow))

        self.body_model = QComboBox()
        for text, fname in (("Balanced", "pose_landmarker_full.task"), ("Accurate (slower)", "pose_landmarker_heavy.task"),
                            ("Fast (preview)", "pose_landmarker_lite.task"), ("OpenPose (BODY_25)", "openpose"),
                            ("ViTPose-Base", "vitpose"), ("Balanced + hands (21 points per hand)", "mediapipe_hands")):
            self.body_model.addItem(text, fname)
        self.body_model.setCurrentIndex(max(0, self.body_model.findData(
            self.prefs.value("body_model", "pose_landmarker_full.task"))))
        rh.addLayout(self._opt("Body model", TIPS["body"], self.body_model))

        self.speed = QComboBox()
        for rate in (30, 15, 10, 5):
            self.speed.addItem(f"{rate} per second" + (" ★" if rate == 10 else ""), rate)
        self.speed.setCurrentIndex(max(0, self.speed.findData(int(self.prefs.value("rate", 10)))))
        rh.addLayout(self._opt("Frames analysed", TIPS["frames"], self.speed))

        self.length = QComboBox()
        for text, sec in (("Whole video", None), ("First 30 s (try out)", 30), ("First 2 min", 120),
                          ("First 5 min", 300)):
            self.length.addItem(text, sec)
        rh.addLayout(self._opt("Length", TIPS["length"], self.length))

        self.crop_mode = QComboBox()
        self.crop_mode.addItem("Review first", "review")
        self.crop_mode.addItem("Automatic", "auto")
        self.crop_mode.setCurrentIndex(max(0, self.crop_mode.findData(self.prefs.value("crop_mode", "auto"))))
        rh.addLayout(self._opt("Crops", TIPS["crops"], self.crop_mode))

        chips = QHBoxLayout()
        chips.setSpacing(6)
        self.chip = {}
        for key, text in (("mesh", "Face mesh"), ("skeleton", "Skeleton"), ("names", "Names"), ("au", "AU values")):
            b = QPushButton(text)
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setChecked(self.show_opts[key])
            b.setToolTip(TIPS[key])
            b.toggled.connect(self._show_changed)
            chips.addWidget(b)
            self.chip[key] = b
        self._show_chips = chips                    # placed under the video, next to the play controls

        mods = QHBoxLayout()
        mods.setSpacing(6)
        self.mod = {}
        saved = {"face": True, "body": True}
        for key, text in (("face", "Face"), ("body", "Body")):
            b = QPushButton(text)
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setChecked(self.prefs.value(f"module_{key}", True) in (True, "true"))
            b.setToolTip(TIPS[f"mod_{key}"])
            b.toggled.connect(self._modules_changed)
            mods.addWidget(b)
            self.mod[key] = b
        rh.addLayout(self._opt("Analyse", TIPS["modules"], mods))
        rh.addStretch()
        for combo, wd in ((self.method, 160), (self.body_model, 132), (self.speed, 118), (self.length, 108),
                          (self.crop_mode, 134)):
            combo.setFixedWidth(wd)                 # keeps the ribbon narrow enough for a 1366-pixel screen
            combo.view().setMinimumWidth(combo.sizeHint().width() + 40)   # the open list shows full text
        tv.addWidget(ribbon)
        self.rate_note = small("", "hint")          # e.g. "This video has 25 frames per second, so every frame…"
        self.rate_note.setWordWrap(True)
        self.rate_note.setVisible(False)
        tv.addWidget(self.rate_note)

        self.view = VideoView()
        tv.addWidget(self.view, 3)
        transport = QHBoxLayout()
        self.play_btn = QPushButton()
        self.play_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.play_btn.setFixedWidth(42)
        self.play_btn.setToolTip("Play / pause (space bar)")
        self.play_btn.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._show)
        self.time_lbl = QLabel("0:00 / 0:00")
        self.time_lbl.setMinimumWidth(100)
        transport.addWidget(self.play_btn)
        transport.addWidget(self.slider, 1)
        transport.addWidget(self.time_lbl)
        transport.addSpacing(12)
        self.plot_btn = QPushButton("Plots…")
        self.plot_btn.setToolTip("Choose which action units, expression estimates and movement measures are "
                                 "plotted under the video.")
        self.plot_btn.clicked.connect(self.choose_plots)
        transport.addWidget(self.plot_btn)
        transport.addSpacing(8)
        show_lbl = QLabel("Show:")
        show_lbl.setObjectName("optlabel")
        show_lbl.setToolTip(TIPS["show"])
        transport.addWidget(show_lbl)
        transport.addLayout(self._show_chips)
        tv.addLayout(transport)
        plot_card = QFrame()
        plot_card.setObjectName("card")
        pc = QVBoxLayout(plot_card)
        pc.setContentsMargins(6, 6, 6, 6)
        self.plots = Plots()
        self.plots.setMinimumHeight(190)
        self.plots.seek.connect(self._plot_seek)
        pc.addWidget(self.plots)
        tv.addWidget(plot_card, 2)
        self.tabs.addTab(tab, "Analysis")
        self.review = ReviewPanel(self)
        self.review.continue_requested.connect(self._continue_faces)
        self.tabs.addTab(self.review, "Review crops")
        self.tabs.setTabToolTip(1, "Check each person's face crops before the face analysis. Used when "
                                   "'Crops' is set to 'Review first'.")

        # ---------------- Results tab
        rtab = QWidget()
        rl = QVBoxLayout(rtab)
        rl.setContentsMargins(0, 10, 0, 0)
        rl.setSpacing(10)
        self.res_title = small("No results yet. Run an analysis, or open existing results from the ? menu.", "hint")
        self.res_title.setTextFormat(Qt.RichText)
        rl.addWidget(self.res_title)
        runrow = QHBoxLayout()
        runrow.addWidget(QLabel("Run:"))
        self.res_run = QComboBox()
        self.res_run.setMinimumContentsLength(34)
        self.res_run.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.res_run.setToolTip("Each analysis of this video with different settings is kept in its own folder "
                                "(face method · body model · frames per second). Choose which one the video "
                                "overlay, the plots and this table show.")
        self.res_run.activated.connect(self._run_chosen)
        runrow.addWidget(self.res_run)
        self.res_run_info = small("", "hint")
        runrow.addWidget(self.res_run_info, 1)
        rl.addLayout(runrow)
        btns = QHBoxLayout()
        self.res_folder = QPushButton("Open results folder")
        self.res_folder.setToolTip("All CSV files, the summary and the guide for the run shown.")
        self.res_folder.clicked.connect(self.open_folder)
        self.res_guide = QPushButton("How to read results")
        self.res_guide.setToolTip(TIPS["guide"])
        self.res_guide.clicked.connect(self.open_guide)
        self.res_export = QPushButton("Export overlay video")
        self.res_export.setToolTip(TIPS["export"])
        self.res_export.clicked.connect(self.export_video)
        self.res_patterns = QPushButton("Expression patterns…")
        self.res_patterns.setToolTip("Which AU combinations count as an anger-like, happiness-like, ... pattern. "
                                     "Choose a built-in set or write your own; re-applied without analysing again.")
        self.res_patterns.clicked.connect(self.edit_patterns)
        self.res_batch = QPushButton("Open summary of all videos")
        self.res_batch.setToolTip("One table with every person in every video analysed with 'Analyse all'.")
        self.res_batch.clicked.connect(self.open_batch_summary)
        for b in (self.res_folder, self.res_guide, self.res_export, self.res_patterns, self.res_batch):
            btns.addWidget(b)
        self.export_bar = QProgressBar()              # shown only while an overlay video is being exported
        self.export_bar.setRange(0, 100)
        self.export_bar.setFixedWidth(160)
        self.export_bar.setFormat("Exporting video… %p%")
        self.export_bar.setStyleSheet("QProgressBar { max-height: 22px; min-height: 22px; color: #1f2328; "
                                      "text-align: center; font-size: 12px; background: #e3e8ee; border-radius: 4px; } "
                                      "QProgressBar::chunk { background: #9db7e8; border-radius: 4px; }")
        self.export_bar.setToolTip("The overlay video is being written. Open it when this says it is saved.")
        self.export_bar.hide()
        btns.addWidget(self.export_bar)
        btns.addStretch()
        rl.addLayout(btns)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(False)
        rl.addWidget(self.table, 1)
        self.tabs.addTab(rtab, "Results")
        self.tabs.setTabToolTip(2, TIPS["results_tab"])

        self.live = LivePanel(self)
        self.tabs.addTab(self.live, "Live camera")
        self.tabs.setTabToolTip(3, LIVE_TIP)

        self.prep = PreprocessPanel(self)
        self.prep_face = FacePreprocessPanel(self)
        self.prep_stack = QStackedWidget()
        self.prep_stack.addWidget(self.prep)
        self.prep_stack.addWidget(self.prep_face)
        self.tabs.addTab(self.prep_stack, "Preprocessing")
        self.tabs.setTabToolTip(4, PREP_TIP)

        return main

    # =========================================================== helpers
    def n_participants(self):
        return int(self.n_people.currentData() or 2)

    def names(self):
        names = [e.text().strip() or f"Person {i + 1}" for i, e in enumerate(self.name_edits)]
        names = names[:self.n_participants()]
        if len(names) > 1 and names[0] == names[1]:
            names[1] += " 2"
        return [n.replace("/", "-").replace("\\", "-") for n in names]

    def colours_bgr(self, labels=None):
        """Colour per role name; labels not matching the current names fall back to their position."""
        names = self.names()
        out = {n: COLOURS_BGR[i] for i, n in enumerate(names)}
        for i, lab in enumerate(labels or []):
            out.setdefault(lab, COLOURS_BGR[i % 2])
        return out

    def colours_hex(self, labels=None):
        return {k: "#%02x%02x%02x" % (c[2], c[1], c[0]) for k, c in self.colours_bgr(labels).items()}

    def settings(self):
        extra = {"openface_exe": self._openface_path(), "pyfeat_fps": self.pf_rate.value(),
                 "show": self.show_opts, "colours": self.colours_bgr(), "mediapipe_on_crops": True,
                 "modules": self.modules(),
                 "n_people": self.n_participants(), "body_points": self._body_points(),
                 "body_choice": self.body_model.currentData(),
                 "hands": self.body_model.currentData() == "mediapipe_hands",
                 "keep_openface_crops": bool(getattr(self, "keep_crops_act", None) and self.keep_crops_act.isChecked())}
        return Settings(face_model=str(self.models_dir / "face_landmarker.task"),
                        pose_model=str(self.models_dir / self._tracking_model()),
                        rate=float(self.speed.currentData()), max_seconds=self.length.currentData(),
                        au_method=self.method.currentData(), extra=extra)

    def _body_points(self):
        d = self.body_model.currentData()
        return d if d in ("openpose", "vitpose") else "mediapipe"

    def _tracking_model(self):
        """MediaPipe model used for who-is-who tracking (Balanced when OpenPose / ViTPose give the points)."""
        d = self.body_model.currentData()
        return d if str(d).endswith(".task") else "pose_landmarker_full.task"

    def modules(self):
        return {"face": self.mod["face"].isChecked(), "body": self.mod["body"].isChecked(), "voice": False}

    def _modules_changed(self, *_):
        m = self.modules()
        if not (m["face"] or m["body"]):             # at least one analysis stays on
            sender = self.sender()
            other = self.mod["body"] if sender is self.mod["face"] else self.mod["face"]
            other.blockSignals(True)
            other.setChecked(True)
            other.blockSignals(False)
            m = self.modules()
        for k in ("face", "body"):
            self.prefs.setValue(f"module_{k}", m[k])
        for w in (self.method, self.crop_mode, self.of_btn, self.pf_rate):
            w.setEnabled(m["face"] and not self.busy())
        self.method.setToolTip(TIPS["method"] if m["face"] else "Face analysis is switched off (Analyse: Face).")

    def preprocess_settings(self):
        """Preprocessing chosen in the Preprocessing tab: {"body": settings, "face": settings}."""
        try:
            return json.loads(self.prefs.value("preprocess", "") or "{}")
        except Exception:
            return {}

    def save_preprocess_settings(self, cfg, side="body"):
        d = self.preprocess_settings()
        d = d if isinstance(d, dict) else {}
        d[side] = cfg
        self.prefs.setValue("preprocess", json.dumps(d))

    def prep_side(self, i):
        """Show the Body (0) or Face (1) side of the Preprocessing tab."""
        self.prep_stack.setCurrentIndex(i)
        for p in (self.prep, self.prep_face):
            b = p.side_buttons.buttons()[i]
            b.setChecked(True)

    def pattern_set(self):
        """The pattern set chosen for new analyses (built-in EMFACS unless the user chose another)."""
        from .patterns import BUILTIN, load_user_sets
        name = self.prefs.value("pattern_set", BUILTIN[0]["name"])
        st = next((dict(st) for st in BUILTIN + load_user_sets(self.prefs) if st["name"] == name), dict(BUILTIN[0]))
        return st

    def edit_patterns(self):
        from .patterns import load_user_sets, save_user_sets
        from .report import write_reports
        it = self.current()
        method = (it.summary or {}).get("au_method", {}).get("method") if it is not None and it.summary else None
        method = method if method not in (None, "none") else self.method.currentData()
        dlg = PatternDialog(self, load_user_sets(self.prefs), self.pattern_set()["name"], method)
        res = dlg.exec()
        save_user_sets(self.prefs, dlg.user_sets())            # keep edits to own sets even when cancelled
        if res not in (1, 2):
            return
        st = dlg.chosen()
        self.prefs.setValue("pattern_set", st["name"])
        applog.event("Expression patterns · set '%s' · %s", st["name"], "this video" if res == 1 else "all finished videos")
        targets = [it] if res == 1 else [x for x in self.items if x.status == "done"]
        done = 0
        for x in targets:
            if x is None or not x.has_results():
                continue
            try:
                summ = json.loads((x.out_dir / "summary.json").read_text())
                if not (summ.get("modules") or {}).get("face", True):
                    continue
                (x.out_dir / "pattern_rules.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
                write_reports(x.out_dir, summ["labels"])
                if isinstance(x.out_dir, RunDir):
                    from .layout import write_index
                    write_index(x.base_dir, x.name)
                x.summary = None
                done += 1
            except Exception as e:
                traceback.print_exc()
                QMessageBox.warning(self, APP_NAME, f"Could not apply the patterns to {x.name}: {e}")
        if self.current() is not None and self.current().has_results():
            self._load_results(self.current())
        self.kv["Status"].setText(f"Expression patterns '{st['name']}' applied to {done} video(s); "
                                  "new analyses will use them too.")

    def batch_mode(self):
        """True while 'Analyse all' is starting (or when an old script ticks the hidden Batch switch)."""
        return getattr(self, "_run_all_flag", False) or self.mode_batch.isChecked()

    def busy(self):
        return self.running is not None

    def current(self):
        return self.items[self.cur] if self.cur is not None and self.cur < len(self.items) else None

    def _read(self, frame):
        """Read one frame; step forward without seeking when it is just ahead (smooth playback)."""
        if self._next_pos is not None and 0 <= frame - self._next_pos <= 8:
            for _ in range(frame - self._next_pos):
                self.cap.grab()
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = self.cap.read()
        self._next_pos = frame + 1 if ok else None
        return img if ok else None

    def _update_frame_labels(self):
        fps = self.info["fps"] if self.info else 30.0
        for i in range(self.speed.count()):
            rate = self.speed.itemData(i)
            text = f"{rate} per second" if rate < fps - 0.5 else f"every frame ({fps:.0f}/s)"
            self.speed.setItemText(i, text + (" ★" if rate == 10 else ""))

    # =========================================================== side panel
    def _mode_changed(self, *args):
        batch = self.batch_mode()
        clicked = args[0].text() if args and hasattr(args[0], "text") else None
        applog.event("Mode -> %s · %s · via %s", "Batch" if batch else "One video",
                     f"user clicked '{clicked}'" if clicked else "set by the app", applog.caller())
        self.batch_sec.setVisible(True)
        self.single_spacer.setVisible(False)
        self._refresh_all()

    def _sync_preset(self):
        names = (self.name_edits[0].text(), self.name_edits[1].text())
        idx = next((i for i, (_, n) in enumerate(PRESETS) if tuple(n) == names), len(PRESETS))
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(idx)
        self.preset.blockSignals(False)

    def _preset_chosen(self, idx):
        names = self.preset.itemData(idx)
        if names:
            for e, n in zip(self.name_edits, names):
                e.setText(n)
            self._names_edited()

    def _names_edited(self, *_):
        self._sync_preset()
        if self.n_participants() == 1:
            self.prefs.setValue("name_single", self.name_edits[0].text())
        else:
            self.prefs.setValue("name1", self.name_edits[0].text())
            self.prefs.setValue("name2", self.name_edits[1].text())
            flag_name_checks(self.items, self.names())     # adult-child names: who is larger decides
            self._refresh_all()
        self._show_current_still()

    def _apply_people_mode(self):
        """Show the name fields and dyad options that fit the number of participants."""
        one = self.n_participants() == 1
        for w in (self.preset, self.swap_btn, *self._name_rows[1]):
            w.setVisible(not one)
        e = self.name_edits[0]
        e.blockSignals(True)
        if one:
            e.setText(self.prefs.value("name_single", "Participant"))
            e.setToolTip("Name of the person analysed in each video. Shown in this colour everywhere.")
        else:
            e.setText(self.prefs.value("name1", "Mother"))
            self.name_edits[1].setText(self.prefs.value("name2", "Infant"))
            e.setToolTip("Left person's name (in the first frame where both are visible). Shown in this colour "
                         "everywhere.")
        e.blockSignals(False)
        self._sync_preset()

    def _n_people_changed(self, *_):
        self.prefs.setValue("n_people", self.n_participants())
        self._scan_gen += 1                          # results of a scan still running are now out of date
        if self.scan_job is not None:
            self.scan_job.stop()                     # it stops after the current video; then all are looked for again
        self._apply_people_mode()
        for it in self.items:                      # people are looked for again with the new number
            if it.status in ("running", "queued"):
                continue
            it.scanned, it.people, it.swapped, it.include = False, None, False, True
            it.status, it.note = "new", ""
        self._refresh_all()
        if self.cur is not None:
            self.select(self.cur)
        self._scan_pending()

    def swap_current(self):
        it = self.current()
        if it is None:
            return
        it.swapped = not it.swapped
        it.extra.pop("names_from_run", None)     # the user's choice wins
        it.extra.pop("names_by_size", None)
        it.extra["swapped_by_user"] = it.swapped
        if it.status == "check":
            it.status, it.note = "ready", "Names checked by you."
        self._refresh_all()
        self._show_current_still()

    def _list_clicked(self, li):
        idx = self.list.row(li)
        if self.busy() and idx != self.running:
            self.select(idx, view_only=True)
        else:
            self.select(idx)

    def _list_menu(self, pos):
        li = self.list.itemAt(pos)
        if li is None:
            return
        idx = self.list.row(li)
        sel = sorted(self.list.row(x) for x in self.list.selectedItems())
        targets = sel if idx in sel else [idx]          # right-click on a selected video acts on all selected
        targets = [i for i in targets if i != self.running]
        n = len(targets)
        some_in = any(self.items[i].include for i in targets)
        some_out = any(not self.items[i].include for i in targets)
        menu = QMenu(self)
        rm = menu.addAction("Remove from list" if n <= 1 else f"Remove {n} videos from list")
        rm.setEnabled(n > 0)
        many = "" if n <= 1 else f" ({n} videos)"
        inc = menu.addAction("Include in 'Analyse all'" + many)
        inc.setEnabled(some_out)
        out = menu.addAction("Leave out of 'Analyse all'" + many)
        out.setEnabled(some_in)
        menu.addSeparator()
        sel_all = menu.addAction("Select all videos (Ctrl+A)")
        qrep = menu.addAction("Save video quality report…")
        act = menu.exec(self.list.mapToGlobal(pos))
        if act is qrep:
            self.save_quality_report()
            return
        if act is sel_all:
            self.list.selectAll()
            return
        if act is rm:
            for i in sorted(targets, reverse=True):
                applog.event("Removed from list: %s", self.items[i].name)
                self.items.pop(i)
                if self.cur is not None and self.cur >= i:
                    self.cur = max(0, self.cur - 1) if self.items else None
                if self.running is not None and self.running > i:
                    self.running -= 1
                self._run_list = [j - (j > i) for j in self._run_list if j != i]
            self.list.clearSelection()
            self._refresh_all()
            if self.cur is not None:
                self.select(self.cur)
            else:
                self._clear_player()
        elif act in (inc, out):
            for i in targets:
                if self.items[i].include != (act is inc):
                    self.items[i].include = act is inc
                    applog.event("%s 'Analyse all': %s", "Included in" if act is inc else "Left out of", self.items[i].name)
            self._refresh_all()

    def _clear_player(self):
        """No video left: empty player, plots, review and results, as when the app starts."""
        self.stop_playback()
        if self.cap is not None:
            self.cap.release()
        self.cap, self.info, self.results, self.cur = None, None, None, None
        if hasattr(self, "prep"):
            self.prep.load(None)
            self.prep_face.load(None)
        self.plots.clear()
        self.view.set_badge("")
        self.view.clear_frame("Add a video to start\n(＋ Open video, or drop a file here)")
        self.slider.blockSignals(True)
        self.slider.setRange(0, 0)
        self.slider.blockSignals(False)
        self.time_lbl.setText("0:00 / 0:00")
        self.review.clear("Nothing to review yet: after a video is tracked, its face crops appear here.")
        self._show_res_table(None)
        self.setWindowTitle(APP_NAME)
        self._refresh_all()

    def save_quality_report(self):
        checks = [it.extra["quality"] for it in self.items if it.extra.get("quality")]
        if not checks:
            QMessageBox.information(self, APP_NAME, "The videos are still being checked.")
            return
        start = str(self.items[0].path.parent / "facepose_video_quality.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Save video quality report", start, "CSV (*.csv)")
        if path:
            quality_table(checks).to_csv(path, index=False)
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _refresh_rows(self):
        """Redraw the rows only (status, highlight of the shown video and of videos picked with Ctrl/Shift)."""
        many = len(self.list.selectedItems()) > 1
        for i, it in enumerate(self.items):
            li = self.list.item(i)
            w = self.list.itemWidget(li) if li is not None else None
            if w is not None:
                w.update_from(it, i == self.running, i == self.cur, picked=many and li.isSelected())

    def _refresh_all(self):
        """Redraw the batch list, the counters and the current-video panel."""
        if hasattr(self, "prep"):
            self.prep._enable()
            self.prep_face._enable()
        while self.list.count() < len(self.items):
            li = QListWidgetItem()
            li.setSizeHint(QSize(270, 32))
            self.list.addItem(li)
            self.list.setItemWidget(li, Row())
        while self.list.count() > len(self.items):
            self.list.takeItem(self.list.count() - 1)
        self._refresh_rows()
        n = len(self.items)
        done = sum(it.status == "done" for it in self.items)
        self.batch_title.setText(f"VIDEOS · {n}" if n else "VIDEOS")
        n_go = sum(1 for x in self.items if x.include and x.people is not None)   # what 'Analyse all' will run
        self.run_all_btn.setText(f"▶▶  Analyse all ({n_go})" if n > 1 else "▶▶  Analyse all")
        parts = [f"{done} done"] if n else []
        if self.busy():
            parts.append("1 running")
        if self.scanning:
            parts.append("checking…")
        self.batch_count.setText(" · ".join(parts))
        self.batch_hint.setVisible(n == 0)
        self._refresh_current()
        self._refresh_buttons()

    def _refresh_current(self):
        it = self.current()
        if it is None:
            for v in self.kv.values():
                v.setText("–")
            self.progress.setValue(0)
            self.people_lbl.setText("")
            return
        self.kv["File"].setText(it.name)
        self.kv["File"].setToolTip(str(it.path))
        if it.info:
            self.kv["Length"].setText(f"{fmt_duration(it.info['duration_s'])} · {it.info['width']}×{it.info['height']}"
                                      f" · {it.info['fps']:.0f} fps")
        q = it.extra.get("quality") or {}
        if q.get("rating"):
            extra = "" if q["rating"] == "good" else f" · {len([n for n in q['notes'] if n != 'No problems found.'])} note(s)"
            self.kv["Quality"].setText(f"<span style='color:{QUALITY_COLOUR[q['rating']]}'>◆</span> "
                                       f"{QUALITY_WORD[q['rating']]}{extra}")
            self.kv["Quality"].setToolTip("\n".join(q.get("notes", [])) +
                                          (f"\nSmaller face about {q['smaller_face_px']:.0f} px wide."
                                           if q.get("smaller_face_px") else ""))
        else:
            self.kv["Quality"].setText("checking…" if not it.scanned else "–")
        status = {"running": "", "done": "Analysed", "failed": "Failed", "stopped": "Stopped, partial results saved",
                  "check": "Ready · check names", "ready": "Ready to analyse",
                  "finding": "Looking for the person…" if self.n_participants() == 1 else "Looking for two people…",
                  "new": "Waiting to be checked", "queued": "Queued",
                  "no_people": "Person not found" if self.n_participants() == 1 else "Two people not found",
                  "skipped": "Skipped"}.get(it.status, it.status)
        if it.status == "running":
            status = getattr(self, "_status_msg", "Analysing…")
        self.kv["Status"].setText(status)
        self.kv["Status"].setToolTip(it.note)
        left = it.time_left() if it.status == "running" else None
        self.kv["Time left"].setText(f"about {fmt_duration(left)}" if left else "–")
        self.progress.setValue(int(1000 * (it.progress if it.status == "running" else
                                           1.0 if it.status == "done" else 0)))
        if it.people is not None:
            lab = it.labels(self.names())
            if len(lab) == 1 or len(it.people.get("people", [])) == 1:
                self.people_lbl.setText(f"Following: <b>{lab[0]}</b> (the largest person in view)")
                self.people_lbl.setTextFormat(Qt.RichText)
                return
            self.people_lbl.setText(f"Left: <b>{lab[0]}</b> · right: <b>{lab[1]}</b>"
                                    + (" (swapped)" if it.swapped else "") +
                                    ("<br><span style='color:#9a6700'>⚠ " + it.note + "</span>"
                                     if it.status == "check" else ""))
            self.people_lbl.setTextFormat(Qt.RichText)
        else:
            self.people_lbl.setText("")

    PYFEAT_S_PER_FACE = 1.5           # processor; reported by the Py-Feat authors (Cheong et al., 2023)

    def _pf_hint(self):
        """Expected Py-Feat time for the current video and settings, next to the faces/s choice."""
        lbl = getattr(self, "pf_time", None)
        if lbl is None:
            return
        info = self.info
        if not info or not self.pf_rate.isVisible():
            lbl.setText("")
            return
        secs = info["duration_s"]
        if self.length.currentData():
            secs = min(secs, float(self.length.currentData()))
        analysed = min(float(self.speed.currentData() or info["fps"]), info["fps"])
        per_s = analysed if self.pf_rate.value() <= 0 else min(self.pf_rate.value(), analysed)
        faces = secs * per_s * self.n_participants()
        try:                                     # measured on this computer by the last Py-Feat run
            measured = float(self.prefs.value("pyfeat_s_per_face", 0) or 0)
        except (TypeError, ValueError):
            measured = 0.0
        per_face = measured if measured > 0 else self.PYFEAT_S_PER_FACE
        t = faces * per_face + (20 if measured > 0 else 0)          # + loading Py-Feat's models
        from .engine import fmt_minutes
        lbl.setText(f"≈ {fmt_minutes(t)} for this video" if t >= 60 else "under a minute for this video")
        lbl.setToolTip(f"About {faces:,.0f} faces × {per_face:.2f} s per face, "
                       + ("as measured by the last Py-Feat run on this computer." if measured > 0 else
                          "the processor speed reported by Py-Feat's authors (faster on a graphics card)."))

    def _rate_hint(self):
        """A note under the settings when a choice asks for more than the video has:
        a rate above the video's frame rate, or a length longer than the video."""
        lbl = getattr(self, "rate_note", None)
        if lbl is None:
            return
        info, parts = self.info, []
        if info and info.get("fps"):
            fps, secs = float(info["fps"]), float(info.get("duration_s") or 0)
            chosen = self.speed.currentData()
            if chosen and float(chosen) > fps + 0.01:
                parts.append(f"Every frame will be analysed: this video has {fps:g} frames per second.")
            limit = self.length.currentData()
            if limit and secs and float(limit) >= secs:
                first = f"{int(limit)} s" if float(limit) < 60 else f"{int(limit) // 60} min"
                parts.append(f"It is {fmt_duration(secs)} long, so the whole video will be analysed "
                             f"(not only the first {first}).")
        text = " ".join(parts)
        if text != lbl.text():
            lbl.setText(text)
        lbl.setVisible(bool(text))

    def _refresh_buttons(self):
        self._pf_hint()
        self._rate_hint()
        live = self.busy() and self.running is not None and self.cur == self.running
        au_chip = getattr(self, "chip", {}).get("au")
        if au_chip is not None and au_chip.isEnabled() == live:
            au_chip.setEnabled(not live)            # AUs are computed after tracking, so none exist live
            au_chip.setToolTip("AUs appear after the face analysis, when you play the results. During the run "
                               "the app only tracks the people and the face mesh." if live else TIPS["au"])
        busy = self.busy()
        it = self.current()
        has_res = self.results is not None
        self.run_btn.setEnabled(not busy and it is not None and it.people is not None)
        self.run_all_btn.setEnabled(not busy and len(self.items) > 1 and
                                    any(x.include and x.people is not None for x in self.items))
        self.stop_btn.setEnabled(busy)
        for w in (self.add_btn, self.folder_add_btn, self.mode_single, self.mode_batch, self.method, self.body_model,
                  self.speed, self.length, self.preset, self.of_btn, self.pf_rate, *self.name_edits):
            w.setEnabled(not busy)
        self.swap_btn.setEnabled(not busy and it is not None and it.people is not None)
        self.n_people.setEnabled(not busy)
        for k in ("face", "body"):
            self.mod[k].setEnabled(not busy)
        if not self.modules()["face"]:
            for w in (self.method, self.crop_mode, self.of_btn, self.pf_rate):
                w.setEnabled(False)
        exporting = bool(getattr(self, "_exporting", False))
        for b in (self.export_btn, self.res_export):
            b.setEnabled(has_res and not busy and not exporting)
        has_dir = it is not None and it.out_dir.exists()
        self.res_folder.setEnabled(has_dir)
        self.res_patterns.setEnabled(not busy and has_res)
        g = it is not None and (it.out_dir / "results_guide.html").exists()
        self.guide_btn.setEnabled(g)
        self.res_guide.setEnabled(g)
        self.res_batch.setEnabled(bool(getattr(self, "_batch_summary", None)))
        self.play_btn.setEnabled(self.cap is not None and not busy)
        self.plot_btn.setEnabled(self.results is not None and not busy)
        rv = self.review.item
        self.review.cont.setEnabled(not busy and (any(x.status == "review" for x in self.items) or (
            rv is not None and rv.status in ("done", "stopped"))))
        self.slider.setEnabled(self.cap is not None and not busy)

    # =========================================================== add videos
    def add_videos(self):
        applog.event("Button 'Open videos' clicked")
        start = self.prefs.value("last_dir", str(Path.home()))
        filt = "Videos (" + " ".join("*" + e for e in VIDEO_EXT) + ");;All files (*)"
        paths, _ = QFileDialog.getOpenFileNames(self, "Open videos", start, filt)
        self.add_paths(paths)

    def add_folder(self):
        applog.event("Button 'Add folder' clicked")
        d = QFileDialog.getExistingDirectory(self, "Add every video in a folder", self.prefs.value("last_dir", ""))
        if not d:
            return
        paths = sorted(p for p in Path(d).iterdir() if p.suffix.lower() in VIDEO_EXT)
        applog.event("Folder chosen: %s · %d video(s)", d, len(paths))
        if not paths:
            QMessageBox.information(self, APP_NAME, "No videos (" + ", ".join(VIDEO_EXT) + ") in that folder.")
            return
        self.add_paths(paths)

    def add_paths(self, paths):
        paths = [Path(p) for p in paths if p]
        applog.event("Add %d video(s): %s · via %s", len(paths), ", ".join(p.name for p in paths[:5])
                     + (" …" if len(paths) > 5 else ""), applog.caller())
        if not paths:
            return
        self.prefs.setValue("last_dir", str(paths[0].parent))
        known = {it.path.resolve() for it in self.items}
        new = [VideoItem(p) for p in paths if p.resolve() not in known]
        first_new = len(self.items)
        self.items.extend(new)
        target = next((i for i, it in enumerate(self.items) if it.path.resolve() == paths[0].resolve()), first_new)
        self._refresh_all()
        self.select(target)
        self._scan_pending()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        applog.event("Files dropped on the window")
        paths = []
        for u in e.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.is_dir():
                paths += sorted(q for q in p.iterdir() if q.suffix.lower() in VIDEO_EXT)
            elif p.suffix.lower() in VIDEO_EXT:
                paths.append(p)
        self.add_paths(paths)

    # ---------------------------------------------------- find the two people
    def _scan_pending(self):
        if self.scanning or self.busy():
            return
        todo = [(i, it.path) for i, it in enumerate(self.items) if not it.scanned]
        if not todo:
            return
        for i, _ in todo:
            self.items[i].status = "finding" if i == todo[0][0] else "new"
        self.scanning = True
        self._scan_gen_running = self._scan_gen
        self._scan_paths = {i: p for i, p in todo}
        self.scan_job = start_job(self, ScanJob(todo, self.settings()))
        self.scan_job.item_started.connect(self._scan_started)
        self.scan_job.item_found.connect(self._scan_found)
        self.scan_job.item_failed.connect(self._scan_failed)
        self.scan_job.finished.connect(self._scan_finished)
        self._refresh_all()

    def _item_for(self, idx, path):
        """Index of the item for path (the list may have changed while the scan ran)."""
        if idx < len(self.items) and self.items[idx].path == path:
            return idx
        return next((i for i, it in enumerate(self.items) if it.path == path), None)

    def _scan_stale(self):
        """True when Participants changed after this scan started: its results are for the old number."""
        return getattr(self, "_scan_gen_running", 0) != self._scan_gen

    def _scan_started(self, idx):
        if self._scan_stale():
            return
        i = self._item_for(idx, self._scan_paths.get(idx))
        if i is not None:
            self.items[i].status = "finding"
            self._refresh_all()

    def _scan_found(self, idx, info, people, quality=None):
        if self._scan_stale():
            return                                   # found with the old number of participants: looked for again
        i = self._item_for(idx, self._scan_paths.get(idx))
        if i is None:
            return
        it = self.items[i]
        it.info, it.people, it.scanned = info, people, True
        it.extra["quality"] = quality or {}
        if people is None:
            it.status, it.note = "no_people", ("Nobody was found in the first 20 seconds."
                                               if self.n_participants() == 1 else
                                               "Two people were not visible together in the first 20 seconds.")
            it.include = False
        else:
            self._names_from_runs(it)
            it.status = "done" if it.has_results() else "review" if it.waiting_for_review() else "ready"
            if it.status == "done":
                try:
                    it.summary = json.loads((it.out_dir / "summary.json").read_text())
                    it.note = "Already analysed; results are in " + str(it.out_dir.relative_to(it.path.parent))
                except Exception:
                    it.status = "ready"
        flag_name_checks(self.items, self.names())
        batch_notes([x.extra["quality"] for x in self.items if x.extra.get("quality")])
        self._refresh_all()
        if i == self.cur:
            self.select(i)

    def _names_from_runs(self, it):
        """Who is who from the newest earlier run of this video: if that run gave the current names in the
        other order, the names are swapped here too, so a new run (or 'Analyse all') keeps them right."""
        it.extra.pop("names_from_run", None)
        names = self.names()
        if len(names) != 2 or it.people is None or len(it.people.get("people", [])) != 2:
            return
        for run, f in it.runs():
            try:
                labels = json.loads(f.read_text()).get("labels") or []
            except Exception:
                continue
            if sorted(labels) != sorted(names):
                continue                             # names changed since: cannot match, keep the default
            it.swapped = labels == list(reversed(names))
            it.extra["names_from_run"] = run_label(run)
            try:
                rs = json.loads((f.parent / RUN_SETTINGS).read_text()) if (f.parent / RUN_SETTINGS).exists() else {}
            except ValueError:
                rs = {}
            if rs.get("names_checked_by_user"):
                it.extra["names_checked"] = True
            applog.event("Names from earlier run · %s · %s · swapped %s", it.name, run or "earlier run", it.swapped)
            return

    def _scan_failed(self, idx, msg):
        if self._scan_stale():
            return
        i = self._item_for(idx, self._scan_paths.get(idx))
        if i is not None:
            it = self.items[i]
            it.scanned, it.status, it.note, it.include = True, "failed", "Could not open the video: " + msg, False
            applog.error("Could not open video %s: %s", it.name, msg)
            self._refresh_all()

    def _scan_finished(self, _):
        self.scanning = False
        self.scan_job = None
        if any(not it.scanned for it in self.items):
            self._scan_pending()
            return
        self._refresh_all()
        if self._open_review_after_scan:
            self._open_review_after_scan = False
            self.run_all()

    # =========================================================== show a video
    def select(self, idx, view_only=False):
        if idx is None or idx >= len(self.items):
            return
        self.stop_playback()
        self.cur = idx
        it = self.items[idx]
        self.results = None
        self.plots.clear()
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(it.path))
        self._next_pos = None
        try:
            self.info = it.info or (video_info(it.path) if it.path.exists() else None)
        except Exception as e:                      # a file that is not a readable video: show it, do not crash
            self.info = None
            applog.error("Cannot read video %s: %s", it.name, e)
        it.info = it.info or self.info
        self._update_frame_labels()
        self.view.set_badge("")
        n_frames = int((self.info or {}).get("frames") or 0)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n_frames - 1))       # the real length, before any analysis
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        if self.info:
            self.time_lbl.setText(f"{fmt_duration(0)} / {fmt_duration(max(0, n_frames - 1) / (self.info['fps'] or 30.0))}")
        if it.status == "done" and it.has_results():
            self._load_results(it)
        else:
            self._show_res_table(None)
            self._show_current_still()
        if it.status in ("review", "done", "stopped") and not self.busy():
            try:
                summ = json.loads((it.out_dir / "summary.json").read_text())
                if not (summ.get("modules") or {}).get("face", True):
                    fr = self._face_run(it)                  # this run is body only: show the newest run with face crops
                    if fr is None:
                        self.review.clear("Face analysis was switched off for this video, so there are no face crops.")
                    else:
                        run, fsum = fr
                        view = copy.copy(it)
                        view.run = run
                        view.status = "done" if fsum.get("stage", "done") == "done" else "review"
                        self.review.load(view, fsum["labels"], note=(
                            f"<span style='color:#57606a'>Run shown here: <b>{run_label(run)}</b> (the newest run "
                            f"with face analysis; the selected run {run_label(it.run or LEGACY_RUN)} is body only)."
                            f"</span><br>"))
                else:
                    self.review.load(it, summ["labels"])
            except Exception as e:
                traceback.print_exc()
                self.review.clear(f"Could not open the crops: {e}")
        elif not self.busy():
            self.review.clear("Nothing to review for this video." if it.status != "running" else None)
        self._fill_runs(it)
        if hasattr(self, "prep"):
            self.prep.load(it)
            self.prep_face.load(it)
        self.setWindowTitle(f"{APP_NAME} — {it.name}")
        self._refresh_all()

    @staticmethod
    def _face_run(it):
        """(run name, summary) of the newest run of this video that has face analysis, or None."""
        for run, f in it.runs():
            try:
                s = json.loads(Path(f).read_text())
            except Exception:
                continue
            if (s.get("modules") or {}).get("face", True) and s.get("stage", "done") in ("done", "tracked"):
                return run, s
        return None

    def _show_current_still(self):
        it = self.current()
        if it is None or self.results is not None or (self.busy() and self.cur == self.running):
            return
        img = labelled_frame(it, self.names(), self.colours_bgr())
        if img is None:
            img = first_frame(it.path)
        if img is not None:
            self.view.show_frame(img)
            self.view.set_badge(("Person found · check the name" if self.n_participants() == 1 else
                                 "Who is who · check the names") if it.people is not None else "")
        else:
            self.view.clear_frame("Cannot read this video.")
        self._refresh_current()

    # =========================================================== options
    def _method_changed(self, *_):
        key = self.method.currentData()
        m = METHODS[key]
        ok, why = m.available(self.settings())
        self.method.setToolTip(TIPS["method"] + ("" if ok else f"\n\nNot available now: {why}"))
        self.of_btn.setVisible(key == "openface")
        self.pf_rate.setVisible(key == "pyfeat")
        self.pf_time.setVisible(key == "pyfeat")
        self._pf_hint()
        self.of_btn.setText("Locate OpenFace…" if not ok and key == "openface" else "OpenFace ✓")
        if key == "openface":
            self.of_btn.setToolTip(f"Using {self._openface_path()}\nClick to choose a different OpenFace."
                                   if ok else why)
        self.prefs.setValue("au_method", key)

    def _openface_path(self):
        """The saved OpenFace location if it still exists, otherwise one found automatically."""
        saved = self.prefs.value("openface_exe", "")
        if saved and Path(saved).exists():
            return saved
        from .au_methods import find_openface
        found = find_openface()
        if found:
            self.prefs.setValue("openface_exe", found)
        return found

    def set_openface(self):
        path, _ = QFileDialog.getOpenFileName(self, "Where is OpenFace's FeatureExtraction program?",
                                              self.prefs.value("openface_exe", str(Path.home())),
                                              "FeatureExtraction (FeatureExtraction*);;All files (*)")
        if path:
            self.prefs.setValue("openface_exe", path)
            self._method_changed()

    def _show_changed(self, *_):
        for k, b in self.chip.items():
            self.show_opts[k] = b.isChecked()        # the running analysis reads this same dict
            self.prefs.setValue(f"show_{k}", b.isChecked())
        if self.results is not None:
            self._show(self.frame_idx)

    # =========================================================== run
    def _check_ready(self):
        missing = [m for m in ("face_landmarker.task", self._tracking_model())
                   if not (self.models_dir / m).exists()]
        if missing:
            QMessageBox.warning(self, APP_NAME, f"Model files not found in {self.models_dir}: {', '.join(missing)}")
            return False
        from .body_models import available
        ok, why = available(self._body_points()) if self.modules()["body"] else (True, "")   # Body off: model unused
        if not ok:
            QMessageBox.warning(self, APP_NAME, why)
            return False
        s = self.settings()
        if not self.modules()["face"]:
            return True
        ok, why = METHODS[s.au_method].available(s)
        if not ok:
            QMessageBox.warning(self, APP_NAME, why)
            return False
        return True

    def _live_blocks(self):
        if self.live.running():
            QMessageBox.information(self, APP_NAME, "Stop the live camera first (Live camera tab): the analysis needs "
                                                    "the computer's full speed.")
            return True
        return False

    def run_this(self):
        """'Analyse this video': the video selected in the list."""
        applog.event("Button 'Analyse this video' clicked")
        self._run_all_flag = False
        self.run()

    def run_all(self):
        """'Analyse all': every video in the list, after the name check."""
        applog.event("Button 'Analyse all' clicked · %d video(s) in the list", len(self.items))
        self._run_all_flag = True
        try:
            self.run()
        finally:
            self._run_all_flag = False

    def run(self):
        if self.busy() or not self.items or self._live_blocks() or not self._check_ready():
            return
        if not self.batch_mode():
            it = self.current()
            if it is None or it.people is None:
                return
            rn = run_name(self.settings(), self._fps_of(it), self._secs_of(it))
            if it.has_run(rn) and QMessageBox.question(
                    self, APP_NAME, f"{it.name} already has a run with these settings ({run_label(rn)}).\n\n"
                    "Analyse it again and replace that run? Runs with other settings are kept.") \
                    != QMessageBox.Yes:
                return
            if (len(it.people.get("people", [])) == 2 and self.n_participants() == 2
                    and not it.extra.get("names_checked")):
                # names are given by position: always show who is who once before a two-person analysis
                dlg = ReviewDialog(self, [it], self.names(), self.colours_bgr())
                if dlg.exec() != QDialog.Accepted or not it.include:
                    it.include = True
                    self._refresh_all()
                    return
                it.extra["names_checked"] = True
                self._refresh_all()
            self._start([self.cur])
            return
        if self.scanning or any(not it.scanned for it in self.items):
            self._open_review_after_scan = True
            self.kv["Status"].setText("Checking every video for two people; the review opens when done.")
            self._scan_pending()
            return
        candidates = [it for it in self.items if it.people is not None]
        settings = self.settings()
        for it in candidates:
            if it.has_run(run_name(settings, self._fps_of(it), self._secs_of(it))):
                it.include = False                   # already run with these settings: off unless ticked
        dlg = ReviewDialog(self, candidates, self.names(), self.colours_bgr())
        if dlg.exec() != QDialog.Accepted:
            self._refresh_all()
            return
        todo = [i for i, it in enumerate(self.items) if it.include and it.people is not None]
        if not todo:
            QMessageBox.information(self, APP_NAME, "No videos are included.")
            self._refresh_all()
            return
        self._start(todo)

    def _start(self, indices, mode=None):
        if mode is None:
            mode = "track" if (self.crop_mode.currentData() == "review" and self.modules()["face"]) else "all"
        applog.event("Run · stage %s · %d video(s): %s · face %s · body model %s · %s/s · crops %s · modules %s",
                     mode, len(indices), ", ".join(self.items[i].name for i in indices[:5]),
                     self.method.currentData(), self.body_model.currentData(), self.speed.currentData(),
                     self.crop_mode.currentData(), self.modules())
        self.prefs.setValue("crop_mode", self.crop_mode.currentData())
        self._run_mode = mode
        self.prefs.setValue("pyfeat_fps", self.pf_rate.value())
        self.prefs.setValue("body_model", self.body_model.currentData())
        self.prefs.setValue("rate", self.speed.currentData())
        self.stop_playback()
        names = self.names()
        settings = self.settings()
        reuse_ok = {}
        if mode != "faces":                          # earlier tracking with the same settings and names?
            for i in indices:
                it = self.items[i]
                d = self._reusable_tracking(it, self._tracking_key(it, settings))
                if d is not None:
                    reuse_ok[i] = d
        reuse = False
        if reuse_ok:
            box = QMessageBox(self)
            box.setWindowTitle(APP_NAME)
            box.setIcon(QMessageBox.Question)
            n = len(reuse_ok)
            box.setText(f"{'This video has' if n == 1 else f'{n} of these videos have'} tracking from an earlier run "
                        "with the same settings (frames per second, people, names).")
            box.setInformativeText("Use it to save time: only the face method (and body model) run again, on the "
                                   "same face crops, including any crop review you did. Or track again from the start.")
            use_btn = box.addButton("Use earlier tracking (faster)", QMessageBox.AcceptRole)
            box.addButton("Track again", QMessageBox.DestructiveRole)
            cancel = box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(use_btn)
            box.exec()
            if box.clickedButton() is cancel:
                return
            reuse = box.clickedButton() is use_btn
            applog.event("Earlier tracking · %d video(s) · %s", n, "use" if reuse else "track again")
        jobs = []
        for i in indices:
            it = self.items[i]
            labels = it.labels(names)
            job_settings = None
            if mode == "faces":                     # keep the names and settings of the run being continued
                try:
                    labels = json.loads((it.out_dir / "summary.json").read_text())["labels"]
                except Exception:
                    pass
                job_settings = self._run_settings_for(it, settings)
            else:
                it.run = run_name(settings, self._fps_of(it), self._secs_of(it))    # one folder per set of settings
                it.summary = None
                key = self._tracking_key(it, settings)
                if reuse and i in reuse_ok:
                    it.extra["tracking"], it.extra["tracking_reused"] = reuse_ok[i].name, True
                else:
                    it.extra["tracking"], it.extra["tracking_reused"] = self._tracking_for_new(it, key).name, False
                self._write_run_settings(it, settings, mode)
            job_mode = mode
            if it.extra.get("tracking_reused") and mode != "faces":
                review = json.loads((it.out_dir.tracking / "crop_review.json").read_text()) \
                    if (it.out_dir.tracking / "crop_review.json").exists() else {}
                needs_review = mode == "track" and not review.get("reviewed")
                job_mode = "reuse_track" if needs_review else "reuse_all"
            it.status, it.progress, it.note = "queued", 0.0, ""
            jobs.append((i, it.path, labels, it.out_dir, job_settings, job_mode))
        self._run_list = list(indices)
        self._batch_started = time.time()
        self._batch_summary = None
        self.running = indices[0]
        self.tabs.setCurrentIndex(0)
        self.batch_job = start_job(self, BatchJob(jobs, settings, mode))
        self.batch_job.item_started.connect(self._item_started)
        self.batch_job.progress.connect(self._on_progress)
        self.batch_job.frame.connect(self._on_frame)
        self.batch_job.item_done.connect(self._item_done)
        self.batch_job.item_failed.connect(self._item_failed)
        self.batch_job.item_stopped.connect(self._item_stopped)
        self.batch_job.finished.connect(self._batch_finished)
        self._refresh_all()

    def _item_started(self, idx):
        self.running = idx
        it = self.items[idx]
        it.status, it.started, it.progress = "running", time.time(), 0.0
        self._status_msg = "Starting…"
        self.select(idx)
        self.view.set_badge("LIVE · starting")
        self._scroll_to(idx)

    def _scroll_to(self, idx):
        li = self.list.item(idx)
        if li is not None:
            self.list.scrollToItem(li, QAbstractItemView.PositionAtCenter)

    def _on_progress(self, f, m):
        if self.running is None:
            return
        it = self.items[self.running]
        it.note_progress(f)
        if m:
            self._status_msg = m.split(" — ")[0]      # the time left has its own row
            live = m.startswith(("Analysing", "Learning who is who"))
            if self.cur == self.running and not live:
                # steps without a live picture (body model, crops, face analysis, reports): say what runs,
                # so the still image does not look frozen
                step = m.split(" · ")[0].split(":")[0].rstrip("…. ")
                self.view.set_badge(f"{step} · working ({100 * f:.0f}%) · the picture pauses during this step")
        w = self.list.itemWidget(self.list.item(self.running))
        if w:
            w.update_from(it, True, self.running == self.cur)
        if self.cur == self.running:
            self._refresh_current()

    def _on_frame(self, img):
        if self.running is not None and self.cur == self.running:
            self.view.show_frame(img)
            it = self.items[self.running]
            self.view.set_badge(f"LIVE · analysing · {100 * it.progress:.0f}%")

    def _learn_pyfeat_speed(self, summary):
        """Seconds per face of a finished Py-Feat run on this computer, for the time estimate."""
        try:
            if (summary.get("au_method") or {}).get("method") != "pyfeat" or summary.get("stopped_early"):
                return
            info = json.loads((self.items[self.running].out_dir / "au_info.json").read_text()) \
                if self.running is not None else {}
            faces = int(summary.get("frames_analysed") or 0) * len(summary.get("labels") or [])
            if info.get("sample_fps") and float(info["sample_fps"]) > 0:
                faces = int(faces * min(1.0, float(info["sample_fps"]) / float(summary.get("analysed_per_second") or 1)))
            t = float(summary.get("face_runtime_s") or 0) - 20      # model loading not per face
            if faces > 50 and t > 0:
                self.prefs.setValue("pyfeat_s_per_face", round(t / faces, 3))
                applog.event("Py-Feat speed on this computer: %.3f s per face", t / faces)
        except Exception:
            traceback.print_exc()

    def _item_done(self, idx, summary):
        it = self.items[idx]
        applog.event("Finished stage '%s' · %s · stopped early: %s · body model %s · %s s",
                     summary.get("stage"), it.name, bool(summary.get("stopped_early")), summary.get("body_model"),
                     summary.get("runtime_s"))
        it.summary = summary
        self._learn_pyfeat_speed(summary)
        if summary.get("stage") == "tracked" and not summary.get("stopped_early"):
            it.status, it.note, it.progress = "review", "Tracking done: check the crops in the Review crops tab.", 1.0
            self._refresh_all()
            return
        it.status = "stopped" if summary.get("stopped_early") else "done"
        it.note = "Stopped early; the results cover the part analysed." if it.status == "stopped" else ""
        it.progress = 1.0
        if idx == self.cur and len(self._run_list) == 1:
            self._load_results(it)
        if idx == self.cur:
            self._fill_runs(it)
        self._refresh_all()

    def _item_failed(self, idx, msg):
        it = self.items[idx]
        applog.error("FAILED · %s · %s", it.name, msg)
        it.status, it.note = "failed", msg
        self._refresh_all()

    def _item_stopped(self, idx, msg):
        it = self.items[idx]
        applog.event("Stopped before results could be saved · %s · %s", it.name, msg)
        it.status, it.note = "stopped", "Stopped before results could be saved; analyse it again to get results."
        self._refresh_all()

    def _batch_finished(self, _):
        stopped = self.batch_job is not None and self.batch_job._stop
        for i in self._run_list:
            if self.items[i].status in ("queued", "running"):
                self.items[i].status = "stopped" if stopped else "queued"
        self.running = None
        self.batch_job = None
        self.view.set_badge("")
        done = [self.items[i] for i in self._run_list if self.items[i].status == "done"]
        failed = [self.items[i] for i in self._run_list if self.items[i].status == "failed"]
        to_review = [i for i in self._run_list if self.items[i].status == "review"]
        if to_review:
            self.select(to_review[0])
            self.tabs.setCurrentIndex(1)
            self._refresh_all()
            QMessageBox.information(self, APP_NAME, f"Tracking finished for {len(to_review)} video(s). Check the "
                                    "crops in the Review crops tab (flagged stretches are orange; click a video "
                                    "in the list to switch), then press 'Continue: analyse faces'.")
            return
        if len(self._run_list) > 1 and done:
            folder = done[0].path.parent
            out = folder / f"facepose_batch_summary_{time.strftime('%Y-%m-%d_%H%M')}.csv"
            try:
                self._batch_summary = write_batch_summary(done, out)
            except Exception as e:
                traceback.print_exc()
                QMessageBox.warning(self, APP_NAME, f"Could not write the batch summary: {e}")
        self.select(self.cur)
        self._refresh_all()
        if len(self._run_list) > 1:
            mins = (time.time() - self._batch_started) / 60
            text = f"All videos finished in {mins:.0f} min: {len(done)} analysed"
            text += f", {len(failed)} failed (hover them in the list for the reason)" if failed else ""
            text += "." + (f"\n\nSummary of all videos saved as {self._batch_summary.name}" if self._batch_summary else "")
            QMessageBox.information(self, APP_NAME, text)
        elif failed:
            QMessageBox.critical(self, APP_NAME, "Analysis failed:\n" + failed[0].note)

    def _continue_faces(self):
        """Stage 3 for every video whose crops were reviewed (or are waiting for review)."""
        from .crops import mark_reviewed
        if self.busy():
            return
        cur = self.review.item
        if cur is not None and not any(cur is x for x in self.items):   # the Review tab shows another run
            real = next((x for x in self.items if x.path == cur.path), None)
            if real is not None:
                real.run = cur.run
                if cur.status == "review":
                    real.status = "review"
            cur = real
        if cur is not None and cur.status in ("done", "stopped"):
            # re-analysis of one finished video after changing its crops
            if QMessageBox.question(self, APP_NAME,
                                    f"Re-analyse the faces of {cur.name}?\n\nRun: {run_label(cur.run or LEGACY_RUN)}"
                                    "\n\nTracking is kept. The face results of this run (action units, expressions, "
                                    "quality, summary) are replaced, using your crop decisions and this run's own "
                                    "face method, so the folder name stays true. To try another face method, "
                                    "choose it and press 'Analyse this video': that makes a new run.",
                                    QMessageBox.Yes | QMessageBox.Cancel) != QMessageBox.Yes:
                return
            todo = [self.items.index(cur)]
        else:
            todo = [i for i, it in enumerate(self.items) if it.status == "review"]
        if not todo:
            QMessageBox.information(self, APP_NAME, "No videos are waiting for review.")
            return
        if self._live_blocks() or not self._check_ready():
            return
        for i in todo:
            it = self.items[i]
            try:
                labels = json.loads((it.out_dir / "summary.json").read_text())["labels"]
                mark_reviewed(it.out_dir, labels)
            except Exception:
                traceback.print_exc()
        self.tabs.setCurrentIndex(0)
        self._start(todo, mode="faces")

    def stop(self):
        applog.event("Stop pressed")
        if self.batch_job:
            self.batch_job.stop()
            self._status_msg = "Stopping… results so far will be saved."
            self._refresh_current()

    # =========================================================== runs (one folder per set of settings)
    def _write_run_settings(self, it, settings, mode):
        """run_settings.json in the run folder: what produced these numbers."""
        ex = settings.extra
        info = {"run": it.run, "video": it.name, "app_version": __version__,
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "face_method": settings.au_method if (ex.get("modules") or {}).get("face", True) else None,
                "face_method_name": self.method.currentText(),
                "pyfeat_faces_per_s": (ex.get("pyfeat_fps") or "every analysed frame") if settings.au_method == "pyfeat" else None,
                "body_model": ex.get("body_choice"), "body_model_name": self.body_model.currentText(),
                "frames_analysed_per_s": settings.rate, "video_fps": self._fps_of(it),
                "frames_analysed_per_s_actual": (min(float(settings.rate), self._fps_of(it))
                                                 if self._fps_of(it) else settings.rate),
                "length_s": settings.max_seconds,
                "participants": ex.get("n_people"), "names_left_to_right": it.labels(self.names()),
                "names_swapped": it.swapped, "names_checked_by_user": bool(it.extra.get("names_checked")),
                "names_set_by_body_size": bool(it.extra.get("names_by_size")), "modules": ex.get("modules"),
                "crops": self.crop_mode.currentData(),
                "tracking": it.extra.get("tracking"), "tracking_reused": bool(it.extra.get("tracking_reused")),
                "keep_openface_crop_videos": bool(ex.get("keep_openface_crops")),
                "results_layout": "face_pose results layout 1"}
        try:
            root = it.base_dir / "runs" / it.run
            root.mkdir(parents=True, exist_ok=True)
            pset = self.pattern_set()
            info["pattern_set"] = pset["name"]
            (root / RUN_SETTINGS).write_text(json.dumps(info, indent=2), encoding="utf-8")
            (root / "pattern_rules.json").write_text(json.dumps(pset, indent=2), encoding="utf-8")
            vi = it.base_dir / "video_info.json"
            if not vi.exists():
                v = dict(it.info or video_info(it.path))
                v.update(video=it.name, quality_check=it.extra.get("quality") or {})
                vi.write_text(json.dumps(v, indent=2, default=str), encoding="utf-8")
        except Exception:
            traceback.print_exc()

    def _tracking_key(self, it, settings):
        fps = self._fps_of(it)
        rate = "allframes" if fps and float(settings.rate) >= fps - 0.01 else f"{float(settings.rate):g}fps"
        model = BODY_SHORT.get(self._tracking_model(), "balanced")
        return tracking_key(rate, model, self.n_participants(), effective_seconds(settings.max_seconds, self._secs_of(it)))

    def _reusable_tracking(self, it, key):
        """A finished tracking folder for this key whose people match the names now (left to right)."""
        labels = it.labels(self.names())
        for d in reversed(tracking_folders(it.base_dir, key)):
            info = tracking_info(d)
            if info and list(info.get("labels") or []) == labels:
                return d
        return None

    def _tracking_for_new(self, it, key):
        """Folder for new tracking: reuse a folder no other run uses (e.g. the run being replaced), else a new one."""
        used = set()
        for d in (it.base_dir / "runs").glob("*/run_settings.json") if (it.base_dir / "runs").is_dir() else []:
            if d.parent.name == it.run:
                continue
            try:
                used.add(json.loads(d.read_text()).get("tracking"))
            except ValueError:
                pass
        for d in tracking_folders(it.base_dir, key):
            if d.name not in used:
                return d
        return new_tracking_folder(it.base_dir, key)

    @staticmethod
    def _fps_of(it):
        """The video's own frame rate, or None when not known yet."""
        try:
            return float((it.info or video_info(it.path))["fps"]) or None
        except Exception:
            return None

    @staticmethod
    def _secs_of(it):
        """The video's length in seconds, or None when not known yet."""
        try:
            return float((it.info or video_info(it.path))["duration_s"]) or None
        except Exception:
            return None

    def _run_settings_for(self, it, settings):
        """The settings a run was made with (face method, Py-Feat faces/s), so continuing or
        re-analysing it does not mix methods inside one folder."""
        import copy
        own = copy.deepcopy(settings)
        try:
            info = json.loads((it.out_dir / RUN_SETTINGS).read_text())
        except Exception:
            return None                              # earlier run without the file: current settings
        if info.get("face_method"):
            own.au_method = info["face_method"]
        if info.get("face_method") == "pyfeat":
            r = info.get("pyfeat_faces_per_s")
            own.extra["pyfeat_fps"] = 0.0 if isinstance(r, str) else float(r or 5.0)
        if info.get("frames_analysed_per_s"):
            own.rate = float(info["frames_analysed_per_s"])
        return own

    def _fill_runs(self, it):
        """The Run: list in the Results tab, newest first."""
        self.res_run.blockSignals(True)
        self.res_run.clear()
        runs = it.runs() if it is not None else []
        for name, f in runs:
            when = time.strftime("%d %b %H:%M", time.localtime(f.stat().st_mtime))
            self.res_run.addItem(f"{run_label(name)}   ({when})", name)
        if it is not None and runs:
            k = self.res_run.findData(it.run if it.run is not None else runs[0][0])
            self.res_run.setCurrentIndex(max(0, k))
        self.res_run.setEnabled(len(runs) > 1 and not self.busy())
        self.res_run.blockSignals(False)
        n = len(runs)
        self.res_run_info.setText("" if n == 0 else "1 run saved for this video." if n == 1 else
                                  f"{n} runs saved for this video; each is in its own folder.")

    def _run_chosen(self, k):
        it = self.current()
        name = self.res_run.itemData(k)
        if it is None or self.busy() or name is None or name == it.run:
            return
        applog.event("Run chosen · %s · %s", it.name, name or "earlier run")
        it.run, it.summary = name, None
        it.status = "done" if it.has_results() else "review" if it.waiting_for_review() else "ready"
        if it.status == "done":
            try:
                it.summary = json.loads((it.out_dir / "summary.json").read_text())
            except Exception:
                it.status = "ready"
        self.select(self.cur)

    # =========================================================== results
    def _load_results(self, it: VideoItem):
        try:                                         # results from an earlier version: correct them once
            from .upgrade import upgrade_run
            did = upgrade_run(it.out_dir)
            if did:
                it.summary = None
                applog.event("Results of %s brought up to date: %s", it.name, "; ".join(did))
        except Exception:
            traceback.print_exc()
        try:
            summary = it.summary or json.loads((it.out_dir / "summary.json").read_text())
            it.summary = summary
            self.results = Results(it.out_dir, summary["labels"])
        except Exception as e:
            traceback.print_exc()
            self.results = None
            self.view.clear_frame(f"Could not load the results: {e}")
            return
        self.results.colours = self.colours_bgr(summary["labels"])
        self.method_key = summary.get("au_method", {}).get("method", "mediapipe")
        self._plot_ctx = (self.method_key, summary.get("modules"), self.colours_hex(summary["labels"]))
        self._replot()
        self.slider.setRange(0, max(int(self.results.frames[-1]), int((self.info or {}).get('frames') or 0) - 1))
        self._show_res_table(it)
        self.seek(int(self.results.frames[0]))
        self.view.set_badge("")

    def _show_res_table(self, it):
        if it is None or not (it.out_dir / "summary.csv").exists():
            self.table.clear()
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.res_title.setText("No results for this video yet." if it else
                                   "No results yet. Run an analysis, or open existing results from the ? menu.")
            return
        s = it.summary or {}
        df = pd.read_csv(it.out_dir / "summary.csv")
        meth = s.get("au_method", {}).get("method_name", "")
        stopped = " (stopped early)" if s.get("stopped_early") else ""
        self.res_title.setText(
            f"<b>{it.name}</b> · analysed {fmt_duration(s.get('analysed_seconds'))}{stopped} in "
            f"{s.get('runtime_s', 0) / 60:.1f} min · AU method: <b>{meth}</b> · uncertain frames: "
            f"{s.get('flagged_frames', '–')}."
            + (" · <b>Raw results</b>: nothing cleaned yet; clean them in the Preprocessing tab." if s.get("raw") else "")
            + " Hover a row for what it means; the guide explains everything.")
        people = df.person.astype(str).tolist()
        cols = [c for c in df.columns if c not in ("person", "video", "au_method", "body_model")]
        self.table.clear()
        self.table.setColumnCount(1 + len(people))
        self.table.setRowCount(len(cols))
        self.table.setHorizontalHeaderLabels(["Measure"] + people)
        for r, c in enumerate(cols):
            item = QTableWidgetItem(self._measure_name(c))
            item.setToolTip(self._measure_tip(c))
            self.table.setItem(r, 0, item)
            for k in range(len(people)):
                v = df[c].iloc[k]
                txt = "–" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, float) else str(v))
                cell = QTableWidgetItem(txt)
                cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, k + 1, cell)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for k in range(len(people)):
            hdr.setSectionResizeMode(k + 1, QHeaderView.ResizeToContents)

    @staticmethod
    def _measure_name(c):
        fixed = {"analysed_seconds": "Seconds analysed", "frames_analysed": "Frames analysed",
                 "body_found_pct": "Body found (% of frames)", "face_found_pct": "Face found (% of frames)",
                 "face_measurable_seconds": "Face measurable (seconds)",
                 "hand_speed_mean": "Hand movement, mean (body sizes/s)", "hand_moving_pct": "Hands moving (% of time)",
                 "torso_speed_mean": "Torso movement, mean (body sizes/s)", "head_yaw_mean_deg": "Head turn, mean (°)",
                 "head_pitch_mean_deg": "Head tilt up/down, mean (°)", "movement_unit": "Movement unit"}
        if c in fixed:
            return fixed[c]
        if c.startswith("move_"):
            seen = c.endswith("_seen_pct")
            reg = c[5:-9] if seen else c[5:-5]
            return f"{REGION_NAMES.get(reg, reg)} " + ("seen (% of frames)" if seen else "movement, mean (body sizes/s)")
        if c.startswith("AU"):
            au, _, rest = c.partition("_")
            what = {"mean": "mean", "active_pct": "active (% of time)", "episodes": "episodes",
                    "episodes_per_min": "episodes per minute",
                    "marked_or_more_pct": "level C or stronger (% of time)"}.get(rest, rest)
            return f"{au} {AU_NAMES.get(au, '')}: {what}"
        if c.endswith("_estimate_mean"):
            return c.replace("_estimate_mean", "").capitalize() + " (estimate), mean"
        if c.endswith("_like_mean"):
            return c[:-10].replace("_", " ").capitalize() + "-like pattern, mean (0-1)"
        if c.endswith("_like_top_pct"):
            return c[:-13].replace("_", " ").capitalize() + "-like pattern strongest (% of usable frames)"
        if c == "no_clear_pattern_pct":
            return "No clear pattern (% of usable frames)"
        if c.startswith("pyfeat_emotion_") and c.endswith("_mean"):
            return "Py-Feat emotion model: " + c[15:-5] + ", mean probability"
        if c == "pattern_set":
            return "Expression pattern set"
        return c

    @staticmethod
    def _measure_tip(c):
        if c.endswith("_estimate_mean"):
            return ("Expression estimate from AU combinations (EMFACS prototypes). An estimate of what the face "
                    "shows, not of what the person feels.")
        if "_like_" in c or c == "no_clear_pattern_pct" or c == "pattern_set":
            return ("How closely the face matches an AU combination (the pattern set in 'Expression patterns…', "
                    "on the person's own AU scale). A facial configuration, not a measure of what the person feels.")
        if c.startswith("pyfeat_emotion_"):
            return "Py-Feat's own emotion model (ResMaskNet), trained on photos of adults: a probability per frame."
        if c.endswith("active_pct"):
            return "Share of face-visible time the AU was above the activity threshold for this AU method."
        if "speed" in c:
            return "Movement measured in the person's own upper-arm lengths per second, so adults and infants compare."
        return c

    def open_results(self):
        d = QFileDialog.getExistingDirectory(self, "Open a results folder (…_facepose, or one of its runs)",
                                             self.prefs.value("last_dir", str(Path.home())))
        if not d:
            return
        d = Path(d)
        if d.name == "results" and d.parent.parent.name == "runs":
            d = d.parent                             # the results folder of a run
        if d.parent.name == "runs" and d.parent.parent.name.endswith("_facepose"):
            run, base = d.name, d.parent.parent      # a run folder (results layout)
        elif (d / "runs").is_dir() and not (d / "summary.json").exists():
            base = d                                 # a video's results folder (results layout): newest run
            from .batch import list_runs
            runs = list_runs(base)
            if not runs:
                QMessageBox.warning(self, APP_NAME, "This folder has no finished runs yet.")
                return
            run = runs[0][0]
            d = runs[0][1].parent
        elif d.name == "earlier_results" and d.parent.name.endswith("_facepose"):
            run, base = LEGACY_RUN, d.parent         # earlier results, moved into earlier_results
        elif d.parent.name == "earlier_results" and d.parent.parent.name.endswith("_facepose"):
            run, base = "earlier/" + d.name, d.parent.parent
        elif not d.name.endswith("_facepose") and d.parent.name.endswith("_facepose"):
            run, base = "earlier/" + d.name, d.parent    # one folder per run, before the results layout
        else:
            run, base = LEGACY_RUN, d
        try:
            s = json.loads((d / "summary.json").read_text())
        except Exception:
            QMessageBox.warning(self, APP_NAME, "This folder has no summary.json; choose a …_facepose folder "
                                                "or one of its runs.")
            return
        video = base.parent / s["video"]
        if not video.exists():
            path, _ = QFileDialog.getOpenFileName(self, f"Where is {s['video']}?", str(base.parent))
            if not path:
                return
            video = Path(path)
        self.add_paths([video])
        it = next((x for x in self.items if x.path.resolve() == video.resolve()), None)
        if it is not None and (base == it.base_dir):
            it.run = run
            if it.has_results():
                it.status, it.summary = "done", None
            self.select(self.items.index(it))

    def open_folder(self):
        it = self.current()
        if it and it.out_dir.exists():
            d = results_dir(it.out_dir)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(d if d.exists() else it.out_dir)))

    def open_guide(self):
        it = self.current()
        g = it.out_dir / "results_guide.html" if it else None
        if g and g.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(g)))
        else:
            QMessageBox.information(self, APP_NAME, "Run an analysis first; the guide is written into its "
                                                    "results folder.")

    def open_batch_summary(self):
        p = getattr(self, "_batch_summary", None)
        if p and Path(p).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def export_video(self):
        it = self.current()
        if not self.results or it is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export overlay video",
                                              str(it.out_dir / f"{it.path.stem}_overlay.mp4"), "MP4 (*.mp4)")
        if not path:
            return
        self._export_path = path
        self._exporting = True
        self.export_btn.setEnabled(False)
        self.res_export.setEnabled(False)
        self.export_btn.setText("Exporting… 0%")
        self.export_bar.setValue(0)
        self.export_bar.show()
        self.kv["Status"].setText(f"Exporting {Path(path).name}… do not open it until it says saved.")
        applog.event("Overlay export started: %s", path)
        job = start_job(self, Job(export_overlay, it.path, self.results, path, progress=None, show=dict(self.show_opts)))
        job.progress.connect(self._export_progress)
        job.finished.connect(self._export_done)
        job.failed.connect(self._export_failed)

    def _export_progress(self, f, m):
        pct = int(round(100 * max(0.0, min(1.0, f))))
        self.progress.setValue(int(1000 * f))
        self.export_bar.setValue(pct)
        self.export_btn.setText(f"Exporting… {pct}%")
        self.kv["Status"].setText(f"Exporting overlay video… {pct}%")

    def _export_end(self):
        self._exporting = False
        self.export_bar.hide()
        self.export_btn.setText("Export video")
        self._refresh_all()

    def _export_done(self, _):
        self._export_end()
        name = Path(self._export_path).name
        self.kv["Status"].setText(f"Saved {name}")
        applog.event("Overlay export saved: %s", self._export_path)
        box = QMessageBox(QMessageBox.Information, APP_NAME, f"The overlay video is ready:\n{name}", parent=self)
        open_btn = box.addButton("Open folder", QMessageBox.ActionRole)
        box.addButton("OK", QMessageBox.AcceptRole)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._export_path).parent)))

    def _export_failed(self, msg):
        self._export_end()
        QMessageBox.warning(self, APP_NAME, f"The overlay video could not be exported: {msg}")

    # =========================================================== playback
    def _plot_rows(self):
        method_key, modules, _ = self._plot_ctx
        opts = {o[0]: o for o in plot_options(self.results, method_key, modules)}
        saved = [k for k in str(self.prefs.value(f"plots_{method_key}", "")).split(",") if k]
        if saved == ["none"]:                         # the user cleared every plot on purpose
            return [], opts
        keys = [k for k in saved if k in opts] or [k for k in default_plots(method_key, modules) if k in opts]
        return keys, opts

    def _replot(self):
        if self.results is None:
            return
        keys, opts = self._plot_rows()
        rows = [(opts[k][3], opts[k][4], opts[k][2]) for k in keys[:MAX_PLOTS]]
        self.plots.plot(self.results, self._plot_ctx[2], rows)
        if self.info:
            self.plots.set_time(self.frame_idx / self.info["fps"])

    def choose_plots(self):
        if self.results is None:
            QMessageBox.information(self, APP_NAME, "Open or run an analysis first; the plots come from its results.")
            return
        keys, opts = self._plot_rows()
        method_key, modules, _ = self._plot_ctx
        dlg = PlotChooser(self, list(opts.values()), keys)
        dlg.set_defaults([k for k in default_plots(method_key, modules) if k in opts])
        if dlg.exec() == QDialog.Accepted:
            chosen = dlg.chosen()
            self.prefs.setValue(f"plots_{method_key}", ",".join(chosen) if chosen else "none")
            self._replot()

    def _plot_seek(self, t):
        if self.info:
            self.seek(int(t * self.info["fps"]))

    def seek(self, frame):
        if self.cap is None:
            return
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self._show(frame)

    def _show(self, frame):
        if self.cap is None or (self.busy() and self.cur == self.running):
            return
        img = self._read(frame)
        if img is None:
            return
        self.frame_idx = frame
        if self.results is not None:
            img = self.results.draw(img, frame, show=self.show_opts)
        self.view.show_frame(img)
        fps = self.info["fps"] if self.info else 30.0
        t = frame / fps
        self.time_lbl.setText(f"{fmt_duration(t)} / {fmt_duration(self.slider.maximum() / fps)}")
        if self.results is not None:
            self.plots.set_time(t)

    def toggle_play(self):
        if self.cap is None or self.busy() or self.results is None:
            return
        if self.timer.isActive():
            self.stop_playback()
        else:
            self.timer.start(int(1000 / self.info["fps"] * 2))
            self.play_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))

    def stop_playback(self):
        self.timer.stop()
        self.play_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))

    def _tick(self):
        nxt = self.frame_idx + 2
        if nxt > self.slider.maximum():
            self.stop_playback()
            return
        self.seek(nxt)

    # =========================================================== live camera
    def _live_frame(self, img):
        self.live.view.show_frame(img)

    def _live_status(self, text):
        if text.startswith("Sound"):
            QMessageBox.warning(self, APP_NAME, text)
        elif not self.live.analyse_btn.isVisible() or self.live.rec_started:
            self.live.info.setText(text)

    def _live_saved(self, info):
        self.live.last_saved = info["video"]
        rep, drop = info.get("frames_repeated", 0), info.get("frames_dropped", 0)
        self.live.info.setText(f"Saved <b>{Path(info['video']).name}</b> ({fmt_duration(info.get('duration_s'))}"
                               f"{', with sound' if info.get('sound') else ''}) in {Path(info['video']).parent}. "
                               f"Timestamps for syncing: <code>…_timestamps.csv</code>. "
                               f"{rep} frames repeated, {drop} dropped to keep a steady frame rate.")
        self.live.analyse_btn.setVisible(True)
        self.live.saved_folder_btn.setVisible(True)
        self.live.view.set_badge("LIVE · preview only")

    def _live_ended(self, _):
        self.live.ended()

    def _live_failed(self, msg):
        self.live.ended()
        self.live.view.clear_frame("The camera stopped.")
        QMessageBox.warning(self, APP_NAME, "Live camera: " + msg)

    def about(self):
        QMessageBox.information(self, APP_NAME,
                                f"{APP_NAME} {__version__}\n\nFree, offline analysis of face and body behaviour "
                                "for two people in a video.\nPose and face: MediaPipe (Apache-2.0). "
                                "Optional AU methods: OpenFace 2.0, Py-Feat.\n"
                                "Identity: per-person windows checked against size and clothing profiles.")

    def reset_settings(self):
        """Forget the study choices (method, body model, rate, filters, ...) and restart with the defaults.
        Kept: OpenFace location, recordings folder, last folder, measured Py-Feat speed, own pattern sets."""
        if self.busy() or self.batch_job or self.live.running():
            QMessageBox.information(self, APP_NAME, "Please wait until the analysis or the camera has stopped.")
            return
        box = QMessageBox(QMessageBox.Question, APP_NAME,
                          "Reset all settings to their defaults and restart the app?\n\nReset: face method, body "
                          "model, frames per second, Face/Body switches, preprocessing settings, crop mode, pattern set, "
                          "display switches, chosen plots, record sound, one video / batch.\nKept: OpenFace location, "
                          "recordings "
                          "folder, your own pattern sets and the measured Py-Feat speed.", parent=self)
        yes = box.addButton("Reset and restart", QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is not yes:
            return
        for k in self.prefs.allKeys():
            if k in SESSION_KEYS or k in STUDY_KEYS or k.startswith(("module_", "show_", "plots_")):
                self.prefs.remove(k)
        self.prefs.sync()
        from PySide6.QtCore import QProcess
        flags = (["-E"] if sys.flags.ignore_environment else []) + (["-s"] if sys.flags.no_user_site else [])
        QProcess.startDetached(sys.executable, flags + sys.argv)     # restart the same way (installed: -E -s)
        self.close()

    def closeEvent(self, e):
        self.live.stop()
        for job in (self.batch_job, self.scan_job):
            if job:
                job.stop()
        for thread, _ in self._threads:
            thread.quit()
            thread.wait(20000)          # let a running analysis finish its current frame and stop
        super().closeEvent(e)


# ------------------------------------------------- one window per copy of the app
def instance_name(root):
    """A name that is the same for every start of this copy (this folder), and different for other copies."""
    import hashlib
    return "FaceBodyStudio-" + hashlib.sha1(str(Path(root).resolve()).lower().encode("utf-8")).hexdigest()[:16]


def hand_over_to_open_window(name, paths):
    """If this copy is already open, ask it to come to the front (and to add any videos given), then return True."""
    from PySide6.QtNetwork import QLocalSocket
    sock = QLocalSocket()
    sock.connectToServer(name)
    if not sock.waitForConnected(700):
        return False
    sock.write(("show\n" + "\n".join(str(p) for p in paths)).encode("utf-8"))
    sock.flush()
    sock.waitForBytesWritten(1000)
    sock.disconnectFromServer()
    return True


def bring_to_front(win):
    if win.isMinimized():
        win.showNormal()
    win.show()
    win.raise_()
    win.activateWindow()
    QApplication.alert(win, 0)               # Windows may refuse the front: then the taskbar button blinks


def listen_for_second_starts(name, win):
    """Wait for later starts of this copy; each one brings this window forward instead of opening another."""
    from PySide6.QtNetwork import QLocalServer
    QLocalServer.removeServer(name)          # a name left behind by a crash must not block this start
    srv = QLocalServer(win)
    srv.setSocketOptions(QLocalServer.UserAccessOption)
    if not srv.listen(name):
        applog.error("Could not watch for second starts: %s", srv.errorString())
        return None

    def arrived():
        while srv.hasPendingConnections():
            c = srv.nextPendingConnection()
            c.waitForReadyRead(500)
            lines = bytes(c.readAll()).decode("utf-8", "replace").splitlines()
            c.disconnectFromServer()
            paths = [Path(x) for x in lines[1:] if x.strip() and Path(x).exists()]
            applog.event("A second start of the app brought this window forward%s",
                         f" and added {len(paths)} video(s)" if paths else "")
            bring_to_front(win)
            if paths:
                win.add_paths(paths)
    srv.newConnection.connect(arrived)
    return srv


def main():
    root = Path(__file__).resolve().parents[2]
    models = Path(os.environ.get("FACEPOSE_MODELS", root / "models"))
    try:
        applog.setup(root, __version__)
    except Exception:
        traceback.print_exc()                 # the app must start even if the log cannot be written
    if sys.platform == "win32":                # own taskbar icon instead of Python's
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FaceBodyStudio.App")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    if APP_ICON.exists():
        app.setWindowIcon(QIcon(str(APP_ICON)))
    name = instance_name(root)
    args = [a for a in sys.argv[1:] if Path(a).exists()]
    if hand_over_to_open_window(name, args):      # already open: bring that window forward, do not open another
        applog.event("Second start: this copy is already open, so its window was brought forward instead")
        sys.exit(0)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = MainWindow(models)
    w._single = listen_for_second_starts(name, w)
    w.show()
    if args:
        w.add_paths(args)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
