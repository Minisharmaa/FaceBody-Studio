"""
batch.py — helpers for analysing many videos in a row (no interface code here).

    VideoItem              one video in the list: path, people found, names swapped or not, status
    flag_name_checks()     marks videos whose left/right sizes disagree with the rest of the batch
    labelled_frame()       the first two-person frame with each person's name drawn on it
    write_batch_summary()  joins every video's summary.csv into one table
    run_name()             folder name for one run, from its settings (e.g. openface_balanced_10fps)
    list_runs()            the runs saved for a video, newest first
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .engine import body_size

RESULTS_SUFFIX = "_facepose"
RUN_SETTINGS = "run_settings.json"
RUNS_DIR, TRACKING_DIR = "runs", "tracking"
EARLIER_DIR = "earlier_results"     # results made before the results layout, moved here to keep things tidy
NEW_LAYOUT_NAMES = {RUNS_DIR, TRACKING_DIR, EARLIER_DIR, "index.json", "video_info.json"}
LEGACY_RUN = ""                     # results saved straight in <video>_facepose (before run folders)

BODY_SHORT = {"pose_landmarker_full.task": "balanced", "pose_landmarker_heavy.task": "accurate",
              "pose_landmarker_lite.task": "fast", "openpose": "openpose", "vitpose": "vitpose",
              "mediapipe_hands": "balanced-hands"}


def effective_seconds(max_seconds, video_seconds=None):
    """The 'first N seconds' limit that really applies: None (whole video) when the clip is not longer than N."""
    if not max_seconds:
        return None
    if video_seconds and float(max_seconds) >= float(video_seconds) - 0.05:
        return None
    return max_seconds


def run_name(settings, video_fps=None, video_seconds=None):
    """Folder name for one run, made from the settings that change the numbers.
    Same settings give the same name, so running them again replaces that run only.
    The rate is what was really analysed: 'allframes' when the chosen rate is at or above the
    video's own frame rate (e.g. 30 per second chosen for a 25 fps video); likewise no 'firstNs' when the
    clip is not longer than N seconds (the whole video is analysed)."""
    ex = settings.extra
    mods = ex.get("modules") or {}
    parts = []
    if mods.get("face", True):
        face = settings.au_method or "mediapipe"
        if face == "pyfeat":
            r = float(ex.get("pyfeat_fps", 5.0))
            face += "-allframes" if r <= 0 else f"-{r:g}faces"
        parts.append(face)
    else:
        parts.append("noface")
    if mods.get("body", True):
        parts.append(BODY_SHORT.get(ex.get("body_choice") or "", ex.get("body_points", "mediapipe")))
    else:
        parts.append("nobody")
    parts.append("allframes" if video_fps and float(settings.rate) >= float(video_fps) - 0.01
                 else f"{float(settings.rate):g}fps")
    if int(ex.get("n_people", 2)) == 1:
        parts.append("1person")
    secs = effective_seconds(settings.max_seconds, video_seconds)
    if secs:
        parts.append(f"first{int(secs)}s")
    return "_".join(parts)


EARLIER = "earlier/"                # runs saved one folder per run, before the results layout (31 Oct - 1 Nov 2026)


def list_runs(base_dir):
    """Runs saved for one video, newest first: [(run name, summary.json path)].
    New layout: <video>_facepose/runs/<name>. Earlier layouts are listed too: '<video>_facepose' itself
    (LEGACY_RUN) and '<video>_facepose/<name>' (EARLIER + name)."""
    base_dir = Path(base_dir)
    out = []
    if base_dir.is_dir():
        runs = base_dir / RUNS_DIR
        if runs.is_dir():
            for d in runs.iterdir():
                if d.is_dir() and (d / "summary.json").exists():
                    out.append((d.name, d / "summary.json"))
        for parent in (base_dir, base_dir / EARLIER_DIR):
            if not parent.is_dir():
                continue
            for d in parent.iterdir():
                if d.is_dir() and d.name not in NEW_LAYOUT_NAMES and (d / "summary.json").exists():
                    out.append((EARLIER + d.name, d / "summary.json"))
            if (parent / "summary.json").exists():
                out.append((LEGACY_RUN, parent / "summary.json"))
    out.sort(key=lambda r: r[1].stat().st_mtime, reverse=True)
    return out


def run_label(name):
    """How a run is shown in the app."""
    if name == LEGACY_RUN:
        return "Earlier run (before runs had their own folders)"
    if name.startswith(EARLIER):
        return "Earlier run · " + name[len(EARLIER):].replace("_", " · ")
    return name.replace("_", " · ")


@dataclass
class VideoItem:
    path: Path
    info: dict | None = None
    people: dict | None = None         # find_people() result; None until scanned or when nobody was found
    scanned: bool = False
    swapped: bool = False              # True: the first name belongs to the right-hand person
    include: bool = True               # part of the next batch run
    status: str = "new"                # new, finding, ready, check, queued, running, done, failed, stopped, no_people
    note: str = ""                     # shown as a tooltip (reason for "check names", error message, ...)
    progress: float = 0.0
    started: float | None = None
    summary: dict | None = None
    extra: dict = field(default_factory=dict)
    run: str | None = None             # the run shown and written; None = not chosen yet (the newest is used)

    @property
    def name(self):
        return self.path.name

    @property
    def base_dir(self):
        """<video>_facepose: holds one subfolder per run."""
        return self.path.parent / f"{self.path.stem}{RESULTS_SUFFIX}"

    @property
    def out_dir(self):
        """The folder of the current run: a RunDir (results layout) or a Path (earlier layouts)."""
        if self.run is None:
            runs = list_runs(self.base_dir)
            if not runs:
                return self.base_dir
            self.run = runs[0][0]
        if not self.run or self.run.startswith(EARLIER):
            return self._earlier_dir(self.run)
        from .layout import RunDir
        root = self.base_dir / RUNS_DIR / self.run
        tracking, body_on = None, True
        try:
            import json
            rs = json.loads((root / RUN_SETTINGS).read_text())
            tracking = (self.base_dir / TRACKING_DIR / rs["tracking"]) if rs.get("tracking") else None
            body_on = (rs.get("modules") or {}).get("body", True)
        except (OSError, ValueError, KeyError):
            pass
        return RunDir(root, tracking=tracking, body_on=body_on)

    def _earlier_dir(self, name):
        """Folder of a run made before the results layout: in earlier_results once moved there."""
        sub = name[len(EARLIER):] if name else ""
        moved = self.base_dir / EARLIER_DIR / sub
        if (moved / "summary.json").exists():
            return moved
        return self.base_dir / sub if sub else self.base_dir

    def runs(self):
        return list_runs(self.base_dir)

    def has_run(self, name):
        """True when a finished run with exactly this name exists (results layout)."""
        if not name or name.startswith(EARLIER):
            f = self._earlier_dir(name) / "summary.json"
        else:
            f = self.base_dir / RUNS_DIR / name / "summary.json"
        try:
            import json
            return f.exists() and json.loads(f.read_text()).get("stage", "done") == "done"
        except Exception:
            return False

    def labels(self, names):
        """Names in left-to-right order for this video."""
        return list(reversed(names)) if self.swapped else list(names)

    def has_results(self):
        """Finished results (all stages). A video only tracked, waiting for crop review, is not counted."""
        f = self.out_dir / "summary.json"
        if not f.exists():
            return False
        try:
            import json
            return json.loads(f.read_text()).get("stage", "done") == "done"
        except Exception:
            return False

    def waiting_for_review(self):
        f = self.out_dir / "summary.json"
        try:
            import json
            return f.exists() and json.loads(f.read_text()).get("stage") == "tracked"
        except Exception:
            return False

    def note_progress(self, f):
        """Remember (time, progress) so time left follows the current speed, not the average since start."""
        self.progress = f
        hist = self.extra.setdefault("_hist", [])
        if hist and f < hist[-1][1] - 1e-9:      # a new run restarted at 0
            hist.clear()
        hist.append((time.time(), f))
        cut = time.time() - 120
        while len(hist) > 2 and hist[0][0] < cut:
            hist.pop(0)

    def time_left(self):
        """Seconds left, from the speed over the last two minutes (falls back to the whole run)."""
        if self.started is None or self.progress < 0.03:
            return None
        hist = self.extra.get("_hist") or []
        if len(hist) >= 2 and hist[-1][0] - hist[0][0] >= 20 and hist[-1][1] > hist[0][1]:
            rate = (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0])
            return (1 - self.progress) / rate
        spent = time.time() - self.started
        return spent / self.progress * (1 - self.progress)


def person_sizes(people):
    """Upper-arm length (pixels) of the left and right person, or None where not measurable."""
    return [body_size(p["kps"]) for p in people["people"]]


ADULT_WORDS = {"mother", "mom", "mum", "mommy", "mummy", "mama", "father", "dad", "daddy", "papa", "parent",
               "caregiver", "carer", "adult", "grandmother", "grandfather", "grandma", "grandpa"}
CHILD_WORDS = {"infant", "baby", "child", "toddler", "kid", "son", "daughter", "newborn"}
SIZE_CLEAR = 1.25          # the larger body must be at least this much larger to name people by size


def adult_child(names):
    """For an adult-child name pair (Mother / Infant, Child / Parent ...): the index of the adult name, else None."""
    if len(names) != 2:
        return None
    w = [set(re.findall(r"[a-z]+", str(n).lower())) for n in names]
    adult = [bool(x & ADULT_WORDS) for x in w]
    child = [bool(x & CHILD_WORDS) for x in w]
    for i in (0, 1):
        if adult[i] and child[1 - i] and not child[i] and not adult[1 - i]:
            return i
    return None


def flag_name_checks(items, names=None, similar=0.12):
    """Names are given by position (left, right). For an adult-child pair the larger body gets the adult name
    when the size difference is clear (SIZE_CLEAR), else the video is marked 'check names'. For other names,
    flag videos where position is risky: the two people are about the same size, or the bigger person sits on
    the other side than in most videos of the batch. An earlier run's names and the user's own swap always win."""
    ad = adult_child(names) if names else None
    order = {}
    for it in items:
        if it.people is None:
            continue
        sizes = person_sizes(it.people)
        if len(sizes) != 2:                       # one person: nothing to mix up
            continue
        a, b = sizes
        if a and b:
            order[id(it)] = (a, b)
    left_bigger = sum(1 for a, b in order.values() if a > b)
    majority_left = left_bigger >= len(order) - left_bigger
    for it in items:
        if it.status not in ("ready", "check"):
            continue
        it.status, it.note = "ready", ""
        if it.extra.pop("names_by_size", False):     # an earlier size guess (names may have changed since)
            it.swapped = False
        if it.extra.get("names_from_run"):          # who is who already settled in an earlier run
            it.note = "Names as in the earlier run (" + it.extra["names_from_run"] + ")."
            continue
        if it.extra.get("swapped_by_user") is not None:
            it.note = "Names checked by you."
            continue
        if id(it) not in order:
            continue
        a, b = order[id(it)]
        if ad is not None:                           # adult-child pair: name by body size
            bigger = 0 if a > b else 1               # 0 = left person
            if max(a, b) / min(a, b) >= SIZE_CLEAR:
                it.swapped = bigger != ad
                it.extra["names_by_size"] = True
                it.note = f"Named by body size: the larger person is {names[ad]}."
            else:
                it.status = "check"
                it.note = f"The two people are close in size, so check which one is {names[ad]}."
            continue
        if abs(a - b) / max(a, b) < similar:
            it.status, it.note = "check", "The two people look about the same size, so check the names."
        elif len(order) >= 3 and (a > b) != majority_left:
            side = "left" if a > b else "right"
            it.status = "check"
            it.note = (f"Here the larger person is on the {side}, unlike most videos in this batch. "
                       "Check the names, and swap them if needed.")


def labelled_frame(item: VideoItem, names, colours_bgr, width=None):
    """The labelling frame with a coloured box and name for each person."""
    if item.people is None:
        return None
    img = item.people["image"].copy()
    labels = item.labels(names)
    for i, p in enumerate(item.people["people"][:len(labels)]):    # never more boxes than names
        x0, y0, x1, y1 = (int(v) for v in p["bbox"])
        col = colours_bgr.get(labels[i], (200, 200, 200))
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 3)
        fs = max(0.4, min(0.8, img.shape[1] / 800))       # text size follows the video size
        for c, th in (((0, 0, 0), 4), (col, 2)):
            cv2.putText(img, labels[i], (x0 + 5, y0 + int(32 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, c, th, cv2.LINE_AA)
    if width and img.shape[1] != width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def write_batch_summary(items, out_path):
    """One table with every analysed person in every video (rows from each summary.csv)."""
    frames = []
    for it in items:
        f = it.out_dir / "summary.csv"
        if it.status == "done" and f.exists():
            t = pd.read_csv(f)
            if "run" not in t.columns:
                t.insert(1 if len(t.columns) else 0, "run", it.run or "earlier")
            frames.append(t)
    if not frames:
        return None
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(out_path, index=False)
    return out_path


def first_frame(path, width=None):
    cap = cv2.VideoCapture(str(path))
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    if width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def fmt_duration(seconds):
    if seconds is None or not np.isfinite(seconds):
        return "–"
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
