r"""
layout.py — where every file of a video's results lives. One table (ROUTES) decides it, so the rest of the
app keeps asking for files by their working name (out_dir / "au_Mother.csv") and this module puts them in the
right place. index.json, written from the same folders, tells researchers
where each person's results are.

<video>_facepose\
    index.json                  map of everything: tracking folders, runs, each person's result files
    video_info.json             frame rate, length, size (once per video)
    tracking\<key>\             who is who, face and body positions, face crops; shared by runs
    runs\<run>\
        run_settings.json, summary.json, au_info.json, quality_summary.json
        results\                what researchers open (summary, face AUs, expressions, quality, README)
        work\                   the method's own working files

Older results (all files in one folder) are read as before: their folder is passed as a plain Path, and
nothing here changes for them.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

TRACKING, RUNS, RESULTS, WORK = "tracking", "runs", "results", "work"
INDEX, VIDEO_INFO = "index.json", "video_info.json"

# working name -> (area, published name). Areas: "track" (shared tracking folder), "track_or_run" (written
# in the tracking folder while tracking; a run's own copy, if it makes one, is read first), "pose" (body
# points: see RunDir.route), "results", "root", "work". {l} = person.
ROUTES = [
    (r"crops_(?P<l>.+)\.csv", "track", "crops_{l}.csv"),
    (r"crop_review\.json", "track", "crop_review.json"),
    (r"flagged_frames\.csv", "track", "flagged_frames.csv"),
    (r"pose_(?P<l>.+)_mediapipe\.csv", "track", "body_tracking_{l}.csv"),
    (r"face_(?P<l>.+)_tracking\.csv", "track", "face_{l}.csv"),
    (r"face_(?P<l>.+)\.csv", "track_or_run", "face_{l}.csv"),
    (r"facemesh_(?P<l>.+)\.npz", "track_or_run", "facemesh_{l}.npz"),
    (r"pose_(?P<m>openpose|vitpose)_raw\.csv", "work", "body_{m}_raw.csv"),     # the model's own output: this run
    (r"pose_(?P<l>.+)_(?P<m>openpose|vitpose)\.csv", "work", "body_{m}_{l}.csv"),
    (r"pose_(?P<l>.+)\.csv", "pose", "body_points_{l}.csv"),
    (r"summary\.csv", "results", "summary.csv"),
    (r"au_(?P<l>.+)\.csv", "results", "face_aus_{l}.csv"),
    (r"expressions_(?P<l>.+)\.csv", "results", "face_expressions_{l}.csv"),
    (r"patterns_(?P<l>.+)\.csv", "results", "face_patterns_{l}.csv"),
    (r"quality_(?P<l>.+)\.csv", "results", "quality_{l}.csv"),
    (r"head_pose_(?P<l>.+)\.csv", "results", "head_pose_{l}.csv"),
    (r"body_movement_(?P<l>.+)\.csv", "results", "body_movement_{l}.csv"),
    (r"hands_(?P<l>.+)\.csv", "results", "hand_points_{l}.csv"),
    (r"results_guide\.html", "results", "README_results.html"),
    (r".+_overlay\.mp4", "results", None),
    (r"(au_info|quality_summary|run_settings|pattern_rules)\.json", "root", None),
]
_ROUTES = [(re.compile(p + r"\Z"), a, n) for p, a, n in ROUTES]


class RunDir:
    """The folder of one run in the new layout. 'out_dir / name' gives the real path of a working name.
    mode "track" while the people are being tracked (tracking files go to the shared tracking folder),
    "run" otherwise. body_on: body points are a result (results\\) or only a working file (work\\)."""

    def __init__(self, root, tracking=None, body_on=True, mode="run"):
        self.root = Path(root)
        self.tracking = Path(tracking) if tracking else None
        self.body_on, self.mode = bool(body_on), mode

    # --- path behaviour
    def __truediv__(self, name):
        return self.route(str(name))

    def __fspath__(self):
        return str(self.root)

    def __str__(self):
        return str(self.root)

    def __repr__(self):
        return f"RunDir({self.root!s}, tracking={self.tracking!s}, mode={self.mode})"

    def __eq__(self, other):
        return isinstance(other, RunDir) and self.root == other.root

    def __hash__(self):
        return hash(self.root)

    def __getattr__(self, name):                  # exists(), mkdir(), name, parent, relative_to(), ...
        return getattr(self.root, name)

    @property
    def results(self):
        return self.root / RESULTS

    @property
    def work(self):
        return self.root / WORK

    # --- routing
    def _area_dir(self, area):
        if area == "results":
            return self.results
        if area == "work":
            return self.work
        if area == "track":
            return self.tracking or self.work
        return self.root

    def route(self, name, write=False):
        """Real path for a working name. write=True: where a run writes its own version."""
        first, _, rest = name.replace("\\", "/").partition("/")
        if first == "summary.json":
            if self.mode == "track" and self.tracking is not None:
                return self.tracking / "tracking_summary.json"
            return self.root / "summary.json"
        for rx, area, pub in _ROUTES:
            m = rx.match(first)
            if not m:
                continue
            fname = pub.format(**m.groupdict()) if pub else first
            if area == "track_or_run":
                own = self.work / fname
                if self.mode == "track" and self.tracking is not None and not write:
                    path = self.tracking / fname
                elif write or own.exists() or self.tracking is None:
                    path = own
                else:
                    path = self.tracking / fname
            elif area == "pose":
                own = (self.results if self.body_on else self.work) / fname
                track = (self.tracking / ("body_tracking_" + m.group("l") + ".csv")) if self.tracking else own
                if self.mode == "track" and not write:
                    path = track
                elif write or own.exists():
                    path = own
                else:
                    path = track
            else:
                path = self._area_dir(area) / fname
            break
        else:
            path = self.work / first                 # anything else is a working file of the run
        if rest:
            path = path / rest
        if (write or not path.parent.exists()) and self.root.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        return path


def as_dir(d):
    """A results folder as given (RunDir) or as a Path (older layouts)."""
    return d if isinstance(d, RunDir) else Path(d)


def wpath(d, name):
    """Where a run writes its own version of a file (for files that also exist in the tracking folder)."""
    return d.route(name, write=True) if isinstance(d, RunDir) else Path(d) / name


def results_dir(d):
    """The folder researchers should open."""
    return d.results if isinstance(d, RunDir) else Path(d)


# ----------------------------------------------------------------------------------- folders and index
def tracking_key(rate_label, track_model_short, n_people, max_seconds=None):
    key = f"{rate_label}_{track_model_short}_{int(n_people)}{'person' if int(n_people) == 1 else 'people'}"
    return key + (f"_first{int(max_seconds)}s" if max_seconds else "")


def tracking_folders(base_dir, key):
    """Existing tracking folders for a key (key, key_2, key_3, ...), oldest first."""
    t = Path(base_dir) / TRACKING
    if not t.is_dir():
        return []
    rx = re.compile(re.escape(key) + r"(_\d+)?\Z")
    return sorted((d for d in t.iterdir() if d.is_dir() and rx.match(d.name)),
                  key=lambda d: (len(d.name), d.name))


def new_tracking_folder(base_dir, key):
    """A fresh tracking folder name for a key that never overwrites one used by earlier runs."""
    t = Path(base_dir) / TRACKING
    name, i = key, 2
    while (t / name).exists():
        name, i = f"{key}_{i}", i + 1
    return t / name


def tracking_info(folder):
    """tracking_summary.json of a tracking folder, or None when tracking did not finish."""
    try:
        s = json.loads((Path(folder) / "tracking_summary.json").read_text())
    except (OSError, ValueError):
        return None
    if s.get("stopped_early"):
        return None
    return s


def write_index(base_dir, video_name=None):
    """index.json: every tracking folder and run, with each person's files by role. Rebuilt from the
    folders, so it is always true to what is on disk."""
    base = Path(base_dir)
    idx = {"video": video_name, "layout": "face_pose results layout 1", "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "tracking": {}, "runs": {}}
    for d in sorted((base / TRACKING).glob("*")) if (base / TRACKING).is_dir() else []:
        info = tracking_info(d) or {}
        idx["tracking"][d.name] = {"folder": f"{TRACKING}/{d.name}", "people": info.get("labels"),
                                   "frames_per_second_analysed": info.get("analysed_per_second"),
                                   "files": sorted(p.name for p in d.iterdir() if p.is_file())}
    for d in sorted((base / RUNS).glob("*")) if (base / RUNS).is_dir() else []:
        if not (d / "summary.json").exists():
            continue
        try:
            s = json.loads((d / "summary.json").read_text())
            rs = json.loads((d / "run_settings.json").read_text()) if (d / "run_settings.json").exists() else {}
        except ValueError:
            continue
        res = d / RESULTS
        people = {}
        for lab in s.get("labels", []):
            files = {}
            for role, pat in (("face_aus", "face_aus_{l}.csv"), ("face_patterns", "face_patterns_{l}.csv"),
                              ("head_pose", "head_pose_{l}.csv"), ("quality", "quality_{l}.csv"),
                              ("body_points", "body_points_{l}.csv"), ("body_movement", "body_movement_{l}.csv"),
                              ("hand_points", "hand_points_{l}.csv")):
                f = res / pat.format(l=lab)
                if f.exists():
                    files[role] = f"{RUNS}/{d.name}/{RESULTS}/{f.name}"
            people[lab] = files
        idx["runs"][d.name] = {
            "folder": f"{RUNS}/{d.name}", "stage": s.get("stage"), "stopped_early": bool(s.get("stopped_early")),
            "tracking": rs.get("tracking"), "face_method": (s.get("au_method") or {}).get("method"),
            "body_model": s.get("body_model"), "modules": s.get("modules"),
            "frames_per_second_analysed": s.get("analysed_per_second"),
            "summary": f"{RUNS}/{d.name}/{RESULTS}/summary.csv" if (res / "summary.csv").exists() else None,
            "readme": f"{RUNS}/{d.name}/{RESULTS}/README_results.html" if (res / "README_results.html").exists() else None,
            "people": people, "time_columns": ["frame", "time_s"],
        }
    tmp = base / (INDEX + ".tmp")
    tmp.write_text(json.dumps(idx, indent=2), encoding="utf-8")
    os.replace(tmp, base / INDEX)
    return idx
