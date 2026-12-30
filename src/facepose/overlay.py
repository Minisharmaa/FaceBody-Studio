"""overlay.py — draw results on video frames (MediaPipe's official 33-point skeleton).

draw_people() is the shared drawing core; it is used live during analysis
(preview) and afterwards from the saved CSVs (Results.draw, export_overlay).
"""
from __future__ import annotations

from pathlib import Path

from .layout import as_dir, wpath

import cv2
import numpy as np
import pandas as pd

POSE_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12),
                    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18),
                    (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27),
                    (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)]
COLOURS_BGR = [(40, 140, 255), (80, 200, 80)]     # person 1 orange, person 2 green
SOLID, FAINT = 0.5, 0.2


def _face_connections():
    """MediaPipe's face-mesh connection sets (mesh, outline, lips, eyes, brows, irises)."""
    try:
        from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
        pairs = lambda name: [(c.start, c.end) for c in getattr(C, name)]
        return {"mesh": pairs("FACE_LANDMARKS_TESSELATION"), "oval": pairs("FACE_LANDMARKS_FACE_OVAL"),
                "lips": pairs("FACE_LANDMARKS_LIPS"), "r_eye": pairs("FACE_LANDMARKS_RIGHT_EYE"),
                "r_brow": pairs("FACE_LANDMARKS_RIGHT_EYEBROW"), "l_eye": pairs("FACE_LANDMARKS_LEFT_EYE"),
                "l_brow": pairs("FACE_LANDMARKS_LEFT_EYEBROW"), "r_iris": pairs("FACE_LANDMARKS_RIGHT_IRIS"),
                "l_iris": pairs("FACE_LANDMARKS_LEFT_IRIS")}
    except Exception:
        return {}


FACE = _face_connections()
# MediaPipe's default drawing colours (BGR): grey mesh, light outline/lips, red right eye, green left eye
FACE_STYLE = [("mesh", (192, 192, 192), 1), ("oval", (224, 224, 224), 2), ("lips", (224, 224, 224), 2),
              ("r_eye", (48, 48, 255), 2), ("r_brow", (48, 48, 255), 2), ("r_iris", (48, 48, 255), 2),
              ("l_eye", (48, 255, 48), 2), ("l_brow", (48, 255, 48), 2), ("l_iris", (48, 255, 48), 2)]
DEFAULT_SHOW = {"mesh": True, "skeleton": True, "names": True, "au": False}


def draw_face_mesh(img, pts, mesh=True):
    """Draw 478 face points as MediaPipe does: grey triangle mesh plus coloured contours."""
    if pts is None or not len(FACE):
        return
    p = np.asarray(pts, dtype=np.float32)
    if p.shape[0] < 478 or np.isnan(p[:, :2]).any():
        return
    xy = np.round(p[:, :2]).astype(np.int32)
    small = np.ptp(xy[:, 0]) < 140             # small faces: thinner contours, lighter mesh
    for name, col, th in FACE_STYLE:
        if name == "mesh":
            if not mesh:
                continue
            lines = [np.array([xy[a], xy[b]]) for a, b in FACE[name]]
            if small:                           # half-transparent so the face stays visible
                x0, y0 = xy.min(0) - 2
                x1, y1 = xy.max(0) + 3
                x0, y0 = max(x0, 0), max(y0, 0)
                roi = img[y0:y1, x0:x1]
                if roi.size:
                    over = roi.copy()
                    cv2.polylines(over, [l - [x0, y0] for l in lines], False, col, 1, cv2.LINE_AA)
                    img[y0:y1, x0:x1] = cv2.addWeighted(over, 0.5, roi, 0.5, 0)
            else:
                cv2.polylines(img, lines, False, col, 1, cv2.LINE_AA)
            continue
        lines = [np.array([xy[a], xy[b]]) for a, b in FACE[name]]
        cv2.polylines(img, lines, False, col, 1 if small else th, cv2.LINE_AA)


def draw_people(img, people, flags=None, time_s=None, show=None, au_text=None, colours=None):
    """people: list of (label, kps or None, face_box or None[, face_points or None]) in label order.
    kps: (33, 3) array of x, y, visibility in pixels. face_box: (x0, y0, x1, y1).
    show: which layers to draw (mesh, skeleton, names, au). au_text: {label: "AU12 0.42 ..."}.
    colours: {label: BGR} so each role keeps its colour; default orange for the first, green for the second."""
    show = {**DEFAULT_SHOW, **(show or {})}
    layer = np.zeros_like(img)
    solid = []
    for li, person in enumerate(people):
        lab, k, box = person[:3]
        mesh = person[3] if len(person) > 3 else None
        col = (colours or {}).get(lab, COLOURS_BGR[li % 2])
        if k is not None and show["skeleton"]:
            pt = lambda j: (int(k[j, 0]), int(k[j, 1]))
            for a, b in POSE_CONNECTIONS:
                if a <= 10 and b <= 10 and mesh is not None and show["mesh"]:
                    continue                      # the face mesh already shows the face
                v = min(k[a, 2], k[b, 2])
                if v >= SOLID:
                    solid.append(("line", pt(a), pt(b), col))
                elif v >= FAINT:
                    cv2.line(layer, pt(a), pt(b), col, 2, cv2.LINE_AA)
            for j in range(33):
                if j <= 10 and mesh is not None and show["mesh"]:
                    continue
                if k[j, 2] >= SOLID:
                    solid.append(("dot", pt(j), None, col))
                elif k[j, 2] >= FAINT:
                    cv2.circle(layer, pt(j), 3, col, -1, cv2.LINE_AA)
        if mesh is not None and (show["mesh"] or show.get("outline", True)):
            solid.append(("mesh", mesh, show["mesh"], col))
        elif box is not None:
            solid.append(("rect", (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), col))
        if show["names"]:
            if box is not None:
                anchor = (int(box[0]), int(box[1]) - 8)
            elif k is not None:
                anchor = (int(k[0, 0]) - 25, int(k[0, 1]) - 30)
            else:
                anchor = None
            if anchor is not None:
                solid.append(("text", anchor, lab, col))
        if show["au"] and au_text and au_text.get(lab) and box is not None:
            solid.append(("au", (int(box[2]) + 6, int(box[1]) + 12), au_text[lab], col))
    mask = layer.any(axis=2, keepdims=True)
    img = np.where(mask, cv2.addWeighted(layer, 0.45, img, 0.55, 0), img).astype(np.uint8)
    for kind, a, b, col in solid:
        if kind == "line":
            cv2.line(img, a, b, col, 2, cv2.LINE_AA)
        elif kind == "rect":
            cv2.rectangle(img, a, b, col, 1, cv2.LINE_AA)
        elif kind == "mesh":
            draw_face_mesh(img, a, mesh=b)
    for kind, a, b, col in solid:
        if kind == "dot":
            cv2.circle(img, a, 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, a, 3, col, 1, cv2.LINE_AA)
        elif kind == "text":
            cv2.putText(img, b, a, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, b, a, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        elif kind == "au":
            lines = b.split("\n")
            tw = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0] for l in lines)
            x0, y0 = a[0] - 4, a[1] - 13
            x1, y1 = min(img.shape[1] - 1, a[0] + tw + 4), a[1] + 16 * (len(lines) - 1) + 6
            if x1 > x0 and y1 > y0 >= 0:
                img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)   # dark panel behind the text
            for i, line in enumerate(lines):
                cv2.putText(img, line, (a[0], a[1] + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                            cv2.LINE_AA)
    if flags:
        cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 200), -1)
        cv2.putText(img, "UNCERTAIN: " + str(flags)[:90], (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if time_s is not None:
        cv2.putText(img, f"{time_s:6.1f} s", (img.shape[1] - 72, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def live_people(labels, bodies, faces):
    """Convert the engine's per-frame dicts into draw_people() input."""
    out = []
    for lab in labels:
        b, f = bodies.get(lab), faces.get(lab)
        k = b["kps"][:, [0, 1, 3]] if b is not None else None
        out.append((lab, k, f["bbox"] if f is not None else None, f.get("pts") if f is not None else None))
    return out


class Results:
    """Loads one analysis folder and looks up the nearest analysed frame quickly."""

    def __init__(self, folder, labels):
        self.folder, self.labels = as_dir(folder), list(labels)
        self.colours = None                     # {label: BGR}; set by the interface
        self.pose = {l: pd.read_csv(self.folder / f"pose_{l}.csv") for l in labels}
        self.face = {l: pd.read_csv(self.folder / f"face_{l}.csv") for l in labels}
        self.measures = {l: pd.read_csv(self.folder / f"measures_{l}.csv") for l in labels
                         if (self.folder / f"measures_{l}.csv").exists()}
        self.aus = {l: pd.read_csv(self.folder / f"au_{l}.csv") for l in labels
                    if (self.folder / f"au_{l}.csv").exists()}
        self.expressions = {}                   # expression patterns (new) or estimates (earlier results)
        for l in labels:
            for name in (f"patterns_{l}.csv", f"expressions_{l}.csv"):
                f = self.folder / name
                if f.exists():
                    t = pd.read_csv(f)
                    self.expressions[l] = t.drop(columns=[c for c in ("top_pattern",) if c in t])
                    break
        self.hands = {}
        for l in labels:
            f = self.folder / f"hands_{l}.csv"
            if f.exists():
                h = pd.read_csv(f)
                self.hands[l] = {side: (h[f"{side}_found"].to_numpy(),
                                        np.stack([h[[f"{side}_h{j}_x", f"{side}_h{j}_y"]].to_numpy(float)
                                                  for j in range(21)], axis=1))
                                 for side in ("left", "right") if f"{side}_found" in h}
        ff = self.folder / "flagged_frames.csv"
        self.flags = pd.read_csv(ff).set_index("frame")["flags"].to_dict() if ff.exists() else {}
        self.frames = self.pose[labels[0]].frame.to_numpy()
        self._kps = {}
        for l in labels:
            p = self.pose[l]
            if "k0_x" in p:
                arr = np.stack([p[[f"k{i}_x", f"k{i}_y", f"k{i}_vis"]].to_numpy(float) for i in range(33)], axis=1)
            else:
                arr = np.full((len(p), 33, 3), np.nan)
            self._kps[l] = (p.detected.to_numpy(), arr)
        self._mesh = {}
        for l in labels:
            fm = self.folder / f"facemesh_{l}.npz"
            if fm.exists():
                z = np.load(fm)
                self._mesh[l] = dict(zip(z["frames"].tolist(), range(len(z["frames"])))), z["points"]

    def index_for(self, frame):
        i = int(np.searchsorted(self.frames, frame, side="right") - 1)
        return max(0, min(len(self.frames) - 1, i))

    def mesh_at(self, lab, frame):
        if lab not in self._mesh:
            return None
        where, pts = self._mesh[lab]
        j = where.get(int(frame))
        return None if j is None else pts[j].astype(np.float32)

    def au_text(self, frame, top=3):
        """The strongest AUs at this frame for each person, e.g. 'AU12 0.61'."""
        out = {}
        for lab, df in self.aus.items():
            if "frame" not in df or not len(df):
                continue
            j = int(np.searchsorted(df.frame.to_numpy(), frame, side="right") - 1)
            if j < 0:
                continue
            row = df.iloc[j]
            cols = [c for c in df.columns if c.startswith("AU") and len(c) == 4]
            if any(f"{c}_present" in df for c in cols):     # landmark method: only face AUs that are present
                cols = [c for c in cols if int(c[2:]) < 50 and row.get(f"{c}_present") == 1]
            vals = sorted(((row[c], c) for c in cols if pd.notna(row[c])), reverse=True)[:top]
            if vals:
                lvl = lambda c: row.get(c + "_level") if isinstance(row.get(c + "_level"), str) else ""  # noqa: E731
                out[lab] = "\n".join(f"{c} {lvl(c)} {v:.2f}".replace("  ", " ") for v, c in vals)
        return out

    def draw(self, img, frame, fps=None, show=None):
        i = self.index_for(frame)
        fr = int(self.frames[i])
        people = []
        for lab in self.labels:
            det, kps = self._kps[lab]
            f = self.face[lab].iloc[i]
            box = (f.cx - f.w / 2, f.cy - f.h / 2, f.cx + f.w / 2, f.cy + f.h / 2) if f.detected == 1 else None
            people.append((lab, kps[i] if det[i] == 1 else None, box, self.mesh_at(lab, fr) if box else None))
        au = self.au_text(fr) if (show or {}).get("au") else None
        img = draw_people(img, people, self.flags.get(fr), show=show, au_text=au, colours=self.colours)
        if self.hands and {**DEFAULT_SHOW, **(show or {})}["skeleton"]:
            from .hands import HAND_CONNECTIONS
            for li, lab in enumerate(self.labels):
                col = (self.colours or {}).get(lab, COLOURS_BGR[li % 2])
                for found, pts in self.hands.get(lab, {}).values():
                    if i < len(found) and found[i] == 1 and np.isfinite(pts[i]).all():
                        xy = np.round(pts[i]).astype(np.int32)
                        for a, b in HAND_CONNECTIONS:
                            cv2.line(img, tuple(xy[a]), tuple(xy[b]), col, 1, cv2.LINE_AA)
                        for q in xy:
                            cv2.circle(img, tuple(q), 2, (255, 255, 255), -1, cv2.LINE_AA)
        return img


def video_writer(path, fps, size):
    """An MP4 writer that standard players open: H.264 first (Windows' own encoder), the older MPEG-4 Part 2
    ('mp4v') only when H.264 cannot be written. Windows players reject mp4v at large sizes such as 4K and
    call the file corrupt. Returns (writer, codec)."""
    for cc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*cc), float(fps), tuple(int(v) for v in size))
        if w.isOpened():
            return w, cc
        w.release()
    raise RuntimeError(f"Could not create a video file at {path}.")


def check_video_file(path, min_frames=1):
    """True when the written file opens and has frames."""
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) >= min_frames and cap.read()[0]
    cap.release()
    return bool(ok)


def export_overlay(video, results: Results, out_path, progress=lambda f, m="": None, show=None):
    """Write an overlay video at the analysed frame rate (H.264 MP4 where possible)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = results.frames
    step = int(np.median(np.diff(frames))) if len(frames) > 1 else 1
    writer, _codec = video_writer(out_path, fps / step, (W, H))
    wanted, fidx = set(frames.tolist()), -1
    while True:
        ok, img = cap.read()
        fidx += 1
        if not ok or fidx > frames[-1]:
            break
        if fidx in wanted:
            writer.write(results.draw(img, fidx, show=show))
            progress(fidx / frames[-1], "Exporting overlay video…")
    writer.release()
    cap.release()
    if not check_video_file(out_path):
        raise RuntimeError(f"The overlay video was written but cannot be opened: {out_path}")
    return str(out_path)
