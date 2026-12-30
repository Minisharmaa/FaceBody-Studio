"""
live.py — live camera preview and recording.

The preview runs MediaPipe (face and body) on the newest camera frame and draws it; it is a quick look,
not the analysis. The recording keeps every camera frame untouched, at a constant frame rate (frames are
repeated or dropped against the clock so that time in the file matches real time), plus:
  <name>.mp4                the video (with sound when a microphone was recorded and ffmpeg is available)
  <name>_timestamps.csv     for every written frame: the computer's clock time, for syncing with other
                            recordings (fNIRS, EEG, eye tracking)
  <name>_sound.wav          the microphone, when recorded (kept even after it is added to the mp4)
  <name>_recording.json     camera, resolution, frame rate, start/stop clock times, dropped/repeated frames
Recordings stay on this computer. The full analysis runs on the saved file afterwards, as for any video.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np

from .engine import faces_from, make_face, make_pose, poses_from

# Windows: Media Foundation first. Tested on a laptop webcam (1 Nov 2026): 30 frames/s at 1280x720 with Media
# Foundation, only 10 with DirectShow (15 at 640x480), same camera and light. DirectShow stays as a fallback.
BACKENDS = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform.startswith("win") else [cv2.CAP_ANY]
BACKEND = BACKENDS[0]


def record_fps(claimed, measured):
    """Frame rate for the recording file: the camera's claimed rate, unless it really delivers clearly fewer
    frames (then the measured rate), so the file is not filled with repeated frames."""
    ok_claim = claimed if claimed and 5 <= claimed <= 60 else None
    if measured and measured >= 5 and (ok_claim is None or measured < 0.85 * ok_claim):
        return float(round(measured))
    return float(ok_claim or 30)
RESOLUTIONS = [(640, 480), (1280, 720), (1920, 1080)]


def open_camera(index, size=(1280, 720), fps=30):
    """Open camera `index` (or a video file path, used for testing)."""
    if isinstance(index, str):
        return cv2.VideoCapture(index)
    cap = None
    for b in BACKENDS:
        cap = cv2.VideoCapture(index, b)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            cap.set(cv2.CAP_PROP_FPS, fps)
            if cap.read()[0]:
                return cap
        cap.release()
    return cap


def find_cameras(max_index=4):
    """Indices of cameras that deliver a frame. A fake camera (a video file) can be given for testing in
    the environment variable FACEPOSE_FAKE_CAMERA."""
    fake = os.environ.get("FACEPOSE_FAKE_CAMERA")
    if fake:
        return [fake]
    found = []
    for i in range(max_index):
        for b in BACKENDS:
            cap = cv2.VideoCapture(i, b)
            ok = cap.isOpened() and cap.read()[0]
            cap.release()
            if ok:
                found.append(i)
                break
    return found


def microphone_available():
    try:
        import sounddevice as sd
        return any(d.get("max_input_channels", 0) > 0 for d in sd.query_devices())
    except Exception:
        return False


class CfrWriter:
    """Writes frames at a constant rate: a frame is repeated or dropped so that frame k is at k / fps
    seconds after the start, whatever the camera actually delivered."""

    def __init__(self, path, fps, size):
        self.path, self.fps, self.size = Path(path), float(fps), size
        self.vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
        if not self.vw.isOpened():
            raise RuntimeError(f"Could not create {self.path.name}")
        self.t0 = None
        self.written = self.received = self.repeated = self.dropped = 0
        self.stamps = []                         # (frame, clock time of the camera frame used)
        self._last = None

    def push(self, frame, t):
        """t: clock time (time.time()) when the frame arrived."""
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)
        if self.t0 is None:
            self.t0 = t
        self.received += 1
        due = int((t - self.t0) * self.fps) + 1          # frames that should exist by now
        if due <= self.written:
            self.dropped += 1                            # camera faster than the file rate
            return
        while self.written < due - 1 and self._last is not None:     # camera skipped: repeat the last frame
            self.vw.write(self._last[0])
            self.stamps.append((self.written, self._last[1]))
            self.written += 1
            self.repeated += 1
        self.vw.write(frame)
        self.stamps.append((self.written, t))
        self.written += 1
        self._last = (frame, t)

    def close(self):
        self.vw.release()
        return dict(frames_written=self.written, frames_from_camera=self.received, frames_repeated=self.repeated,
                    frames_dropped=self.dropped, start_clock=self.t0,
                    duration_s=round(self.written / self.fps, 3) if self.fps else None)


class SoundRecorder:
    """Records the default microphone to a WAV file (needs the sounddevice package)."""

    def __init__(self, path, rate=44100):
        import sounddevice as sd
        self.path, self.rate = Path(path), rate
        self.wf = wave.open(str(self.path), "wb")
        self.wf.setnchannels(1)
        self.wf.setsampwidth(2)
        self.wf.setframerate(rate)
        self.t0 = None
        self.stream = sd.InputStream(samplerate=rate, channels=1, dtype="int16", callback=self._cb)
        self.stream.start()

    def _cb(self, data, frames, t, status):
        if self.t0 is None:
            self.t0 = time.time() - frames / self.rate
        self.wf.writeframes(data.tobytes())

    def close(self):
        self.stream.stop()
        self.stream.close()
        self.wf.close()
        return dict(sound_start_clock=self.t0, sound_rate=self.rate)


def add_sound(video, wav, offset_s, out):
    """Put the sound into the mp4 (needs ffmpeg, e.g. the imageio-ffmpeg package). offset_s = how much later
    the sound started than the video. Returns True when done."""
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    import subprocess
    args = [ff, "-y", "-loglevel", "error", "-i", str(video)]
    args += (["-itsoffset", f"{offset_s:.3f}"] if offset_s > 0 else ["-ss", f"{-offset_s:.3f}"]) + ["-i", str(wav)]
    args += ["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out)]
    r = subprocess.run(args, capture_output=True)
    return r.returncode == 0 and Path(out).exists()


class LiveDetector:
    """MediaPipe face and body on live frames, for the preview. People are named left to right."""

    def __init__(self, face_model, pose_model, n_people=2, face=True, body=True):
        self.n = n_people
        self.face = make_face(face_model, n_people, video=True) if face else None
        self.pose = make_pose(pose_model, n_people, video=True) if body else None
        self._ts = 0

    def detect(self, bgr):
        import mediapipe as mp
        H, W = bgr.shape[:2]
        self._ts = max(self._ts + 1, int(time.monotonic() * 1000))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        bodies = poses_from(self.pose.detect_for_video(img, self._ts), 0, W, H) if self.pose else []
        faces = faces_from(self.face.detect_for_video(img, self._ts), 0, W, H) if self.face else []
        bodies = sorted(bodies, key=lambda b: b["center"][0])[:self.n]
        faces = sorted(faces, key=lambda f: f["center"][0])[:self.n]
        return bodies, faces

    def close(self):
        for m in (self.face, self.pose):
            if m is not None:
                m.close()


def pair_up(labels, bodies, faces):
    """Give each label a body and a face (left to right; a face goes to the nearest body head)."""
    out_b, out_f = {}, {}
    for lab, b in zip(labels, bodies):
        out_b[lab] = b
    free = list(faces)
    for lab in labels:
        b = out_b.get(lab)
        if not free:
            break
        if b is not None and b.get("head") is not None:
            j = int(np.argmin([np.linalg.norm(f["center"] - b["head"]) for f in free]))
        else:
            j = 0
        out_f[lab] = free.pop(j)
    return out_b, out_f


def au_line(face, top=3):
    """Strongest MediaPipe AU estimates from a live face, e.g. 'AU12 0.61'."""
    from .au_methods import BLEND_FOR_AU
    bs = face.get("blend") or {}
    vals = []
    for au, keys in BLEND_FOR_AU.items():
        v = [bs[k] for k in keys if k in bs]
        if v and au not in ("AU06", "AU09"):
            vals.append((float(np.mean(v)), au))
    vals.sort(reverse=True)
    return "\n".join(f"{au} {v:.2f}" for v, au in vals[:top] if v >= 0.05)


def write_sidecars(base, cam_info, stats, stamps, sound=None):
    base = Path(base)
    with open(f"{base}_timestamps.csv", "w", encoding="utf-8") as fh:
        fh.write("frame,time_s,clock_time\n")
        t0 = stats.get("start_clock") or 0
        for k, t in stamps:
            fh.write(f"{k},{k / cam_info['fps']:.4f},{t:.4f}\n")
    meta = dict(cam_info, **stats, **(sound or {}), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                note="clock_time = seconds since 1970 (computer clock) when the camera frame arrived; time_s = "
                     "position in the video file. Use clock_time to line the video up with other recordings.")
    Path(f"{base}_recording.json").write_text(json.dumps(meta, indent=2))
