"""
landmark_au.py — action units measured from MediaPipe's 478 face points (geometry), from a published idea
(source below): each AU is a distance (or height) between chosen points, compared with the person's own
neutral face.

Source of the idea: CToraq (17 March 2024), "Defining Emotions Using Auction Point via Mediapipe!",
Stackademic (Medium), https://blog.stackademic.com/defining-emotions-using-auction-point-via-mediapipe-c1aec5db1991
— AUs as head-size-normalised distances between face points, corrected for head rotation, scaled per person
between neutral and maximum, and emotions as sums of AUs. Concept only; no code was copied. This module
extends it: full-face alignment to the person's average face (rotation, scale, position) instead of two
rotation angles, eye-corner distance as the unit, median/97th-percentile scaling, 38 AUs including head and
eye movements, presence, A-E intensity calibrated against OpenFace 2.2, and FACS timing rules. Emotion
combinations follow FACS / EMFACS (Ekman & Friesen 1978; Ekman, Friesen & Hager 2002).

Steps per person:
1. Head-pose correction: every frame's 3-D face points are aligned (rotation, scale, position) to the
   person's own average face, using points that do not move with expressions (eye corners, nose ridge,
   forehead, face sides). Distances are then measured in that aligned face, in units of the distance
   between the outer eye corners, so head turning, tilting and distance from the camera matter much less.
2. Change from neutral ("delta") = feature minus the person's median value, signed so that the AU makes it
   positive.
3. Three outputs per AU:
   AUxx          0-1 relative to the person's own range in this video (0 = median, 1 = 97th percentile)
   AUxx_present  0/1, delta above a presence threshold
   AUxx_level    FACS-style intensity letter A-E (trace, slight, marked, severe, maximum), only for AUs whose
                 cut-offs were calibrated against a FACS-trained reference (OpenFace 2.2) — see
                 landmark_calibration.json. Uncalibrated AUs get presence only.
4. FACS rules applied: eye closure is AU45 (blink) when shorter than 0.5 s and AU43 (eyes closed) when
   longer; AU26 (jaw drop) and AU27 (mouth stretch) are not scored together; opposite movements of the
   same feature (AU12/AU15, AU05/AU45, head left/right, ...) cannot co-occur by construction.

Head movement AUs (51-58) come from the head angles and face size, eye movement AUs (61-64) from the iris
points. Left/right are the PERSON's left/right, assuming the video is not mirrored.

These are landmark-based estimates, not FACS coding by a certified coder. Validate before relying on an AU.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# points that hardly move with facial expressions (used to remove head movement)
STABLE = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 10, 151, 9, 8, 234, 454, 127, 356]

# MediaPipe face mesh indices (R/L = the person's right/left)
P = dict(
    eye_out_R=33, eye_in_R=133, lid_up_R=159, lid_lo_R=145, eye_out_L=263, eye_in_L=362, lid_up_L=386, lid_lo_L=374,
    brow_in_R=107, brow_out_R=70, brow_in_L=336, brow_out_L=300, brow_lo_R=52, brow_lo2_R=53, brow_lo_L=282, brow_lo2_L=283,
    cheek_R=123, cheek_L=352, nasion=168, ala_R=98, ala_L=327, ala_out_R=129, ala_out_L=358, subnasale=2, nose_tip=1,
    lip_top=0, lip_in_up=13, lip_in_lo=14, lip_bot=17, corner_R=61, corner_L=291, chin=152,
    side_R=234, side_L=454,
)
IRIS = (468, 473)           # iris centres (which eye is which is decided from the data)

# AU: (feature, direction, group). direction +1 = the AU makes the feature larger.
# group: face = expression AU; head = head movement; gaze = eye movement; experimental = combination of
# features with weak landmark evidence and no reference to check against.
AUS = {
    "AU01": ("inner_brow_height", +1, "face"),
    "AU02": ("outer_brow_height", +1, "face"),
    "AU04": ("brow_lowering", +1, "face"),
    "AU05": ("eye_opening", +1, "face"),
    "AU06": ("brow_cheek_distance", -1, "face"),
    "AU07": ("lower_lid_height", -1, "face"),
    "AU09": ("nasion_ala_distance", -1, "face"),
    "AU10": ("lip_nose_distance", -1, "face"),
    "AU12": ("corner_elevation", +1, "face"),
    "AU13": ("corner_cheek_distance", -1, "experimental"),
    "AU14": ("corner_depth", +1, "face"),
    "AU15": ("corner_elevation", -1, "face"),
    "AU16": ("lower_lip_drop", +1, "experimental"),
    "AU17": ("lip_chin_distance", -1, "face"),
    "AU18": ("pucker", +1, "experimental"),
    "AU20": ("mouth_width", +1, "face"),
    "AU22": ("funnel", +1, "experimental"),
    "AU23": ("lip_thickness", -1, "face"),
    "AU24": ("lip_press", +1, "experimental"),
    "AU25": ("lip_gap", +1, "face"),
    "AU26": ("jaw_opening", +1, "face"),
    "AU27": ("jaw_opening", +1, "face"),
    "AU28": ("lip_thickness", -1, "face"),
    "AU38": ("nostril_width", +1, "experimental"),
    "AU43": ("eye_opening", -1, "face"),
    "AU45": ("eye_opening", -1, "face"),
    "AU51": ("head_turn_left", -1, "head"),
    "AU52": ("head_turn_left", +1, "head"),
    "AU53": ("head_up", +1, "head"),
    "AU54": ("head_up", -1, "head"),
    "AU55": ("head_tilt_left", +1, "head"),
    "AU56": ("head_tilt_left", -1, "head"),
    "AU57": ("head_forward", +1, "head"),
    "AU58": ("head_forward", -1, "head"),
    "AU61": ("gaze_left", +1, "gaze"),
    "AU62": ("gaze_left", -1, "gaze"),
    "AU63": ("gaze_up", +1, "gaze"),
    "AU64": ("gaze_up", -1, "gaze"),
}
NAMES = {"AU01": "inner brow raiser", "AU02": "outer brow raiser", "AU04": "brow lowerer", "AU05": "upper lid raiser",
         "AU06": "cheek raiser", "AU07": "lid tightener", "AU09": "nose wrinkler", "AU10": "upper lip raiser",
         "AU12": "lip corner puller", "AU13": "sharp lip puller", "AU14": "dimpler",
         "AU15": "lip corner depressor", "AU16": "lower lip depressor", "AU17": "chin raiser",
         "AU18": "lip pucker", "AU20": "lip stretcher", "AU22": "lip funneler", "AU23": "lip tightener",
         "AU24": "lip pressor", "AU25": "lips part", "AU26": "jaw drop", "AU27": "mouth stretch",
         "AU28": "lip suck", "AU38": "nostril dilator", "AU43": "eyes closed", "AU45": "blink",
         "AU51": "head turn left", "AU52": "head turn right", "AU53": "head up", "AU54": "head down",
         "AU55": "head tilt left", "AU56": "head tilt right", "AU57": "head forward", "AU58": "head back",
         "AU61": "eyes turn left", "AU62": "eyes turn right", "AU63": "eyes up", "AU64": "eyes down"}
LEVELS = "ABCDE"

# Presence rules used when an AU has no calibration (units: face features in eye-corner distances,
# head in degrees, head_forward in log face size, gaze in eye widths). Robust z = delta / (1.4826 * MAD).
DEFAULT_RULES = {"face": dict(robust_z=3.0), "experimental": dict(robust_z=3.0),
                 "head": dict(abs=10.0), "gaze": dict(abs=0.12)}
HEAD_FORWARD_ABS = 0.15     # 15% change of face size
CLOSED_FRACTION = 0.5       # eye counts as closed below 50% of its usual opening
LONG_CLOSURE_S = 0.5        # FACS: AU43 (eyes closed) if closed for longer than a blink, else AU45
MOUTH_STRETCH = 0.30        # AU27 when the nose-chin distance is 30% longer than neutral (uncalibrated)

CALIBRATION_FILE = Path(__file__).with_name("landmark_calibration.json")


def _umeyama(src, dst):
    """Similarity transform (scale, rotation, translation) that maps src points onto dst (least squares)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var_s = (s ** 2).sum() / len(src)
    c = np.trace(np.diag(S) @ D) / var_s if var_s > 0 else 1.0
    return c, R, mu_d - c * R @ mu_s


def align(points, iters=2):
    """Remove head movement: align every frame's face to the person's average face (aligned to unit
    inter-ocular distance). points: (N, 478+, 3) with NaN rows for frames without a face."""
    pts = np.asarray(points, float)
    ok = np.isfinite(pts[:, :478, :]).all(axis=(1, 2))
    out = np.full_like(pts, np.nan)
    if ok.sum() < 5:
        return out, ok
    template = np.nanmedian(pts[ok], axis=0)
    for _ in range(iters + 1):
        io = np.linalg.norm(template[P["eye_out_R"]] - template[P["eye_out_L"]])
        template = (template - template[STABLE].mean(0)) / max(io, 1e-6)
        for i in np.flatnonzero(ok):
            c, R, t = _umeyama(pts[i, STABLE], template[STABLE])
            out[i] = (c * (R @ pts[i].T)).T + t
        template = np.nanmedian(out[ok], axis=0)
    return out, ok


def _corr_sign(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return 0.0
    return float(np.sign(np.corrcoef(a[ok], b[ok])[0, 1]))


def _head(raw, head):
    """Head movement features from raw image points (and MediaPipe's head angles when given).
    turn/up/tilt in degrees, forward as log face size; all relative to nothing yet (deltas come later)."""
    g = lambda k: raw[:, P[k], :]                                   # noqa: E731
    width = np.abs(g("side_L")[:, 0] - g("side_R")[:, 0])
    width[width == 0] = np.nan
    # + when the nose moves towards image right = the person turns to THEIR left (video not mirrored)
    turn_proxy = (g("nose_tip")[:, 0] - (g("side_L")[:, 0] + g("side_R")[:, 0]) / 2) / width
    eyes_y = (g("eye_out_R")[:, 1] + g("eye_out_L")[:, 1]) / 2
    up_proxy = -(g("nose_tip")[:, 1] - eyes_y) / (g("chin")[:, 1] - eyes_y)     # nose nearer the eyes = head up
    tilt = np.degrees(np.arctan2(g("eye_out_L")[:, 1] - g("eye_out_R")[:, 1], g("eye_out_L")[:, 0] - g("eye_out_R")[:, 0]))
    io = np.linalg.norm(g("eye_out_L")[:, :2] - g("eye_out_R")[:, :2], axis=1)
    f = {"head_tilt_left": tilt, "head_forward": np.log(io)}
    yaw = head["yaw"].to_numpy(float) if head is not None and "yaw" in head else None
    pitch = head["pitch"].to_numpy(float) if head is not None and "pitch" in head else None
    s = _corr_sign(yaw, turn_proxy) if yaw is not None else 0.0
    f["head_turn_left"] = yaw * s if s else np.degrees(np.arcsin(np.clip(2 * turn_proxy, -1, 1)))
    s = _corr_sign(pitch, up_proxy) if pitch is not None else 0.0
    f["head_up"] = pitch * s if s else up_proxy * 60.0
    return f


def _gaze(a):
    """Iris position inside each eye opening, in eye widths; + = towards the person's left / upwards."""
    if a.shape[1] < 478:
        return {"gaze_left": np.full(len(a), np.nan), "gaze_up": np.full(len(a), np.nan)}
    g = lambda k: a[:, P[k], :]                                     # noqa: E731
    mid_R = (g("eye_out_R") + g("eye_in_R")) / 2
    mid_L = (g("eye_out_L") + g("eye_in_L")) / 2
    i0, i1 = a[:, IRIS[0], :], a[:, IRIS[1], :]
    if np.nanmedian(np.linalg.norm(i0 - mid_R, axis=1)) > np.nanmedian(np.linalg.norm(i1 - mid_R, axis=1)):
        i0, i1 = i1, i0                                             # i0 = right eye's iris
    wR = np.linalg.norm(g("eye_out_R") - g("eye_in_R"), axis=1)
    wL = np.linalg.norm(g("eye_out_L") - g("eye_in_L"), axis=1)
    lid_R = (g("lid_up_R") + g("lid_lo_R")) / 2
    lid_L = (g("lid_up_L") + g("lid_lo_L")) / 2
    # image x grows to image right = the person's left; image y grows downwards
    left = ((i0[:, 0] - mid_R[:, 0]) / wR + (i1[:, 0] - mid_L[:, 0]) / wL) / 2
    up = -((i0[:, 1] - lid_R[:, 1]) / wR + (i1[:, 1] - lid_L[:, 1]) / wL) / 2
    return {"gaze_left": left, "gaze_up": up}


def features(a, raw=None, head=None):
    """Geometric features per frame from aligned points a (N, 478, 3). Image y grows downwards.
    raw = the unaligned points (for head movement); head = DataFrame with yaw/pitch (optional)."""
    g = lambda k: a[:, P[k], :]                                   # noqa: E731
    dist = lambda u, v: np.linalg.norm(g(u) - g(v), axis=1)       # noqa: E731
    mouth_c = (g("lip_top") + g("lip_bot")) / 2
    corners = (g("corner_R") + g("corner_L")) / 2
    f = {
        "inner_brow_height": ((g("lid_up_R")[:, 1] - g("brow_in_R")[:, 1]) + (g("lid_up_L")[:, 1] - g("brow_in_L")[:, 1])) / 2,
        "outer_brow_height": ((g("eye_out_R")[:, 1] - g("brow_out_R")[:, 1]) + (g("eye_out_L")[:, 1] - g("brow_out_L")[:, 1])) / 2,
        "eye_opening": (dist("lid_up_R", "lid_lo_R") / dist("eye_out_R", "eye_in_R")
                        + dist("lid_up_L", "lid_lo_L") / dist("eye_out_L", "eye_in_L")) / 2,
        "brow_cheek_distance": (dist("brow_lo_R", "cheek_R") + dist("brow_lo2_R", "cheek_R")
                                + dist("brow_lo_L", "cheek_L") + dist("brow_lo2_L", "cheek_L")) / 4,
        "lower_lid_height": ((g("lid_lo_R")[:, 1] - (g("eye_out_R")[:, 1] + g("eye_in_R")[:, 1]) / 2)
                             + (g("lid_lo_L")[:, 1] - (g("eye_out_L")[:, 1] + g("eye_in_L")[:, 1]) / 2)) / 2,
        "nasion_ala_distance": (dist("nasion", "ala_R") + dist("nasion", "ala_L")) / 2,
        "lip_nose_distance": dist("lip_top", "subnasale"),
        "corner_elevation": mouth_c[:, 1] - corners[:, 1],
        "corner_cheek_distance": (dist("corner_R", "cheek_R") + dist("corner_L", "cheek_L")) / 2,
        # corners pulled back into the cheek: deeper (larger z) than the lip centre
        "corner_depth": corners[:, 2] - mouth_c[:, 2],
        # lower lip position within the lower face (0 = at the nose, 1 = at the chin)
        "lower_lip_drop": (g("lip_in_lo")[:, 1] - g("subnasale")[:, 1]) / (g("chin")[:, 1] - g("subnasale")[:, 1]),
        "lip_chin_distance": dist("lip_bot", "chin"),
        "mouth_width": dist("corner_R", "corner_L"),
        "lip_thickness": dist("lip_top", "lip_in_up") + dist("lip_in_lo", "lip_bot"),
        "lip_gap": dist("lip_in_up", "lip_in_lo"),
        "jaw_opening": dist("subnasale", "chin"),
        "nostril_width": dist("ala_out_R", "ala_out_L"),
    }
    between = dist("brow_in_R", "brow_in_L")
    f["brow_lowering"] = -(f["inner_brow_height"] / np.nanmedian(f["inner_brow_height"])
                           + between / np.nanmedian(between)) / 2
    # combinations (no reference to check them against): standardised by the person's own spread
    z = lambda x: (x - np.nanmedian(x)) / (1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))) + 1e-9)  # noqa: E731
    protrusion = z(corners[:, 2] - mouth_c[:, 2])          # lips forward relative to the corners
    f["pucker"] = (-z(f["mouth_width"]) + protrusion - z(f["lip_gap"])) / 3
    f["funnel"] = (-z(f["mouth_width"]) + protrusion + z(f["lip_gap"])) / 3
    f["lip_press"] = (-z(f["lip_thickness"]) - z(f["lip_gap"]) + z(-f["lip_chin_distance"])) / 3
    f.update(_gaze(a))
    if raw is not None:
        f.update(_head(np.asarray(raw, float), head))
    else:
        for k in ("head_turn_left", "head_up", "head_tilt_left", "head_forward"):
            f[k] = np.full(len(a), np.nan)
    return pd.DataFrame(f)


def to_unit(x, direction, hi_q=97):
    """0 = the person's usual (median) value, 1 = their strongest change in that direction in this video."""
    x = np.asarray(x, float) * direction
    base = np.nanmedian(x) if np.isfinite(x).any() else np.nan
    top = np.nanpercentile(x, hi_q) if np.isfinite(x).any() else np.nan
    span = top - base
    if not np.isfinite(span) or span <= 1e-9:
        return np.where(np.isfinite(x), 0.0, np.nan)
    return np.clip((x - base) / span, 0, 1)


def deltas(f):
    """Change from the person's neutral (median) value, signed so that each AU makes it positive."""
    d = {}
    for au, (feat, sign, _) in AUS.items():
        x = f[feat].to_numpy(float)
        d[au] = sign * (x - np.nanmedian(x)) if np.isfinite(x).any() else x
    if "head_forward" in f:                       # relative size change, not log units, for readability
        for au in ("AU57", "AU58"):
            d[au] = np.expm1(d[au])
    return pd.DataFrame(d)


def load_calibration(path=None):
    p = Path(path) if path else CALIBRATION_FILE
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _runs(mask):
    """Start/end indices (inclusive) of True runs."""
    m = np.r_[False, np.asarray(mask, bool), False]
    s = np.flatnonzero(m[1:] & ~m[:-1])
    e = np.flatnonzero(~m[1:] & m[:-1]) - 1
    return list(zip(s, e))


def score(d, f, times=None, calib=None):
    """Presence (0/1) and FACS-style level (A-E or '') per AU from deltas d."""
    calib = calib if calib is not None else load_calibration()
    cal = calib.get("aus", {})
    present, level = {}, {}
    for au, (feat, _, group) in AUS.items():
        x = d[au].to_numpy(float)
        ok = np.isfinite(x)
        c = cal.get(au)
        if c and c.get("presence") is not None:
            thr = float(c["presence"])
        elif group in ("head", "gaze"):
            thr = HEAD_FORWARD_ABS if au in ("AU57", "AU58") else DEFAULT_RULES[group]["abs"]
        else:
            mad = 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))) if ok.any() else np.nan
            thr = DEFAULT_RULES[group]["robust_z"] * mad if np.isfinite(mad) and mad > 0 else np.inf
        p = np.where(ok, (x >= thr).astype(float), np.nan)
        lv = np.full(len(x), "", dtype=object)
        cuts = (c or {}).get("cuts")
        if cuts:
            k = np.zeros(len(x), int)
            for cut in cuts:
                if cut is not None:
                    k += (np.nan_to_num(x, nan=-np.inf) >= cut)
            k = np.where(p == 1, np.maximum(k, 1), 0)
            lv = np.array([LEVELS[i - 1] if i > 0 else "" for i in k], dtype=object)
        present[au], level[au] = p, lv
    # --- FACS rules
    eye = f["eye_opening"].to_numpy(float)
    closed = np.isfinite(eye) & (eye < CLOSED_FRACTION * np.nanmedian(eye)) if np.isfinite(eye).any() else np.zeros(len(eye), bool)
    t = np.asarray(times, float) if times is not None else np.arange(len(eye)) / 10.0
    dt = float(np.nanmedian(np.diff(t))) if len(t) > 1 else 0.1
    long_ = np.zeros(len(eye), bool)
    for s, e in _runs(closed):
        if (t[e] - t[s]) + dt >= LONG_CLOSURE_S:
            long_[s:e + 1] = True
    fin = np.isfinite(eye)
    present["AU43"] = np.where(fin, long_.astype(float), np.nan)
    present["AU45"] = np.where(fin, (closed & ~long_).astype(float), np.nan)
    for au in ("AU43", "AU45"):
        if not (cal.get(au) or {}).get("cuts"):
            level[au] = np.full(len(eye), "", dtype=object)
        else:
            level[au] = np.where(present[au] == 1, level[au], "")
    jaw = f["jaw_opening"].to_numpy(float)
    stretch = np.isfinite(jaw) & (jaw >= (1 + MOUTH_STRETCH) * np.nanmedian(jaw)) if np.isfinite(jaw).any() else np.zeros(len(jaw), bool)
    present["AU27"] = np.where(np.isfinite(jaw), stretch.astype(float), np.nan)
    present["AU26"] = np.where(stretch, 0.0, present["AU26"])
    level["AU26"] = np.where(stretch, "", level["AU26"])
    level["AU27"] = np.full(len(jaw), "", dtype=object)
    return present, level


def landmark_aus(points, head=None, times=None, calib=None):
    """(N, 478, 3) face points -> (AU table, feature table). The AU table has AUxx (0-1 relative),
    AUxx_present (0/1) and AUxx_level (A-E for calibrated AUs) per frame; NaN/'' without a face.
    head: DataFrame aligned to the frames with MediaPipe yaw/pitch (optional)."""
    raw = np.asarray(points, float)
    a, ok = align(raw)
    f = features(a, raw=raw, head=head)
    f.loc[~ok] = np.nan
    d = deltas(f)
    present, level = score(d, f, times=times, calib=calib)
    out = pd.DataFrame(index=range(len(f)))
    for au, (feat, sign, _) in AUS.items():
        out[au] = np.round(to_unit(f[feat].values, sign), 4)
    out["AU43"] = np.where(present["AU43"] == 1, out["AU43"], np.where(ok, 0.0, np.nan))
    for au in AUS:
        out[f"{au}_present"] = present[au]
        out[f"{au}_level"] = level[au]
    out.loc[~ok, list(AUS)] = np.nan
    out.loc[~ok, [f"{a}_present" for a in AUS]] = np.nan
    out.loc[~ok, [f"{a}_level" for a in AUS]] = ""
    feats = f.copy()
    for au in AUS:
        feats[f"d_{au}"] = d[au]
    return out, feats
