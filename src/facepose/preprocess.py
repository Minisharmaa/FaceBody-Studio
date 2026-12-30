"""
preprocess.py - cleaning of the body time series before synchrony (the "Preprocessing" tab).

Twelve steps, numbered in the order they run. Steps 1-8 clean each tracking point, step 9 sets the unit, and
the movement measure is then made from the cleaned points; steps 10-12 work on that movement signal. A step is
on by default only when at least 2-3 of the published studies we read in full used it (docs/references.md,
section Preprocessing). Nothing here runs unless the researcher presses Apply; raw files are never changed and
the cleaned files go to <run>/results/preprocessed/.

The step functions between the CUT markers use only numpy, pandas and scipy and nothing else from the app, so
export_script() copies them unchanged into a stand-alone Python file that gives the same numbers.
"""
from __future__ import annotations

import copy
import datetime as _dt
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "2"
OUT_DIR = "preprocessed"

# ---------------------------------------------------------------------------------------------- settings
# Confidence cut-offs are in each model's own score (0-1). MediaPipe 0.5: Kayis et al. 2026. OpenPose 0.3: duet's
# default (Efthimiou et al. 2025). ViTPose: no published value; 0.6 is FaceBody Studio's own setting.
DEFAULTS = {
    "review": {"on": True},      # before the steps: frames the researcher excluded in Review crops (wrong person etc.)
    "conf": {"on": True, "values": {"mediapipe": 0.5, "openpose": 0.3, "vitpose": 0.6}},
    "swaps": {"on": False, "ratio": 0.5},
    "jumps": {"on": True, "size": 1.0, "back_s": 0.3},
    "limbs": {"on": False, "pct": 50.0},
    "gaps": {"on": True, "max_s": 0.2, "method": "linear", "any_length": False, "fill_excluded": False},
    "camera": {"on": False},
    "drift": {"on": False, "cutoff_hz": 0.01},
    "smooth_points": {"on": True, "cutoff_hz": 5.0},
    "scale": {"on": True},
    "measure": {"kind": "speed"},
    "extremes": {"on": True, "sd": 10.0, "remove": False},
    "smooth_movement": {"on": False, "win_s": 0.5},
    "usability": {"on": True, "min_pct": 80.0},
    "sync_scale": "z",
}

# step number -> settings key, in the order the steps run (the "After step" view uses this)
STEPS = [(1, "conf", "Remove unsure points"), (2, "swaps", "Fix left/right swaps"), (3, "jumps", "Remove sudden jumps"),
         (4, "limbs", "Check limb lengths"), (5, "gaps", "Fill short gaps"), (6, "camera", "Correct camera movement"),
         (7, "drift", "Remove slow drift"), (8, "smooth_points", "Smooth the points"), (9, "scale", "Scale to body size"),
         (10, "extremes", "Flag extreme values"), (11, "smooth_movement", "Smooth the movement signal"),
         (12, "usability", "Warn when usable data is low")]

MEASURES = {"speed": "speed", "motion_energy": "motion energy", "vertical": "vertical position"}

# app's stored visibility = min(1, model confidence / scale) (body_models); the cut-off is given in the model's
# own confidence and converted here.
CONF_SCALE = {"mediapipe": 1.0, "openpose": 0.6, "vitpose": 0.6}

MODEL_NAMES = {"mediapipe": "MediaPipe", "openpose": "OpenPose", "vitpose": "ViTPose"}


def merge(cfg):
    """Fill in anything missing (older saved settings) from the defaults; ignore unknown keys."""
    out = copy.deepcopy(DEFAULTS)
    for k, v in (cfg or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            for kk, vv in v.items():
                if kk in out[k] and isinstance(out[k][kk], dict) and isinstance(vv, dict):
                    out[k][kk].update(vv)
                elif kk in out[k]:
                    out[k][kk] = vv
        elif k in out and not isinstance(out[k], dict):
            out[k] = v
    return out


def is_default(cfg):
    return json.dumps(merge(cfg), sort_keys=True, default=float) == json.dumps(DEFAULTS, sort_keys=True, default=float)


def upto(cfg, step):
    """The settings with every step after `step` switched off (the 'After step' view). step 0 = raw."""
    c = merge(cfg)
    for n, key, _ in STEPS:
        if n > step and "on" in c[key]:
            c[key]["on"] = False
    return c


def units(cfg):
    kind, scaled = cfg["measure"]["kind"], cfg["scale"]["on"]
    if kind == "speed":
        return "body sizes / s" if scaled else "pixels / s"
    if kind == "motion_energy":
        return "body sizes / frame" if scaled else "pixels / frame"
    return "body sizes (up = +)" if scaled else "pixels (up = +)"



LONG_GAP_S = 1.0     # above this the report warns: published limits are 0.2-0.33 s (Passmore 2024; Kayis 2026)


def gap_sentence(g, excluded_name):
    """The methods-sentence part for the gap step (body and face share it)."""
    how = "shape-preserving cubic (PCHIP) interpolation" if g.get("method") == "pchip" else "linear interpolation"
    if g.get("any_length", False):
        s = f"gaps of any length with values on both sides were filled by {how}"
    else:
        s = f"gaps of up to {float(g['max_s']):g} s were filled by {how}; longer gaps were left empty"
    if excluded_name and g.get("fill_excluded", False):
        s += f"; {excluded_name} were filled in the same way"
    elif excluded_name:
        s += f"; {excluded_name} were not filled"
    return s


def gap_warning(g):
    """A warning when the gap setting fills long gaps, else ''."""
    if not g.get("on", False):
        return ""
    if g.get("any_length", False) or float(g.get("max_s", 0)) > LONG_GAP_S:
        lim = "any length" if g.get("any_length", False) else f"up to {float(g['max_s']):g} s"
        return (f"Gaps of {lim} were filled. Filled values are estimates, not measurements; published limits are "
                f"0.2-0.33 s. Check the frames marked +filled before analysis, above all for synchrony between "
                f"two people, where filled stretches in both people can look like synchrony.")
    return ""

# ================================================================ CUT: stand-alone step functions (exported)
BODY_REGIONS = {
    "head": [0, 2, 5, 7, 8],
    "torso": [11, 12, 23, 24],
    "left_arm": [13, 15], "right_arm": [14, 16],
    "left_hand": [15, 17, 19, 21], "right_hand": [16, 18, 20, 22],
    "left_leg": [25, 27, 29, 31], "right_leg": [26, 28, 30, 32],
    "whole_body": [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                   29, 30, 31, 32],
}
LR_PAIRS = [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
LIMBS = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]   # (near, far) point
REMOVED = ("review_excluded", "low_conf", "jump", "limb")


def nan_runs(isnan):
    """Start and end (exclusive) of every run of True values."""
    d = np.diff(np.r_[0, np.asarray(isnan, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _drop(X, Y, S, i, mask, code):
    mask = mask & (S[i] == "ok")
    S[i][mask] = code
    X[i][mask] = np.nan
    Y[i][mask] = np.nan


def fix_swaps(X, Y, ratio):
    """Step 2. For each left/right pair, frame by frame: if giving the left point the right label (and back) puts
    both much closer to where they were in the last frame both were seen (swapped distance < ratio x kept
    distance), the labels are swapped back. Returns a mask per point of frames that were swapped."""
    swapped = {i: np.zeros(len(next(iter(X.values()))), bool) for i in X}
    for a, b in LR_PAIRS:
        if a not in X or b not in X:
            continue
        pa = pb = None
        for t in range(len(X[a])):
            ok = np.isfinite(X[a][t]) and np.isfinite(X[b][t])
            if ok and pa is not None:
                ca, cb = np.array([X[a][t], Y[a][t]]), np.array([X[b][t], Y[b][t]])
                keep = np.hypot(*(ca - pa)) + np.hypot(*(cb - pb))
                swap = np.hypot(*(ca - pb)) + np.hypot(*(cb - pa))
                if swap < ratio * keep:
                    X[a][t], X[b][t] = X[b][t], X[a][t]
                    Y[a][t], Y[b][t] = Y[b][t], Y[a][t]
                    swapped[a][t] = swapped[b][t] = True
            if ok:
                pa, pb = np.array([X[a][t], Y[a][t]]), np.array([X[b][t], Y[b][t]])
    return swapped


def find_jumps(x, y, unit, size, back_n):
    """Step 3. A point that leaps further than `size` body sizes (unit = body size in pixels) from where it was in
    the last kept frame, and comes back near that place within back_n frames, is a one-off glitch: those frames
    are marked. A leap that does not come back is a real move and is kept."""
    lim = float(size) * float(unit)
    far = np.zeros(len(x), bool)
    ok = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    if len(ok) < 3 or not lim > 0:
        return far
    j, prev = 1, ok[0]
    while j < len(ok):
        t = ok[j]
        if np.hypot(x[t] - x[prev], y[t] - y[prev]) > lim:
            back = None
            for k in ok[j + 1:]:
                if k - t > back_n:
                    break
                if np.hypot(x[k] - x[prev], y[k] - y[prev]) <= lim / 2:
                    back = k
                    break
            if back is not None:
                far[t:back] = True
                j = int(np.searchsorted(ok, back))
                prev = back
                continue
        prev = t
        j += 1
    return far & np.isfinite(x)


def check_limbs(X, Y, S, pct):
    """Step 4. A limb segment (upper arm, forearm, thigh, shin) longer than (1 + pct/100) x its usual (median)
    length cannot be right; the point of the two that moved more since the previous frame is removed. Only
    lengthening is checked: in 2D video a limb looks shorter when it turns toward the camera."""
    for a, b in LIMBS:
        if a not in X or b not in X:
            continue
        ln = np.hypot(X[a] - X[b], Y[a] - Y[b])
        if np.isfinite(ln).sum() < 10:
            continue
        bad = ln > (1.0 + float(pct) / 100.0) * np.nanmedian(ln)
        for t in np.flatnonzero(bad):
            if t == 0:
                k = b
            else:
                ma = np.hypot(X[a][t] - X[a][t - 1], Y[a][t] - Y[a][t - 1])
                mb = np.hypot(X[b][t] - X[b][t - 1], Y[b][t] - Y[b][t - 1])
                k = a if np.nan_to_num(ma, nan=-1) > np.nan_to_num(mb, nan=-1) else b
            m = np.zeros(len(ln), bool)
            m[t] = True
            _drop(X, Y, S, k, m, "limb")


def _pchip_slopes(xk, yk):
    """Slopes at the knots for shape-preserving cubic (PCHIP) interpolation (Fritsch & Carlson 1980; slopes by Fritsch & Butland 1984); the same
    rule as scipy.interpolate.PchipInterpolator, including its end rule."""
    h = np.diff(xk)
    d = np.diff(yk) / h
    n = len(xk)
    m = np.zeros(n)
    if n == 2:
        return np.array([d[0], d[0]])
    for k in range(1, n - 1):
        if d[k - 1] * d[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])

    def edge(h0, h1, d0, d1):
        e = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(e) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(e) > abs(3 * d0):
            return 3 * d0
        return e
    m[0] = edge(h[0], h[1], d[0], d[1])
    m[-1] = edge(h[-1], h[-2], d[-1], d[-2])
    return m


def _pchip_gap(x, a, b):
    """PCHIP values for the empty samples a..b-1, from the two real samples on each side of the gap (one or two on
    a side; with one on each side it is a straight line)."""
    fin = np.flatnonzero(np.isfinite(x))
    left, right = fin[fin < a][-2:], fin[fin >= b][:2]
    xk = np.concatenate([left, right]).astype(float)
    yk = x[xk.astype(int)]
    m = _pchip_slopes(xk, yk)
    j = len(left) - 1                                    # the interval from x[a-1] to x[b]
    x0, x1, y0, y1, m0, m1 = xk[j], xk[j + 1], yk[j], yk[j + 1], m[j], m[j + 1]
    hh = x1 - x0
    t = (np.arange(a, b) - x0) / hh
    h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
    h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return h00 * y0 + h10 * hh * m0 + h01 * y1 + h11 * hh * m1


def fill_gaps(x, max_n, keep_empty=None, method="linear"):
    """Fill gaps of at most max_n samples (None = any length) that have real values on both sides; longer gaps,
    and gaps at the start or end, stay empty. method: "linear" (a straight line between the two real values on
    either side) or "pchip" (a smooth curve that does not overshoot them; Fritsch & Carlson 1980, Fritsch & Butland 1984). A gap that
    contains a frame in keep_empty (frames the researcher excluded in Review) is not filled. Returns the filled
    series and a mask of the filled samples."""
    x = np.asarray(x, float).copy()
    orig = x.copy()
    filled = np.zeros(len(x), bool)
    if max_n is not None and max_n < 1:
        return x, filled
    idx = np.arange(len(x))
    for a, b in nan_runs(~np.isfinite(orig)):
        if a == 0 or b == len(x) or (max_n is not None and b - a > max_n):
            continue
        if keep_empty is not None and np.asarray(keep_empty[a:b], bool).any():
            continue
        if method == "pchip":
            x[a:b] = _pchip_gap(orig, a, b)
        else:
            x[a:b] = np.interp(idx[a:b], [a - 1, b], [orig[a - 1], orig[b]])
        filled[a:b] = True
    return x, filled


def gap_limit(gcfg, fps):
    """The longest gap to fill, in samples (None = any length), from the gap settings."""
    if gcfg.get("any_length", False):
        return None
    return int(round(float(gcfg["max_s"]) * fps))


def fill_short_gaps(x, max_n, keep_empty=None):
    """Linear filling of gaps of at most max_n samples (kept for older callers; see fill_gaps)."""
    return fill_gaps(x, max_n, keep_empty, "linear")


def correct_camera(X, Y):
    """Step 6 (after Passmore et al. 2024, handheld video): rotate each frame's points about the hip centre so
    that the hip-to-shoulder line keeps its usual (median) angle. Frames without both hips and shoulders are
    left as they are. Also removes real leaning of the trunk, so only for a moving camera."""
    need = [11, 12, 23, 24]
    if any(i not in X for i in need):
        return
    hx, hy = (X[23] + X[24]) / 2, (Y[23] + Y[24]) / 2
    sx, sy = (X[11] + X[12]) / 2, (Y[11] + Y[12]) / 2
    ang = np.arctan2(sy - hy, sx - hx)
    if np.isfinite(ang).sum() < 10:
        return
    rot = np.nanmedian(ang) - ang
    c, s = np.cos(rot), np.sin(rot)
    for i in X:
        dx, dy = X[i] - hx, Y[i] - hy
        ok = np.isfinite(rot)
        X[i] = np.where(ok, hx + c * dx - s * dy, X[i])
        Y[i] = np.where(ok, hy + s * dx + c * dy, Y[i])


def filter_stretches(x, fps, kind, cutoff_hz):
    """Steps 7 and 8. Zero-phase 4th-order Butterworth filter run on each unbroken stretch on its own (a filter
    run across a gap would invent values). kind 'low' (smoothing; cut-off at most 0.4 x the frame rate) or
    'high' (drift removal). Stretches too short for the filter are left as they are."""
    from scipy.signal import butter, sosfiltfilt
    x = np.asarray(x, float).copy()
    cut = min(float(cutoff_hz), 0.4 * fps) if kind == "low" else float(cutoff_hz)
    if not 0 < cut < fps / 2:
        return x
    sos = butter(4, cut / (fps / 2.0), btype=kind, output="sos")
    pad = 3 * (2 * len(sos) + 1)
    for s, e in nan_runs(np.isfinite(x)):
        if e - s > pad:
            x[s:e] = sosfiltfilt(sos, x[s:e])
    return x


def clean_points(points, fps, cfg, model, unit, excluded=None):
    """Steps 1-8 for all tracking points of one person. excluded: True for frames the researcher excluded in
    Review crops; with the review setting on, every point there is left out first (status review_excluded) and
    not gap-filled unless the gap setting fill_excluded is on. Returns cleaned X, Y (dicts point -> array), a status per point and frame (ok, missing,
    review_excluded, low_conf, jump, limb, filled) and a mask per point of swapped frames."""
    X, Y, S = {}, {}, {}
    n_rows = len(points)
    ex = np.zeros(n_rows, bool)
    if excluded is not None and cfg.get("review", {}).get("on", False):
        ex = np.asarray(excluded, bool)
        if len(ex) != n_rows:
            raise ValueError("excluded frames do not match the points file")
    for i in range(33):
        if f"k{i}_x" not in points:
            continue
        x = points[f"k{i}_x"].to_numpy(float).copy()
        y = points[f"k{i}_y"].to_numpy(float).copy()
        vis = np.nan_to_num(points[f"k{i}_vis"].to_numpy(float), nan=0.0)
        st = np.where(np.isfinite(x) & np.isfinite(y) & (vis > 0), "ok", "missing").astype(object)
        x[st == "missing"] = np.nan
        y[st == "missing"] = np.nan
        X[i], Y[i], S[i] = x, y, st
        if ex.any():
            S[i][ex] = "review_excluded"         # every point, seen or not: the researcher left the frame out
            X[i][ex] = np.nan
            Y[i][ex] = np.nan
        if cfg["conf"]["on"]:
            cut = float(cfg["conf"]["values"].get(model, 0.5))
            cut = min(1.0, cut / CONF_SCALE.get(model, 1.0))
            _drop(X, Y, S, i, vis < cut - 1e-9, "low_conf")
    swapped = fix_swaps(X, Y, float(cfg["swaps"]["ratio"])) if cfg["swaps"]["on"] else {i: np.zeros(len(points), bool) for i in X}
    if cfg["jumps"]["on"]:
        back_n = max(1, int(round(float(cfg["jumps"]["back_s"]) * fps)))
        for i in X:
            _drop(X, Y, S, i, find_jumps(X[i], Y[i], unit, cfg["jumps"]["size"], back_n), "jump")
    if cfg["limbs"]["on"]:
        check_limbs(X, Y, S, cfg["limbs"]["pct"])
    if cfg["gaps"]["on"]:
        g = cfg["gaps"]
        n = gap_limit(g, fps)
        keep = None if g.get("fill_excluded", False) else ex    # excluded frames stay empty unless asked
        for i in X:
            X[i], fx = fill_gaps(X[i], n, keep, g.get("method", "linear"))
            Y[i], fy = fill_gaps(Y[i], n, keep, g.get("method", "linear"))
            m = fx & fy                              # keep why the point was missing: "limb+filled"
            S[i][m] = np.array([f"{v}+filled" for v in S[i][m]], dtype=object)
    if cfg["camera"]["on"]:
        correct_camera(X, Y)
    for key, kind in (("drift", "high"), ("smooth_points", "low")):
        if cfg[key]["on"]:
            for i in X:
                X[i] = filter_stretches(X[i], fps, kind, cfg[key]["cutoff_hz"])
                Y[i] = filter_stretches(Y[i], fps, kind, cfg[key]["cutoff_hz"])
    return X, Y, S, swapped, ex


def region_signal(X, Y, t, unit, kind, points):
    """One value per frame for a region, from its cleaned points (unit = body size in pixels, or 1 for pixels).
    speed: mean frame-to-frame speed of the region's points seen in both frames, per second.
    motion_energy: sum of |dx| + |dy| over the region's points seen in both frames, per frame (duet).
    vertical: mean height of the region's points, up = positive (head bounce, Grinspun et al. 2024).
    A frame where none of the region's points was seen stays empty ("not seen" is not "still")."""
    import warnings
    pts = [i for i in points if i in X]
    if not pts:
        return None
    if kind == "vertical":
        h = np.vstack([-Y[i] for i in pts])
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            out = np.nanmean(h, axis=0) / unit
        out[np.isnan(h).all(axis=0)] = np.nan
        return out
    dt = np.r_[np.nan, np.diff(np.asarray(t, float))]
    rows = []
    for i in pts:
        dx = np.r_[np.nan, np.diff(X[i])]
        dy = np.r_[np.nan, np.diff(Y[i])]
        rows.append((np.abs(dx) + np.abs(dy)) / unit if kind == "motion_energy" else np.hypot(dx, dy) / dt / unit)
    m = np.vstack(rows)
    none = np.isnan(m).all(axis=0)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        out = (np.nansum(m, axis=0) if kind == "motion_energy" else np.nanmean(m, axis=0)).astype(float)
    out[none] = np.nan
    return out


def finger_signal(h, side, t, unit, kind):
    """Finger movement within the hand (MediaPipe hand points 1-20 relative to the wrist), same units as
    region_signal. Hand points have no per-point confidence, so steps 1-8 are not applied to them."""
    if kind == "vertical":
        return None
    ok = h[f"{side}_found"].to_numpy() == 1
    wx = np.where(ok, h[f"{side}_h0_x"], np.nan)
    wy = np.where(ok, h[f"{side}_h0_y"], np.nan)
    X = {j: np.where(ok, h[f"{side}_h{j}_x"], np.nan) - wx for j in range(1, 21)}
    Y = {j: np.where(ok, h[f"{side}_h{j}_y"], np.nan) - wy for j in range(1, 21)}
    return region_signal(X, Y, t, unit, kind, list(range(1, 21)))


def flag_extremes(v, cfg, kind):
    """Step 10. Values above sd x the series' standard deviation (rMEA's rule, 10 x SD); for vertical position,
    further than that from the median. Flagged, or removed when cfg says so. Returns series and mask."""
    v = np.asarray(v, float).copy()
    e = cfg["extremes"]
    mask = np.zeros(len(v), bool)
    if not e["on"] or np.isfinite(v).sum() < 3:
        return v, mask
    sd = np.nanstd(v, ddof=1)
    with np.errstate(invalid="ignore"):
        mask = (np.abs(v - np.nanmedian(v)) if kind == "vertical" else v) > float(e["sd"]) * sd
    if e["remove"]:
        v[mask] = np.nan
    return v, mask


def moving_average(v, fps, win_s):
    """Step 11. Centred moving average over win_s seconds, on each unbroken stretch (rMEA's MEAsmooth)."""
    v = np.asarray(v, float).copy()
    n = max(1, int(round(win_s * fps)))
    n = n + 1 - n % 2
    for s, e in nan_runs(np.isfinite(v)):
        v[s:e] = pd.Series(v[s:e]).rolling(n, center=True, min_periods=1).mean().to_numpy()
    return v


def usable_pct(v):
    v = np.asarray(v, float)
    return float(100.0 * np.isfinite(v[1:]).mean()) if len(v) > 1 else 0.0


def process_person(points, hands, unit, model, cfg, regions=BODY_REGIONS, excluded=None):
    """All steps for one person. points: the model's points (frame, time_s, k<i>_x, k<i>_y, k<i>_vis, MediaPipe
    numbering); hands: MediaPipe hand points or None; unit: body size in pixels; excluded: True for frames the
    researcher excluded in Review crops (or None). Returns cleaned points, the movement signal per region, and a
    per-region table of what each step did."""
    t = points["time_s"].to_numpy(float)
    dts = np.diff(t)
    fps = 1.0 / float(np.median(dts[dts > 0])) if (dts > 0).any() else 10.0
    X, Y, S, SW, EX = clean_points(points, fps, cfg, model, unit, excluded)
    cols = {"frame": points["frame"].to_numpy(), "time_s": points["time_s"].to_numpy()}
    for i in X:
        cols[f"k{i}_x"], cols[f"k{i}_y"], cols[f"k{i}_status"] = np.round(X[i], 2), np.round(Y[i], 2), S[i]
        cols[f"k{i}_swapped"] = SW[i].astype(int)
    cp = pd.DataFrame(cols)
    kind = cfg["measure"]["kind"]
    u = unit if cfg["scale"]["on"] else 1.0
    mcols = {"frame": points["frame"].to_numpy(), "time_s": points["time_s"].to_numpy()}
    flags = [[] for _ in range(len(t))]
    rows = []
    sigs = {r: region_signal(X, Y, t, u, kind, pts) for r, pts in regions.items()}
    if hands is not None and len(hands) == len(t):
        for side in ("left", "right"):
            if f"{side}_found" in hands:
                hh = hands
                if EX.any():                         # hands were given to the person whose body was there:
                    hh = hands.copy()                # leave them out before any movement is computed
                    hh.loc[EX, f"{side}_found"] = 0
                sigs[f"{side}_fingers"] = finger_signal(hh, side, t, u, kind)
    for r, v in sigs.items():
        if v is None:
            continue
        v, ext = flag_extremes(v, cfg, kind)
        if cfg["smooth_movement"]["on"]:
            v = moving_average(v, fps, cfg["smooth_movement"]["win_s"])
        for k in np.flatnonzero(ext):
            flags[k].append(r)
        mcols[r] = np.round(v, 4)
        pts = [i for i in regions.get(r, []) if i in S]
        n = max(1, len(pts) * len(t))
        cnt = lambda code: 100.0 * sum(int(((S[i] == code) | (S[i] == code + "+filled")).sum()) for i in pts) / n  # noqa: E731
        nfill = 100.0 * sum(int(pd.Series(S[i]).astype(str).str.endswith("+filled").sum()) for i in pts) / n
        us = usable_pct(v)
        rows.append({"region": r, "usable_pct": round(us, 1), "review_excluded_pct": round(100.0 * EX.mean(), 1) if len(EX) else 0.0,
                     "unsure_pct": round(cnt("low_conf"), 1),
                     "swapped_pct": round(100.0 * sum(int(SW[i].sum()) for i in pts) / n, 1),
                     "jump_pct": round(cnt("jump"), 1), "limb_pct": round(cnt("limb"), 1),
                     "filled_pct": round(nfill, 1), "missing_pct": round(cnt("missing"), 1),
                     "extreme_values": int(ext.sum()),
                     "below_warning": bool(cfg["usability"]["on"] and us < float(cfg["usability"]["min_pct"]))})
    mcols["extreme_in"] = [";".join(f) for f in flags]
    return cp, pd.DataFrame(mcols), pd.DataFrame(rows)
# ================================================================ CUT END


# ------------------------------------------------------------------------------------- app side (not exported)
REFERENCES = [
    ("Passmore et al. (2024). Quantifying spontaneous infant movements using state-space models. Scientific Reports, 14, 28598.",
     "https://doi.org/10.1038/s41598-024-80202-x", "steps 1, 3 (outliers judged against the infant's size), 5 (0.2 s), 6, 7, 8 (Butterworth 5 Hz), 9, 12 (70%)"),
    ("Kayis et al. (2026). Leveraging point-of-view camera and MediaPipe for objective hyperactivity assessment in preschool ADHD. Frontiers in Psychiatry.",
     "https://doi.org/10.3389/fpsyt.2026.1769322", "step 1 (MediaPipe 0.5), 5 (0.33 s), 8 (One Euro), 12 (80%)"),
    ("Efthimiou et al. (2025). duet: An R package for dyadic analysis of motion data generated by OpenPose. Behavior Research Methods.",
     "https://doi.org/10.3758/s13428-025-02817-w", "step 1 (OpenPose 0.3), 5, 8, 12 (80%); motion energy; pixels per second"),
    ("McNaughton et al. (2026). Automated quantification of head motion synchrony in peer interactions of autistic and non-autistic youth. Developmental Science.",
     "https://doi.org/10.1111/desc.70285", "step 1 (OpenPose 0.8, checked against a human coder), 12 (75-80%)"),
    ("Rosales et al. (2024). Quantifying arm and leg movements in 3-month-old infants using pose estimation. Sensors, 24, 7586.",
     "https://doi.org/10.3390/s24237586", "step 8 (Gaussian, 8 frames), 9 (shoulder width)"),
    ("Gama et al. (2025). Automatic infant 2D pose estimation from videos: comparing seven deep neural network methods. Behavior Research Methods.",
     "https://doi.org/10.3758/s13428-025-02816-x", "step 1 (model confidences only moderately track accuracy), 9 (torso length)"),
    ("Kleinbub & Ramseyer (2020). rMEA: An R package to assess nonverbal synchronization in motion energy analysis time-series. Psychotherapy Research.",
     "https://cran.r-project.org/web/packages/rMEA/refman/rMEA.html", "step 10 (10 SD), 11 (0.5 s); scaling by SD in synchrony"),
    ("Ronchi & Perona (2017). Benchmarking and error diagnosis in multi-instance pose estimation. ICCV.",
     "https://arxiv.org/abs/1707.05388", "step 2 (left/right inversions are common, mostly legs)"),
    ("Rocha & Addyman (2022). Assessing sensorimotor synchronisation in toddlers using the Lookit online experiment platform. Frontiers in Psychology.",
     "https://doi.org/10.3389/fpsyg.2022.897230", "step 5 (linear), 7 (below 1 Hz)"),
    ("Grinspun et al. (2024). Dance with me? Behavior Research Methods, 57, 12.",
     "https://doi.org/10.3758/s13428-024-02563-5", "vertical position measure; step 5 (linear)"),
]


def _summary(out_dir):
    try:
        return json.loads((Path(out_dir) / "summary.json").read_text())
    except (OSError, ValueError):
        return {}


def model_key(summary):
    from .body_models import body_key
    return body_key(summary)


def input_files(out_dir, lab, model):
    """The chosen body model's own points (before the app's strict cut-off), and the hand points if any.
    Returns (points file, hands file, warning). A warning is given when only the cut file is found."""
    from .layout import as_dir
    d = as_dir(out_dir)
    own = d / (f"pose_{lab}_mediapipe.csv" if model == "mediapipe" else f"pose_{lab}_{model}.csv")
    hf = d / f"hands_{lab}.csv"
    hands = hf if hf.exists() else None
    if own.exists():
        return own, hands, ""
    cut = d / f"pose_{lab}.csv"
    if cut.exists():
        return cut, hands, ("The model's own points were not found, so the app's filtered points were used: points "
                            "below the app's strict cut-off are already missing.")
    return None, hands, "No body points found."


def unit_for(out_dir, lab, points):
    from .engine import body_unit
    u, name, _ = body_unit(out_dir, lab, points)
    return u, name


def out_folder(out_dir):
    from .layout import RunDir
    base = out_dir.results if isinstance(out_dir, RunDir) else Path(out_dir)
    return base / OUT_DIR


def review_excluded_frames(out_dir, lab):
    """Frame numbers the researcher excluded for this person in Review crops (whole stretches marked Exclude,
    and single frames or ranges left out). Empty when the crops were not reviewed or nothing was excluded."""
    try:
        from .crops import load_crops, frame_out
        c = load_crops(out_dir, lab)
    except Exception:
        return []
    if c is None or not len(c) or "frame" not in c:
        return []
    st = c["status"].astype(str) if "status" in c else pd.Series("", index=c.index)
    out = (st == "excluded") | (frame_out(c) == 1)
    return sorted(int(f) for f in c.loc[out, "frame"])


def excluded_mask(points, frames):
    """True for rows of a points file whose frame number is in frames."""
    return points["frame"].isin(set(frames)).to_numpy() if len(frames) else np.zeros(len(points), bool)


def load_person(out_dir, lab, summary=None):
    summary = summary if summary is not None else _summary(out_dir)
    model = model_key(summary)
    pf, hf, warn = input_files(out_dir, lab, model)
    if pf is None:
        return None
    p = pd.read_csv(pf)
    if "k11_x" not in p:
        return None
    h = pd.read_csv(hf) if hf is not None else None
    unit, unit_name = unit_for(out_dir, lab, p)
    ex = review_excluded_frames(out_dir, lab)
    return dict(points=p, hands=h, model=model, unit=unit, unit_name=unit_name, points_file=pf, hands_file=hf,
                warning=warn, excluded_frames=ex, excluded=excluded_mask(p, ex))


def preview(out_dir, lab, cfg, region, step=12, data=None):
    """Raw and cleaned signal of one region for the plot ('cleaned' = after the given step), plus what each
    step did. data: a load_person() result to reuse."""
    d = data or load_person(out_dir, lab)
    if d is None or not np.isfinite(d["unit"]):
        return None
    cfg = merge(cfg)
    regions = {region: BODY_REGIONS[region]}
    stage = upto(cfg, step)
    stage["scale"] = cfg["scale"]                    # same units at every step of the view
    ex = d.get("excluded")
    _, mv, us = process_person(d["points"], None, d["unit"], d["model"], stage, regions, ex)
    raw = upto(cfg, 0)
    raw["measure"], raw["scale"] = cfg["measure"], cfg["scale"]
    raw["review"] = {"on": False}                    # raw = exactly what the model gave
    rcp, mr, _ = process_person(d["points"], None, d["unit"], d["model"], raw, regions)
    cp, _, _ = process_person(d["points"], None, d["unit"], d["model"], upto(cfg, min(step, 8)), regions, ex)
    pts = [i for i in BODY_REGIONS[region] if f"k{i}_status" in cp]
    st = np.vstack([cp[f"k{i}_status"].to_numpy() for i in pts]) if pts else np.empty((0, len(cp)))
    filled = np.char.endswith(st.astype(str), "+filled").any(axis=0) if pts else np.zeros(len(cp), bool)
    row = us.iloc[0].to_dict() if len(us) else {}
    return dict(t=mv.time_s.to_numpy(), raw=mr[region].to_numpy(), clean=mv[region].to_numpy(), filled=filled,
                extreme=mv.extreme_in.str.len().to_numpy() > 0, stats=row, unit=units(cfg), model=d["model"],
                warning=d.get("warning", ""))


def describe_steps(cfg, model):
    """One clause per step that was on, for the methods sentence."""
    c = merge(cfg)
    b = []
    if c["review"]["on"]:
        b.append("frames the researcher excluded for a person during the crop review (for example where the two "
                 "people's identities were mixed up) were left out for that person before cleaning and never filled")
    if c["conf"]["on"]:
        b.append(f"points with {MODEL_NAMES.get(model, model)} confidence below {float(c['conf']['values'].get(model, 0.5)):g} "
                 f"were left out")
    if c["swaps"]["on"]:
        b.append(f"left/right labels were swapped back when swapping brought both points much closer to their last "
                 f"positions (ratio {c['swaps']['ratio']:g})")
    if c["jumps"]["on"]:
        b.append(f"one-off jumps were left out: a point that moved more than {c['jumps']['size']:g} body size in one "
                 f"frame and came back within {c['jumps']['back_s']:g} s")
    if c["limbs"]["on"]:
        b.append(f"points making a limb segment more than {c['limbs']['pct']:g}% longer than its median length were left out")
    if c["gaps"]["on"]:
        b.append(gap_sentence(c["gaps"], "frames excluded in Review crops" if c["review"]["on"] else None))
    if c["camera"]["on"]:
        b.append("each frame was rotated about the hip centre to keep the hip-shoulder line at its median angle "
                 "(after Passmore et al., 2024)")
    if c["drift"]["on"]:
        b.append(f"slow drift was removed with a zero-phase 4th-order Butterworth high-pass filter ({c['drift']['cutoff_hz']:g} Hz)")
    if c["smooth_points"]["on"]:
        b.append(f"point positions were smoothed with a zero-phase 4th-order Butterworth low-pass filter "
                 f"({c['smooth_points']['cutoff_hz']:g} Hz, at most 0.4 x the frame rate; Passmore et al., 2024), each "
                 f"unbroken stretch separately")
    b.append(f"movement was measured as {MEASURES[c['measure']['kind']]} per body region in {units(c)}")
    if c["extremes"]["on"]:
        b.append(f"values above {c['extremes']['sd']:g} SD were {'removed' if c['extremes']['remove'] else 'flagged'} "
                 f"(as in rMEA; Kleinbub & Ramseyer, 2020)")
    if c["smooth_movement"]["on"]:
        b.append(f"the movement signal was smoothed with a {c['smooth_movement']['win_s']:g}-s moving average (as in rMEA)")
    if c["usability"]["on"]:
        b.append(f"people and regions with less than {c['usability']['min_pct']:g}% usable frames were flagged")
    return b


def methods_sentence(cfg, model):
    return (f"Body movement was preprocessed in FaceBody Studio (preprocessing version {VERSION}"
            f"{', default settings' if is_default(cfg) else ''}): " + "; ".join(describe_steps(cfg, model)) + ".")


def saved_info(out_dir):
    try:
        return json.loads((out_folder(out_dir) / "preprocessing.json").read_text())
    except (OSError, ValueError):
        return None


def run_body(out_dir, labels, cfg=None, summary=None):
    """Write <results>/preprocessed/ for every person. Returns the info written to preprocessing.json."""
    cfg = merge(cfg)
    summary = summary if summary is not None else _summary(out_dir)
    folder = out_folder(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    people, use_rows, inputs, warns = {}, [], {}, []
    for lab in labels:
        d = load_person(out_dir, lab, summary)
        if d is None or not np.isfinite(d["unit"]):
            people[lab] = {"done": False, "why": "no body points or no body-size unit"}
            continue
        if d["warning"]:
            warns.append(f"{lab}: {d['warning']}")
        cp, mv, us = process_person(d["points"], d["hands"], d["unit"], d["model"], cfg, excluded=d["excluded"])
        us.insert(0, "person", lab)
        cp.to_csv(folder / f"body_points_{lab}.csv", index=False)
        mv.to_csv(folder / f"body_movement_{lab}.csv", index=False)
        use_rows.append(us)
        tt = d["points"]["time_s"].to_numpy(float)
        dts = np.diff(tt)
        rate = 1.0 / float(np.median(dts[dts > 0])) if (dts > 0).any() else None
        n_ex = int(d["excluded"].sum()) if cfg["review"]["on"] else 0
        people[lab] = {"done": True, "unit_px": round(float(d["unit"]), 3), "unit": d["unit_name"], "model": d["model"],
                       "rate": rate, "input": d["points_file"].name, "review_excluded_frames": n_ex}
        inputs[lab] = {"points": _rel(d["points_file"], folder), "hands": _rel(d["hands_file"], folder) if d["hands_file"] else None,
                       "unit_px": float(d["unit"]), "excluded_frames": d["excluded_frames"]}
    use = pd.concat(use_rows, ignore_index=True) if use_rows else pd.DataFrame()
    use.to_csv(folder / "usability.csv", index=False)
    model = next((p["model"] for p in people.values() if p.get("done")), model_key(summary))
    rate = next((p["rate"] for p in people.values() if p.get("rate")), None)
    info = {"preprocessing_version": VERSION, "made": _dt.datetime.now().isoformat(timespec="seconds"),
            "default_settings": is_default(cfg), "settings": cfg, "body_model": model, "people": people,
            "frames_per_second_analysed": None if rate is None else round(rate, 2),
            "smoothing_cutoff_used_hz": None if rate is None or not cfg["smooth_points"]["on"]
            else round(min(float(cfg["smooth_points"]["cutoff_hz"]), 0.4 * rate), 2),
            "units": units(cfg), "methods_sentence": methods_sentence(cfg, model),
            "warnings": warns + ([gap_warning(cfg["gaps"])] if gap_warning(cfg["gaps"]) else []),
            "references": [{"reference": r, "link": u, "used_for": w} for r, u, w in REFERENCES],
            "note": "Raw files are unchanged. Hand points (fingers) get steps 9-12 only: they have no per-point "
                    "confidence, but they are left out in frames excluded in Review crops, like the body."}
    (folder / "preprocessing.json").write_text(json.dumps(info, indent=2, default=float))
    _readme(folder, info)
    export_script(folder / "preprocessing_pipeline.py", cfg, model, inputs)
    try:                                         # raw and cleaned summary numbers side by side
        from .summary_compare import write as write_summary
        write_summary(out_dir, labels)
    except Exception as e:
        info["warnings"].append(f"summary table not written: {e}")
    return info


def _rel(path, folder):
    """Path of an input file as seen from a folder (so the export works after moving the folder)."""
    import os
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:                      # another drive on Windows
        return str(path)


def _readme(folder, info):
    lines = ["FaceBody Studio: preprocessed body signals", "=" * 46, "",
             f"Made {info['made']}{' with the default settings' if info['default_settings'] else ''}.", "",
             info["methods_sentence"], "",
             "Files", "-----",
             "body_movement_<person>.csv   cleaned movement per body region, one row per analysed frame, in "
             f"{info['units']}. Column extreme_in lists regions whose value was above the extreme-value limit.",
             "body_points_<person>.csv     cleaned point positions (pixels); a status per point (ok, missing, "
             "review_excluded = frame excluded by the researcher in Review crops, low_conf = left out as unsure, jump = left out as a sudden jump, limb = left out by the limb check, "
             "filled = gap filled) and k<i>_swapped = 1 where left/right labels were swapped back.",
             "usability.csv                % usable frames per person and region, and how much each step left out "
             "or filled.",
             "preprocessing.json           every setting, the methods sentence and the references.",
             "summary_raw_vs_cleaned.csv   average movement and frames with a value per region, raw and cleaned "
             "side by side (face rows too when the face was cleaned).",
             "preprocessing_pipeline.py    the same steps as a stand-alone Python script (numpy, pandas, scipy). "
             "Run it to rebuild these files from the raw point files.", "",
             "References", "----------"] + [f"- {r} {u} (used for: {w})" for r, u, w in REFERENCES] + [
             "", "Raw files in the results folder are not changed."]
    if info["warnings"]:
        lines += ["", "Warnings", "--------"] + info["warnings"]
    (folder / "README_preprocessing.txt").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- export
def export_for(out_dir, labels, cfg, path):
    """Export the pipeline with these settings to any place; input paths are written relative to that place."""
    cfg = merge(cfg)
    path = Path(path)
    summary = _summary(out_dir)
    inputs, model = {}, model_key(summary)
    for lab in labels:
        d = load_person(out_dir, lab, summary)
        if d is None or not np.isfinite(d["unit"]):
            continue
        model = d["model"]
        inputs[lab] = {"points": _rel(d["points_file"], path.parent),
                       "hands": _rel(d["hands_file"], path.parent) if d["hands_file"] else None,
                       "unit_px": float(d["unit"]), "excluded_frames": d["excluded_frames"]}
    if not inputs:
        return None
    return export_script(path, cfg, model, inputs)


def _step_source():
    src = inspect.getsource(__import__(__name__, fromlist=["x"]))
    a = src.index("# ================================================================ CUT: ")
    b = src.index("# ================================================================ CUT END")
    return src[a:b].split("\n", 1)[1]


def export_script(path, cfg, model, inputs):
    """A stand-alone script with the exact step functions and settings used."""
    refs = "\n".join(f"  - {r} {u}" for r, u, _ in REFERENCES)
    body = f'''"""
FaceBody Studio preprocessing pipeline, exported {_dt.datetime.now().isoformat(timespec="seconds")}
Preprocessing version {VERSION}. Body model: {model}.

{methods_sentence(cfg, model)}

Input: the body points file of each person, as saved by FaceBody Studio (columns frame, time_s, k<i>_x, k<i>_y,
k<i>_vis in MediaPipe point numbering), and the hand points file if hands were tracked. The body-size unit
(pixels) was measured by FaceBody Studio from the tracking points and is given below for each person, with the
frames the researcher excluded for that person in Review crops (excluded_frames).
Run:  python preprocessing_pipeline.py            (writes to a folder 'rerun' next to this file)
      python preprocessing_pipeline.py OUT_FOLDER
Needs numpy, pandas and scipy. The functions are copied unchanged from FaceBody Studio's preprocess.py.

References:
{refs}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = json.loads({json.dumps(json.dumps(cfg, default=float))})
MODEL = {model!r}
PEOPLE = json.loads({json.dumps(json.dumps(inputs))})
CONF_SCALE = {CONF_SCALE!r}

{_step_source()}

def main(out=None):
    here = Path(__file__).resolve().parent
    out = Path(out) if out else here / "rerun"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for person, src in PEOPLE.items():
        points = pd.read_csv(here / src["points"])
        hands = pd.read_csv(here / src["hands"]) if src.get("hands") else None
        excluded = points["frame"].isin(set(src.get("excluded_frames", []))).to_numpy()
        cp, mv, us = process_person(points, hands, src["unit_px"], MODEL, CONFIG, excluded=excluded)
        cp.to_csv(out / f"body_points_{{person}}.csv", index=False)
        mv.to_csv(out / f"body_movement_{{person}}.csv", index=False)
        us.insert(0, "person", person)
        rows.append(us)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out / "usability.csv", index=False)
    print("written to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
'''
    Path(path).write_text(body, encoding="utf-8")
    return path
