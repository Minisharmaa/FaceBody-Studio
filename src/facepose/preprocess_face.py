"""
preprocess_face.py - cleaning of the face (AU) time series: the Face side of the Preprocessing tab.

Analysis saves raw AUs: every frame the face method gave, with its own confidence. All quality control happens
here, as twelve steps numbered in the order they run. The recommended steps are on by default; their values
come from the published studies read in full (docs/references.md, "Preprocessing (face)"). Nothing runs unless
the researcher presses Apply; raw files are never changed and the cleaned files go to
<run>/results/preprocessed/ (face_aus_<person>.csv, face_usability.csv, face_preprocessing.json, a README and
face_preprocessing_pipeline.py).

The step functions between the CUT markers use only numpy and pandas, so export_script() copies them unchanged
into a stand-alone Python file that gives the same numbers.
"""
from __future__ import annotations

import copy
import datetime as _dt
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .patterns import pattern_table, set_for

VERSION = "2"

# Confidence cut-offs in the method's own score. OpenFace 0.70: Tanaka et al. 2025 (0.75: Hsu & Sato 2023).
# Only OpenFace saves a per-frame confidence in face_pose; the other methods have no unsure-frame step.
DEFAULTS = {
    "conf": {"on": True, "values": {"openface": 0.70}},
    "failed": {"on": True},
    "identity": {"on": True},
    "small": {"on": True, "min_px": 40.0},
    "jumps": {"on": True, "size": 1.0, "back_s": 0.3},
    "size_change": {"on": False, "pct": 20.0},
    "turned": {"on": True, "deg": 30.0},
    "gaps": {"on": False, "max_s": 0.2, "method": "linear", "any_length": False, "fill_excluded": False},
    "smooth": {"on": False, "win_s": 3.0},
    "log": {"on": False},
    "present": {"on": True, "thr": 0.5},
    "usability": {"on": True, "min_pct": 75.0},
}

STEPS = [(1, "conf", "Remove unsure frames"), (2, "failed", "Failed frames as missing"),
         (3, "identity", "Remove uncertain identity"), (4, "small", "Remove too-small faces"),
         (5, "jumps", "Remove tracking jumps"), (6, "size_change", "Check face size"),
         (7, "turned", "Remove turned-away frames"), (8, "gaps", "Fill short gaps"), (9, "smooth", "Smooth the AU values"),
         (10, "log", "Log transform"), (11, "present", "Mark AU as present"),
         (12, "usability", "Warn when usable frames are low")]

METHOD_NAMES = {"openface": "OpenFace", "mediapipe": "MediaPipe", "pyfeat": "Py-Feat", "landmarks": "MediaPipe landmarks"}
HAS_CONF = {"openface": "openface_confidence"}
AU_RANGE = {"openface": (0.0, 5.0), "mediapipe": (0.0, 1.0), "pyfeat": (0.0, 1.0), "landmarks": (0.0, 1.0)}
SCALE = {"openface": "intensity 0-5", "mediapipe": "0-1 (blendshape)", "pyfeat": "probability 0-1",
         "landmarks": "0-1 (own range)"}


def merge(cfg):
    out = copy.deepcopy(DEFAULTS)
    for k, v in (cfg or {}).items():
        if k in out and isinstance(v, dict):
            for kk, vv in v.items():
                if kk in out[k] and isinstance(out[k][kk], dict) and isinstance(vv, dict):
                    out[k][kk].update(vv)
                elif kk in out[k]:
                    out[k][kk] = vv
    return out


def is_default(cfg):
    return json.dumps(merge(cfg), sort_keys=True, default=float) == json.dumps(DEFAULTS, sort_keys=True, default=float)


def upto(cfg, step):
    """Every step after `step` switched off (the 'after step' view); 0 = raw."""
    c = merge(cfg)
    for n, key, _ in STEPS:
        if n > step and "on" in c[key]:
            c[key]["on"] = False
    return c


# ================================================================ CUT: stand-alone step functions (exported)
REMOVED = ("no_face", "failed", "unsure", "identity", "small", "jump", "size_change", "turned")


def nan_runs(mask):
    """Start and end (exclusive) of every run of True values."""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def find_jumps(x, y, unit, size, back_n):
    """Step 5. The face centre leaps further than `size` face widths (unit = the person's median face width in
    pixels) from where it was in the last kept frame and comes back near that place within back_n frames: a
    tracking glitch, those frames are marked. A leap that does not come back is a real move and is kept."""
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


def moving_average(v, n):
    """Step 9. Centred moving average over n frames, on each unbroken stretch separately."""
    v = np.asarray(v, float).copy()
    n = max(1, int(n))
    n = n + 1 - n % 2
    for s, e in nan_runs(np.isfinite(v)):
        v[s:e] = pd.Series(v[s:e]).rolling(n, center=True, min_periods=1).mean().to_numpy()
    return v


def clean_face(au, face, identity_bad, cfg, method, au_range, excluded=None):
    """All face steps for one person.
    au: the method's AU table (frame, time_s, face_found, AU01..., method extras such as openface_confidence,
        openface_pose_Ry, openface_face_x/y, pyfeat_pose_yaw); face: face_<person>.csv aligned to au's frames
        (cx, cy, w, yaw) or None; identity_bad: True where the app was unsure who was who; au_range: (lo, hi);
        excluded: True for frames the researcher excluded in Review crops (status review_excluded, left out
        before every step and not gap-filled unless the gap setting fill_excluded is on), or None.
    Returns the cleaned table (status per frame, AU values, AUxx_on when step 11 is on) and a dict of what each
    step did."""
    n = len(au)
    t = au["time_s"].to_numpy(float)
    dts = np.diff(t)
    fps = 1.0 / float(np.median(dts[dts > 0])) if (dts > 0).any() else 10.0
    aus = [c for c in au.columns if len(c) == 4 and c.startswith("AU") and c[2:].isdigit()]
    V = {a: au[a].to_numpy(float).copy() for a in aus}
    found = au["face_found"].fillna(0).to_numpy() == 1 if "face_found" in au else np.ones(n, bool)
    st = np.where(found, "ok", "no_face").astype(object)
    ex = np.zeros(n, bool)
    if excluded is not None:
        ex = np.asarray(excluded, bool)
        if len(ex) != n:
            raise ValueError("excluded frames do not match the AU file")
        st[ex] = "review_excluded"                   # the researcher left the frame out, face found or not

    def drop(mask, code):
        m = np.asarray(mask, bool) & (st == "ok")
        st[m] = code

    if aus:
        vals = np.vstack([V[a] for a in aus])
        allzero = np.all(np.nan_to_num(vals, nan=0.0) == 0, axis=0)
    else:
        allzero = np.zeros(n, bool)
    if cfg["failed"]["on"]:                                                  # step 2
        drop(allzero, "failed")
    conf_col = {"openface": "openface_confidence"}.get(method)
    if cfg["conf"]["on"] and conf_col and conf_col in au:                    # step 1
        cut = float(cfg["conf"]["values"].get(method, 0.7))
        drop(au[conf_col].to_numpy(float) < cut - 1e-9, "unsure")
    if cfg["identity"]["on"] and identity_bad is not None:                   # step 3
        drop(np.asarray(identity_bad, bool), "identity")
    w = face["w"].to_numpy(float) if face is not None and "w" in face else np.full(n, np.nan)
    if cfg["small"]["on"]:                                                   # step 4
        drop(w < float(cfg["small"]["min_px"]), "small")
    unit = float(np.nanmedian(w[st == "ok"])) if np.isfinite(w[st == "ok"]).any() else np.nan
    cx = au["openface_face_x"].to_numpy(float) if "openface_face_x" in au else np.full(n, np.nan)
    cy = au["openface_face_y"].to_numpy(float) if "openface_face_y" in au else np.full(n, np.nan)
    if face is not None and "cx" in face:
        cx = np.where(np.isfinite(cx), cx, face["cx"].to_numpy(float))
        cy = np.where(np.isfinite(cy), cy, face["cy"].to_numpy(float))
    if cfg["jumps"]["on"] and np.isfinite(unit):                             # step 5
        x, y = np.where(st == "ok", cx, np.nan), np.where(st == "ok", cy, np.nan)
        back_n = max(1, int(round(float(cfg["jumps"]["back_s"]) * fps)))
        drop(find_jumps(x, y, unit, cfg["jumps"]["size"], back_n), "jump")
    if cfg["size_change"]["on"] and np.isfinite(unit):                       # step 6
        with np.errstate(invalid="ignore"):
            drop(np.abs(w - unit) / unit > float(cfg["size_change"]["pct"]) / 100.0, "size_change")
    yaw = np.full(n, np.nan)
    if "openface_pose_Ry" in au:
        yaw = np.degrees(au["openface_pose_Ry"].to_numpy(float))
    elif "pyfeat_pose_yaw" in au:
        yaw = au["pyfeat_pose_yaw"].to_numpy(float)
    elif face is not None and "yaw" in face:
        yaw = face["yaw"].to_numpy(float)
    if cfg["turned"]["on"]:                                                  # step 7
        with np.errstate(invalid="ignore"):
            drop(np.abs(yaw) > float(cfg["turned"]["deg"]), "turned")
    keep = st == "ok"
    lo, hi = au_range
    out_of_range = 0
    for a in aus:                                    # always: values outside the method's range are impossible
        v = np.where(keep, V[a], np.nan)
        with np.errstate(invalid="ignore"):
            bad = (v < lo - 1e-9) | (v > hi + 1e-9)
        out_of_range += int(bad.sum())
        v[bad] = np.nan
        V[a] = v
    filled_any = np.zeros(n, bool)
    if cfg["gaps"]["on"]:                                                    # step 8
        g = cfg["gaps"]
        k = gap_limit(g, fps)
        keep = None if g.get("fill_excluded", False) else ex    # excluded frames stay empty unless asked
        for a in aus:
            V[a], f = fill_gaps(V[a], k, keep, g.get("method", "linear"))
            filled_any |= f
        m = filled_any & (st != "ok")                # keep why the frame was missing: "unsure+filled"
        st[m] = np.array([f"{v}+filled" for v in st[m]], dtype=object)
    if cfg["smooth"]["on"]:                                                  # step 9
        k = int(round(float(cfg["smooth"]["win_s"]) * fps))
        for a in aus:
            V[a] = moving_average(V[a], k)
    if cfg["log"]["on"]:                                                     # step 10
        for a in aus:
            V[a] = np.log1p(np.clip(V[a], 0, None))
    cols = {"frame": au["frame"].to_numpy(), "time_s": t, "status": st}
    for a in aus:
        cols[a] = np.round(V[a], 4)
    if cfg["present"]["on"]:                                                 # step 11
        thr = float(cfg["present"]["thr"])
        for a in aus:
            with np.errstate(invalid="ignore"):
                cols[f"{a}_on"] = np.where(np.isfinite(V[a]), (V[a] >= thr).astype(float), np.nan)
    out = pd.DataFrame(cols)
    filled = np.char.endswith(st.astype(str), "+filled")
    usable = 100.0 * float(((st == "ok") | filled).mean()) if n else 0.0
    pct = lambda code: round(100.0 * float(((st == code) | (st == code + "+filled")).mean()), 1) if n else 0.0  # noqa: E731
    stats = {"frames": n, "usable_pct": round(usable, 1), "review_excluded_pct": pct("review_excluded"),
             "no_face_pct": pct("no_face"), "failed_pct": pct("failed"),
             "unsure_pct": pct("unsure"), "identity_pct": pct("identity"), "small_pct": pct("small"),
             "jump_pct": pct("jump"), "size_change_pct": pct("size_change"), "turned_pct": pct("turned"),
             "filled_pct": round(100.0 * float(filled.mean()), 1) if n else 0.0, "out_of_range_values": out_of_range,
             "face_width_px": None if not np.isfinite(unit) else round(unit, 1),
             "below_warning": bool(cfg["usability"]["on"] and usable < float(cfg["usability"]["min_pct"]))}
    return out, stats


def present_thr(cfg):
    """The AU-present threshold of step 11 when it is on, else None (the method's own default)."""
    return float(cfg["present"]["thr"]) if cfg["present"]["on"] else None


def face_patterns(cl, method, rules, thr=None):
    """Expression patterns per frame ('happiness-like' ... 0-1, top pattern) from the cleaned AUs: each AU on the
    person's own scale from the frames kept (median -> 95th percentile), then the rule set (patterns.py).
    Skipped when the AUs were log-transformed (step 10)."""
    aus = [c for c in cl.columns if len(c) == 4 and c.startswith("AU") and c[2:].isdigit()]
    stt = cl["status"].to_numpy().astype(str)
    use = ((stt == "ok") | np.char.endswith(stt, "+filled")) & cl[aus].notna().any(axis=1).to_numpy()
    t = cl[["frame", "time_s"] + aus].reset_index(drop=True)
    return pattern_table(t, method, rules, pd.Series(use), pd.Series(use.astype(int)), present_thr=thr)
# ================================================================ CUT END


# ------------------------------------------------------------------------------------- app side (not exported)
REFERENCES = [
    ("Hsu & Sato (2023). Electromyographic validation of spontaneous facial mimicry detection using automated facial action coding. Sensors, 23(22), 9076.",
     "https://doi.org/10.3390/s23229076", "step 1 (OpenFace and Py-Feat 0.75), 2 (all-zero OpenFace frames), 9 (AUs lag muscle activity)"),
    ("Tanaka et al. (2025). Analysis of social performance and action units during social skills training. JMIR Formative Research, 9, e59261.",
     "https://doi.org/10.2196/59261", "step 1 (OpenFace 0.7), 9 (3 s moving average)"),
    ("Baltrušaitis et al. (2018). OpenFace 2.0: Facial behavior analysis toolkit. IEEE FG 2018, 59-66.",
     "https://doi.org/10.1109/FG.2018.00019", "step 2 (tracking-failure flag), AU range 0-5"),
    ("Fora et al. (2026). Characterizing multidimensional facial synchrony for relationship quality detection. PLOS One, 21(10), e0356071.",
     "https://doi.org/10.1371/journal.pone.0356071", "step 2 (all-zero rows are missing), 12 (at least 60 s of overlap)"),
    ("Zaharieva et al. (2024). Automated facial expression measurement in a longitudinal sample of 4- and 8-month-olds: Baby FaceReader 9. Behavior Research Methods, 56, 5709-5731.",
     "https://doi.org/10.3758/s13428-023-02301-3", "step 7 (head turn beyond 30 degrees fails), 8 (no interpolation)"),
    ("Cheong et al. (2023). Py-Feat: Python facial expression analysis toolbox. Affective Science, 4, 781-796.",
     "https://doi.org/10.1007/s42761-023-00191-4", "step 7 (accuracy drops at 45 degrees)"),
    ("Blasberg, Kanske & Engert (2025). Little evidence for a role of facial mimicry in the transmission of stress from parents to adolescent children. Communications Psychology, 3, 78.",
     "https://doi.org/10.1038/s44271-025-00260-3", "step 9 (10-frame moving average), 10 (log transform)"),
    ("Ahn et al. (2023). Automated measurement of infant and mother Duchenne facial expressions in the Face-to-Face/Still-Face. Infancy, 28(5), 910-929.",
     "https://doi.org/10.1111/infa.12556", "step 11 (present at 0.5)"),
    ("Onal Ertugrul et al. (2022). Infant AFAR: Automated facial action recognition in infants. Behavior Research Methods, 55(3), 1024-1035.",
     "https://doi.org/10.3758/s13428-022-01863-y", "step 11 (present at 0.5); adult AU tools on infants"),
    ("Trinhammer et al. (2026). Evaluating open-source solutions for computerized inference of infant facial affect. Developmental Science, 29(2), e70156.",
     "https://doi.org/10.1111/desc.70156", "step 12 (recordings over 25% uncodable excluded)"),
]


def _summary(out_dir):
    try:
        return json.loads((Path(out_dir) / "summary.json").read_text())
    except (OSError, ValueError):
        return {}


def method_key(out_dir, summary=None):
    summary = summary if summary is not None else _summary(out_dir)
    m = (summary.get("au_method") or {}).get("method")
    if not m:
        try:
            m = json.loads((Path(out_dir) / "au_info.json").read_text()).get("method")
        except (OSError, ValueError):
            m = None
    return m or "mediapipe"


def out_folder(out_dir):
    from .preprocess import out_folder as of
    return of(out_dir)


def _identity_mask(out_dir, lab, frames):
    from .layout import as_dir
    f = as_dir(out_dir) / "flagged_frames.csv"
    if not f.exists():
        return None, None
    fl = pd.read_csv(f)
    if not len(fl) or "flags" not in fl:
        return np.zeros(len(frames), bool), f
    mine = set(fl.loc[fl["flags"].astype(str).str.contains(f"{lab}:", regex=False), "frame"])
    return np.isin(frames, list(mine)), f


def load_person(out_dir, lab, summary=None):
    from .layout import as_dir
    d = as_dir(out_dir)
    af, ff = d / f"au_{lab}.csv", d / f"face_{lab}.csv"
    if not af.exists():
        return None
    au = pd.read_csv(af)
    if "time_s" not in au or not len(au):
        return None
    face = None
    if ff.exists():
        fc = pd.read_csv(ff, usecols=lambda c: c in ("frame", "cx", "cy", "w", "yaw"))
        face = fc.drop_duplicates("frame").set_index("frame").reindex(au["frame"]).reset_index()
    ident, idf = _identity_mask(out_dir, lab, au["frame"].to_numpy())
    m = method_key(out_dir, summary)
    raw = bool((summary if summary is not None else _summary(out_dir)).get("raw"))
    warn = "" if raw or m != "openface" else ("These results were made before 23 Nov 2026: OpenFace frames below "
                                              "confidence 0.75 were already removed by the analysis. Analyse again "
                                              "for raw results.")
    from .preprocess import review_excluded_frames
    exf = review_excluded_frames(out_dir, lab)
    exm = au["frame"].isin(set(exf)).to_numpy() if exf else np.zeros(len(au), bool)
    return dict(au=au, face=face, identity=ident, method=m, au_file=af, face_file=ff if ff.exists() else None,
                flagged_file=idf, warning=warn, excluded_frames=exf, excluded=exm)


def au_columns(d):
    return [c for c in d["au"].columns if len(c) == 4 and c.startswith("AU") and c[2:].isdigit()
            and d["au"][c].notna().any()]


def rules_for(out_dir):
    """The run's expression pattern set (pattern_rules.json), or EMFACS."""
    from .patterns import EMFACS
    from .layout import as_dir
    try:
        f = as_dir(out_dir) / "pattern_rules.json"
        r = json.loads(f.read_text()) if f.exists() else dict(EMFACS)
        return {k: r[k] for k in ("name", "threshold", "patterns") if k in r} or dict(EMFACS)
    except (OSError, ValueError):
        return dict(EMFACS)


def raw_table(d):
    """The raw AUs in the cleaned files' shape (status ok where the face was found)."""
    raw = d["au"].copy()
    found = raw["face_found"].fillna(0).to_numpy() == 1 if "face_found" in raw else np.ones(len(raw), bool)
    aus = [c for c in raw.columns if len(c) == 4 and c.startswith("AU") and c[2:].isdigit()]
    for c in aus:
        raw.loc[~found, c] = np.nan
    t = raw[["frame", "time_s"] + aus].copy()
    t.insert(2, "status", np.where(found, "ok", "no_face"))
    return t


def pattern_names(d, rules):
    """[(column, readable name)] of the patterns this method can score for this person."""
    pt, _ = face_patterns(raw_table(d), d["method"], rules)
    return [(c[:-5], c[:-5].replace("_", " ") + "-like pattern") for c in pt.columns if c.endswith("_like")]


def series(df, name):
    """One AU, or 'duchenne' (AU06 + AU12)."""
    if name == "duchenne":
        if "AU06" in df and "AU12" in df:
            return df["AU06"].to_numpy(float) + df["AU12"].to_numpy(float)
        return None
    return df[name].to_numpy(float) if name in df else None


def preview(out_dir, lab, cfg, name, step=12, data=None):
    d = data or load_person(out_dir, lab)
    if d is None:
        return None
    cfg = merge(cfg)
    rng = AU_RANGE.get(d["method"], (0.0, 5.0))
    cl, stats = clean_face(d["au"], d["face"], d["identity"], upto(cfg, step), d["method"], rng, d.get("excluded"))
    _, full = clean_face(d["au"], d["face"], d["identity"], cfg, d["method"], rng, d.get("excluded"))
    raw = raw_table(d)
    if str(name).startswith("pattern:"):
        col = name.split(":", 1)[1] + "_like"
        rules = set_for(rules_for(out_dir), lab)
        rp, _ = face_patterns(raw, d["method"], rules, present_thr(cfg))
        if cfg["log"]["on"] and step >= 10:
            if col not in rp:
                return None
            return dict(t=cl["time_s"].to_numpy(float), raw=rp[col].to_numpy(float), clean=np.full(len(cl), np.nan),
                        status=cl["status"].to_numpy(), filled=np.char.endswith(cl["status"].to_numpy().astype(str), "+filled"), present=None,
                        stats=full, method=d["method"], scale="score 0-1", thr=0.5,
                        warning="Patterns are not computed from log-transformed AUs (step 10).")
        cp, _ = face_patterns(cl, d["method"], rules, present_thr(cfg))
        if col not in rp or col not in cp:
            return None
        return dict(t=cl["time_s"].to_numpy(float), raw=rp[col].to_numpy(float), clean=cp[col].to_numpy(float),
                    status=cl["status"].to_numpy(), filled=np.char.endswith(cl["status"].to_numpy().astype(str), "+filled"), present=None,
                    stats=full, method=d["method"], scale="score 0-1",
                    thr=float(rules.get("threshold", 0.5)), warning=" ".join(x for x in (d["warning"], turned_warning(cfg, full)) if x))
    r, c = series(raw, name), series(cl, name)
    if r is None or c is None:
        return None
    on = None
    if name != "duchenne" and f"{name}_on" in cl and step >= 11:
        on = cl[f"{name}_on"].to_numpy(float)
    return dict(t=cl["time_s"].to_numpy(float), raw=r, clean=c, status=cl["status"].to_numpy(),
                filled=np.char.endswith(cl["status"].to_numpy().astype(str), "+filled"), present=on, stats=full, method=d["method"],
                scale=SCALE.get(d["method"], ""), thr=float(cfg["present"]["thr"]),
                warning=" ".join(x for x in (d["warning"], turned_warning(cfg, full)) if x))


def turned_warning(cfg, stats):
    """A clear note when most of a person's frames are lost to the head-turn step (camera angle)."""
    if cfg["turned"]["on"] and stats.get("turned_pct", 0) >= 50:
        return (f"the face is turned more than {cfg['turned']['deg']:g} degrees in {stats['turned_pct']:.0f}% of frames, "
                "so this person's AUs cannot be measured reliably from this camera angle.")
    return ""


def describe_steps(cfg, method):
    c = merge(cfg)
    name = METHOD_NAMES.get(method, method)
    b = ["frames the researcher excluded for a person in Review crops were left out"]
    if c["conf"]["on"] and method in HAS_CONF:
        b.append(f"frames with {name} confidence below {float(c['conf']['values'].get(method, 0.7)):g} were left out")
    if c["failed"]["on"]:
        b.append("frames where the face was lost or every AU was exactly zero were treated as missing")
    if c["identity"]["on"]:
        b.append("frames where the app was unsure who was who were left out")
    if c["small"]["on"]:
        b.append(f"faces narrower than {c['small']['min_px']:g} pixels were left out")
    if c["jumps"]["on"]:
        b.append(f"tracking jumps were left out: the face centre moved more than {c['jumps']['size']:g} face width in one "
                 f"frame and came back within {c['jumps']['back_s']:g} s")
    if c["size_change"]["on"]:
        b.append(f"frames whose face width differed by more than {c['size_change']['pct']:g}% from the person's median "
                 f"were left out")
    if c["turned"]["on"]:
        b.append(f"frames with the head turned more than {c['turned']['deg']:g} degrees were left out")
    b.append(f"AU values outside the method's range were removed")
    if c["gaps"]["on"]:
        from .preprocess import gap_sentence
        b.append(gap_sentence(c["gaps"], "frames excluded in Review crops"))
    if c["smooth"]["on"]:
        b.append(f"AU values were smoothed with a {c['smooth']['win_s']:g}-s centred moving average")
    if c["log"]["on"]:
        b.append("AU values were log-transformed (ln(1 + x))")
    if c["present"]["on"]:
        b.append(f"an AU counted as present at {c['present']['thr']:g} or more")
    if c["usability"]["on"]:
        b.append(f"people with less than {c['usability']['min_pct']:g}% usable frames were flagged")
    return b


def methods_sentence(cfg, method):
    return (f"Facial action units ({METHOD_NAMES.get(method, method)}) were preprocessed in FaceBody Studio (face "
            f"preprocessing version {VERSION}{', recommended settings' if is_default(cfg) else ''}): "
            + "; ".join(describe_steps(cfg, method)) + ".")


def saved_info(out_dir):
    try:
        return json.loads((out_folder(out_dir) / "face_preprocessing.json").read_text())
    except (OSError, ValueError):
        return None


def _rel(path, folder):
    import os
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:
        return str(path)


def _inputs(d, lab, folder):
    return {"au": _rel(d["au_file"], folder), "face": _rel(d["face_file"], folder) if d["face_file"] else None,
            "flagged": _rel(d["flagged_file"], folder) if d["flagged_file"] else None, "label": lab,
            "excluded_frames": [int(f) for f in d.get("excluded_frames", [])]}


def run_face(out_dir, labels, cfg=None, summary=None):
    """Write the cleaned face files to <results>/preprocessed/. Returns the info written to face_preprocessing.json."""
    cfg = merge(cfg)
    summary = summary if summary is not None else _summary(out_dir)
    folder = out_folder(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    people, rows, inputs, warns = {}, [], {}, []
    method = method_key(out_dir, summary)
    rules = rules_for(out_dir)
    for lab in labels:
        d = load_person(out_dir, lab, summary)
        if d is None:
            people[lab] = {"done": False, "why": "no face results"}
            continue
        if d["warning"]:
            warns.append(f"{lab}: {d['warning']}")
        cl, stats = clean_face(d["au"], d["face"], d["identity"], cfg, d["method"], AU_RANGE.get(d["method"], (0.0, 5.0)),
                               d.get("excluded"))
        if turned_warning(cfg, stats):
            warns.append(f"{lab}: {turned_warning(cfg, stats)}")
        cl.to_csv(folder / f"face_aus_{lab}.csv", index=False)
        if not cfg["log"]["on"]:
            pt, pnotes = face_patterns(cl, d["method"], set_for(rules, lab), present_thr(cfg))
            pt.to_csv(folder / f"face_patterns_{lab}.csv", index=False)
            stats["pattern_notes"] = pnotes
        from .patterns import INFANT_NOTE, is_infant
        if is_infant(lab):
            stats["infant_note"] = "Infant: " + INFANT_NOTE + "."
        rows.append({"person": lab, **{k: v for k, v in stats.items() if k not in ("pattern_notes", "infant_note")}})
        people[lab] = {"done": True, "input": d["au_file"].name, **stats}
        inputs[lab] = _inputs(d, lab, folder)
    pd.DataFrame(rows).to_csv(folder / "face_usability.csv", index=False)
    from .preprocess import gap_warning
    if gap_warning(cfg["gaps"]):
        warns.append(gap_warning(cfg["gaps"]))
    info = {"face_preprocessing_version": VERSION, "made": _dt.datetime.now().isoformat(timespec="seconds"),
            "recommended_settings": is_default(cfg), "settings": cfg, "au_method": method,
            "au_scale": SCALE.get(method, ""), "people": people, "methods_sentence": methods_sentence(cfg, method),
            "warnings": warns, "references": [{"reference": r, "link": u, "used_for": w} for r, u, w in REFERENCES],
            "pattern_set": None if cfg["log"]["on"] else rules,
            "note": "Raw files are unchanged. Steps 3-5 (identity, face size, jumps) are FaceBody Studio's own checks; no "
                    "published cut-off exists for them."}
    (folder / "face_preprocessing.json").write_text(json.dumps(info, indent=2, default=float))
    _readme(folder, info)
    export_script(folder / "face_preprocessing_pipeline.py", cfg, method, inputs, rules)
    try:                                         # raw and cleaned summary numbers side by side
        from .summary_compare import write as write_summary
        write_summary(out_dir, labels)
    except Exception as e:
        info["warnings"].append(f"summary table not written: {e}")
    return info


def _readme(folder, info):
    lines = ["FaceBody Studio: preprocessed face signals (action units)", "=" * 58, "",
             f"Made {info['made']}{' with the recommended settings' if info['recommended_settings'] else ''}.", "",
             info["methods_sentence"], "",
             "Files", "-----",
             f"face_aus_<person>.csv          cleaned AU values ({info['au_scale']}), one row per analysed frame. "
             "Column status: ok, or why the frame was left out (review_excluded, no_face, failed, unsure, identity, "
             "small, jump, size_change, turned), with '+filled' when step 8 filled it. AUxx_on = 1 when the AU counted as present.",
             "face_usability.csv             per person: % usable frames and % left out by each step.",
             "face_patterns_<person>.csv     expression patterns per frame from the cleaned AUs ('happiness-like' "
             "0-1 on the person's own scale, top pattern); not made when the AUs were log-transformed.",
             "face_preprocessing.json        every setting, the methods sentence and the references.",
             "Infants: all AUs and patterns are given, but only smile-related values (AU6, AU12, Duchenne smile, "
             "happiness-like) are validated in infants (Zaharieva 2024; Ahn 2023); the rest are not reliable for "
             "infants (Onal Ertugrul 2022; Camras & Shutter 2010).",
             "summary_raw_vs_cleaned.csv     AU averages, % present and expression patterns, raw and cleaned side by "
             "side (body rows too when the body was cleaned).",
             "face_preprocessing_pipeline.py the same steps as a stand-alone Python script (numpy, pandas).", "",
             "References", "----------"] + [f"- {r} {u} (used for: {w})" for r, u, w in REFERENCES] + [
             "", "Raw files in the results folder are not changed."]
    if info["warnings"]:
        lines += ["", "Warnings", "--------"] + info["warnings"]
    (folder / "README_face_preprocessing.txt").write_text("\n".join(lines), encoding="utf-8")


def export_for(out_dir, labels, cfg, path):
    cfg = merge(cfg)
    path = Path(path)
    summary = _summary(out_dir)
    inputs, method = {}, method_key(out_dir, summary)
    rules = rules_for(out_dir)
    for lab in labels:
        d = load_person(out_dir, lab, summary)
        if d is not None:
            inputs[lab] = _inputs(d, lab, path.parent)
    if not inputs:
        return None
    return export_script(path, cfg, method, inputs, rules)


def _step_source():
    src = inspect.getsource(__import__(__name__, fromlist=["x"]))
    a = src.index("# ================================================================ CUT: ")
    b = src.index("# ================================================================ CUT END")
    return src[a:b].split("\n", 1)[1]


def _patterns_source():
    from . import patterns
    src = inspect.getsource(patterns)
    return "\n".join(l for l in src.splitlines() if not l.startswith("from __future__"))


def export_script(path, cfg, method, inputs, rules=None):
    from .patterns import EMFACS
    rules = rules or dict(EMFACS)
    refs = "\n".join(f"  - {r} {u}" for r, u, _ in REFERENCES)
    body = f'''"""
FaceBody Studio face preprocessing pipeline, exported {_dt.datetime.now().isoformat(timespec="seconds")}
Face preprocessing version {VERSION}. AU method: {method}.

{methods_sentence(cfg, method)}

Input per person: the raw AU file saved by FaceBody Studio, the face file (face box and head angle), the
flagged-frames file (frames where FaceBody Studio was unsure who was who) and the frames the researcher
excluded in Review crops (excluded_frames).
Run:  python face_preprocessing_pipeline.py            (writes to a folder 'rerun' next to this file)
      python face_preprocessing_pipeline.py OUT_FOLDER
Needs numpy and pandas. The functions are copied unchanged from FaceBody Studio's preprocess_face.py.

References:
{refs}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = json.loads({json.dumps(json.dumps(cfg, default=float))})
METHOD = {method!r}
AU_RANGE = {tuple(AU_RANGE.get(method, (0.0, 5.0)))!r}
PEOPLE = json.loads({json.dumps(json.dumps(inputs))})
RULES = json.loads({json.dumps(json.dumps(rules))})

# ---- expression patterns (copied unchanged from face_pose's patterns.py)
{_patterns_source()}

# ---- face preprocessing steps (copied unchanged from FaceBody Studio's preprocess_face.py)
{_step_source()}

def load(here, src):
    au = pd.read_csv(here / src["au"])
    face = None
    if src.get("face"):
        fc = pd.read_csv(here / src["face"], usecols=lambda c: c in ("frame", "cx", "cy", "w", "yaw"))
        face = fc.drop_duplicates("frame").set_index("frame").reindex(au["frame"]).reset_index()
    ident = None
    if src.get("flagged"):
        fl = pd.read_csv(here / src["flagged"])
        mine = set(fl.loc[fl["flags"].astype(str).str.contains(src["label"] + ":", regex=False), "frame"]) if len(fl) else set()
        ident = np.isin(au["frame"].to_numpy(), list(mine))
    excluded = au["frame"].isin(set(src.get("excluded_frames", []))).to_numpy()
    return au, face, ident, excluded


def main(out=None):
    here = Path(__file__).resolve().parent
    out = Path(out) if out else here / "rerun"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for person, src in PEOPLE.items():
        au, face, ident, excluded = load(here, src)
        cl, stats = clean_face(au, face, ident, CONFIG, METHOD, AU_RANGE, excluded)
        cl.to_csv(out / f"face_aus_{{person}}.csv", index=False)
        if not CONFIG["log"]["on"]:
            pt, _ = face_patterns(cl, METHOD, set_for(RULES, person), present_thr(CONFIG))
            pt.to_csv(out / f"face_patterns_{{person}}.csv", index=False)
        rows.append({{"person": person, **stats}})
    pd.DataFrame(rows).to_csv(out / "face_usability.csv", index=False)
    print("written to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
'''
    Path(path).write_text(body, encoding="utf-8")
    return path
