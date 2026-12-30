"""
summary_compare.py - the summary numbers, raw and cleaned side by side (written on Apply in the Preprocessing tab).

One table per video, <results>/preprocessed/summary_raw_vs_cleaned.csv, one row per person and measure:
    person, part (face / body), measure, raw, cleaned, change, unit, note
Face: per AU the average value and the % of frames where it counts as present (same threshold for raw and
cleaned: the one set in step 11), the expression patterns (average score and % of frames where the pattern is the
strongest), and the % of frames used. Body: per region the average movement and the % of frames with a value.
Raw = every frame the method gave (for the face: frames where the face was found); cleaned = after the steps
chosen in the Preprocessing tab. Only the parts that were cleaned (Apply pressed) are in the table.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

FILE = "summary_raw_vs_cleaned.csv"


def _mean(v):
    v = np.asarray(v, float)
    return round(float(np.nanmean(v)), 4) if np.isfinite(v).any() else None


def _pct(mask, of):
    of = np.asarray(of, bool)
    return round(100.0 * float(np.asarray(mask, bool)[of].mean()), 1) if of.any() else None


def _rules(out_dir):
    from .patterns import EMFACS
    try:
        f = out_dir / "pattern_rules.json"
        return json.loads(f.read_text()) if f.exists() else dict(EMFACS)
    except (OSError, ValueError):
        return dict(EMFACS)


def _patterns(au, method, rules, use, thr=None):
    from .patterns import pattern_table, slug
    pt, _ = pattern_table(au, method, rules, pd.Series(use, index=au.index), pd.Series(use.astype(int), index=au.index),
                          present_thr=thr)
    out = {}
    like = "-like"
    for c in [c for c in pt.columns if c.endswith("_like")]:
        nm = c[:-5].replace("_", " ")
        out[f"{nm}{like} pattern, average score"] = (_mean(pt.loc[use, c]), "0-1 (own scale)")
        out[f"{nm}{like} pattern, % of frames strongest"] = (
            _pct(pt["top_pattern"].map(slug) == c[:-5], use), "% of used frames")
    return out


def face_rows(out_dir, lab, info):
    from . import preprocess_face as F
    from .report import NOT_MEASURABLE
    folder = F.out_folder(out_dir)
    cf = folder / f"face_aus_{lab}.csv"
    d = F.load_person(out_dir, lab)
    if d is None or not cf.exists():
        return []
    raw, cl = d["au"], pd.read_csv(cf)
    method = d["method"]
    thr = float((info.get("settings") or {}).get("present", {}).get("thr", 0.5))
    log = bool((info.get("settings") or {}).get("log", {}).get("on"))
    found = raw["face_found"].fillna(0).to_numpy() == 1 if "face_found" in raw else np.ones(len(raw), bool)
    stt = cl["status"].to_numpy().astype(str)
    used = (stt == "ok") | np.char.endswith(stt, "+filled")
    rows = [("frames used", round(100.0 * found.mean(), 1), round(100.0 * used.mean(), 1), "% of analysed frames",
             "raw: face found; cleaned: left after the steps")]
    skip = NOT_MEASURABLE.get(method, set())
    for a in F.au_columns(d):
        if a in skip or a not in cl:
            continue
        r, c = raw[a].to_numpy(float), cl[a].to_numpy(float)
        rows.append((f"{a} average", _mean(np.where(found, r, np.nan)), _mean(c), F.SCALE.get(method, ""),
                     "cleaned values are log-transformed (step 10)" if log else ""))
        with np.errstate(invalid="ignore"):
            rp = _pct(r >= thr, found & np.isfinite(r))
            cp = _pct(cl[f"{a}_on"].to_numpy(float) == 1, np.isfinite(c)) if f"{a}_on" in cl else _pct(c >= thr, np.isfinite(c))
        rows.append((f"{a} present", rp, cp, f"% of frames at {thr:g} or more", ""))
    if not log:                                  # patterns put each person's AUs on their own scale
        from .patterns import set_for
        rules = set_for(_rules(out_dir), lab)
        rau = raw[["frame", "time_s"] + [a for a in F.au_columns(d) if a not in skip]].copy()
        cau = cl[["frame", "time_s"] + [a for a in F.au_columns(d) if a not in skip and a in cl]].copy()
        try:
            pthr = thr if (info.get("settings") or {}).get("present", {}).get("on", True) else None
            rp = _patterns(rau, method, rules, found & rau.drop(columns=["frame", "time_s"]).notna().any(axis=1).to_numpy(), pthr)
            cp = _patterns(cau, method, rules, used & cau.drop(columns=["frame", "time_s"]).notna().any(axis=1).to_numpy(), pthr)
            for k in rp:
                rows.append((k, rp[k][0], cp.get(k, (None,))[0], rp[k][1], "pattern set: " + str(rules.get("name", ""))))
        except Exception as e:                   # patterns are optional in this table
            rows.append(("expression patterns", None, None, "", f"not computed: {e}"))
    from .patterns import INFANT_NOTE, infant_unreliable
    out = []
    for m, r, c, u, n in rows:
        key = m.split(" ")[0] if m.startswith("AU") else m.split(" pattern")[0].replace("-like", "")
        if m != "frames used" and infant_unreliable(lab, key):
            n = (n + "; " if n else "") + INFANT_NOTE
        out.append(dict(person=lab, part="face", measure=m, raw=r, cleaned=c, unit=u, note=n))
    return out


def body_rows(out_dir, lab, info):
    from . import preprocess as P
    folder = P.out_folder(out_dir)
    cf = folder / f"body_movement_{lab}.csv"
    d = P.load_person(out_dir, lab)
    if d is None or not cf.exists() or not np.isfinite(d["unit"]):
        return []
    cfg = P.merge(info.get("settings"))
    raw_cfg = P.upto(cfg, 0)
    raw_cfg["measure"], raw_cfg["scale"] = cfg["measure"], cfg["scale"]
    _, mr, _ = P.process_person(d["points"], d["hands"], d["unit"], d["model"], raw_cfg)
    mc = pd.read_csv(cf)
    unit = P.units(cfg)
    rows = []
    for r in [c for c in mc.columns if c not in ("frame", "time_s", "extreme_in")]:
        if r not in mr:
            continue
        rv, cv = mr[r].to_numpy(float), mc[r].to_numpy(float)
        rows.append((f"{r.replace('_', ' ')} movement, average", _mean(rv), _mean(cv), unit, ""))
        rows.append((f"{r.replace('_', ' ')}, frames with a value", round(100.0 * float(np.isfinite(rv[1:]).mean()), 1),
                     round(100.0 * float(np.isfinite(cv[1:]).mean()), 1), "% of analysed frames", ""))
    return [dict(person=lab, part="body", measure=m, raw=r, cleaned=c, unit=u, note=n) for m, r, c, u, n in rows]


def write(out_dir, labels):
    """(Re)write the side-by-side table from whatever has been cleaned. Returns the table."""
    from . import preprocess as P
    from . import preprocess_face as F
    finfo, binfo = F.saved_info(out_dir), P.saved_info(out_dir)
    rows = []
    for lab in labels:
        if finfo:
            rows += face_rows(out_dir, lab, finfo)
        if binfo:
            rows += body_rows(out_dir, lab, binfo)
    t = pd.DataFrame(rows, columns=["person", "part", "measure", "raw", "cleaned", "unit", "note"])
    if len(t):
        r, c = pd.to_numeric(t["raw"], errors="coerce"), pd.to_numeric(t["cleaned"], errors="coerce")
        t.insert(5, "change", (c - r).round(4))
    folder = P.out_folder(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    t.to_csv(folder / FILE, index=False)
    return t
