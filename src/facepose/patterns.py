"""
patterns.py — facial expression patterns from action units ("anger-like pattern", ...).

A pattern set is a list of named patterns; each pattern has one or more alternative AU combinations:

    anger-like: 4+5|7 ; 4+5+7+23|24
    duchenne smile: 6+12

"+" = together, "|" = either AU, ";" = another combination for the same pattern. A combination's score is the
mean of its parts (a part with "|" takes the stronger AU); a pattern's score is its best-matching combination.

AUs are first put on each person's own scale (activation 0-1): 0 = the person's usual (median) value in this
video, 1 = their strong values (95th percentile), from usable frames only. So a resting frown or a high
resting value of one AU does not count as a pattern, and methods with different AU scales become comparable.

These are AU configurations, not measures of what a person feels (Barrett et al., 2019). The built-in
sets are Friesen & Ekman's EMFACS prototypes and major variants, and Matsumoto et al.'s (2008) prototypes,
both as tabulated by Snoek et al. (2023, Science Advances 9:eabq8421, Table 1).
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

EMFACS = {
    "name": "EMFACS combinations (Friesen & Ekman)",
    "builtin": True,
    "threshold": 0.5,
    "patterns": {
        "happiness": ["12", "6+12"],
        "surprise": ["1+2+5+26|27", "1+2+5", "1+2+26|27", "5+26|27"],
        "fear": ["1+2+4", "1+2+4+5+20+25|26|27", "1+2+4+5+25|26|27", "1+2+4+5", "1+2+5+25|26|27",
                 "5+20+25|26|27", "5+20"],
        "anger": ["4+5+7+10+22+23+25|26", "4+5+7+10+23+25|26", "4+5+7+17+23|24", "4+5+7+23|24", "4+5|7", "17+24"],
        "sadness": ["1+4", "1+4+11|15", "1+4+15+17", "6+15", "11+17"],
        "disgust": ["9|10", "9|10+17", "9|10+16+25|26"],
    },
    "source": "Friesen & Ekman EMFACS prototypes and major variants, as tabulated in Snoek et al. (2023), "
              "Science Advances 9:eabq8421, Table 1 (single-AU variants kept only for happiness (12) and "
              "disgust (9|10)).",
}
MATSUMOTO = {
    "name": "Matsumoto et al. (2008) prototypes",
    "builtin": True,
    "threshold": 0.5,
    "patterns": {
        "happiness": ["6+12"],
        "surprise": ["1+2+5", "1+2+5+25|26"],
        "fear": ["1+2+4+5+20", "1+2+4+5+20+25|26"],
        "anger": ["4+5|7+22+23+24"],
        "sadness": ["1+15", "1+4+15", "1+15+17", "1+4+15+17"],
        "disgust": ["9|10", "9|10+25|26"],
    },
    "source": "Matsumoto, Keltner, Shiota, O'Sullivan & Frank (2008), Facial expressions of emotion, in Handbook of "
              "Emotions (3rd ed.), as tabulated in Snoek et al. (2023), Science Advances 9:eabq8421, Table 1. "
              "Optional AUs are written as alternative combinations. The anger prototype needs AU22, AU23 and "
              "AU24, which only the landmark method measures.",
}
BUILTIN = [EMFACS, MATSUMOTO]
# Infants (by name): the same patterns are scored, but only smile-related values are validated in infants
# (AU12 alone AUC .86, Zaharieva 2024; AU6 and AU12 kappa >= .75 with Infant AFAR, Ahn 2023). Adult-trained AU
# models are poor on other infant AUs (OpenFace AU4 below chance, Onal Ertugrul 2022), and infants' fear, anger,
# disgust and sadness faces are not specific to those emotions (Camras & Shutter 2010; Oster et al. 1992).
INFANT_NAMES = re.compile(r"infant|baby|babies|newborn", re.I)
INFANT_VALID = {"AU06", "AU12", "duchenne", "happiness"}
INFANT_NOTE = ("not validated in infants: only smile-related values (AU6, AU12, Duchenne smile, happiness-like) are "
               "reliable for infants")


def is_infant(label):
    return bool(INFANT_NAMES.search(str(label or "")))


def infant_unreliable(label, name):
    """True when this value (an AU code, 'duchenne' or a pattern name) is not validated for this infant."""
    key = str(name).split(":", 1)[-1].replace("_like", "").replace("-like", "")
    return is_infant(label) and key not in INFANT_VALID


# Absolute presence: a combination counts only where each of its AUs is present by the method's own scale
# (OpenFace intensity >= 0.5 = just below FACS level A, as in the AU-present step; Py-Feat probability >= 0.5;
# MediaPipe blendshape >= 0.2, as in the results summary). Landmark AUs use their own AUxx_present column.
PRESENT = {"openface": 0.5, "pyfeat": 0.5, "mediapipe": 0.2, "landmarks": 0.5}


def set_for(rule_set, label):
    """The pattern set used for one person (the same set for everyone; kept as a hook)."""
    return rule_set

# AUs each face method measures (for the editor and for checking rules)
METHOD_AUS = {
    "openface": ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU12", "AU14", "AU15", "AU17",
                 "AU20", "AU23", "AU25", "AU26", "AU45"],
    "mediapipe": ["AU01", "AU02", "AU04", "AU05", "AU07", "AU12", "AU14", "AU15", "AU17", "AU20",
                  "AU24", "AU26", "AU28", "AU45"],
    "landmarks": ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU12", "AU13", "AU14", "AU15",
                  "AU16", "AU17", "AU18", "AU20", "AU22", "AU23", "AU24", "AU25", "AU26", "AU27", "AU28",
                  "AU38", "AU43", "AU45"],
    "pyfeat": ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU11", "AU12", "AU14", "AU15",
               "AU17", "AU20", "AU23", "AU24", "AU25", "AU26", "AU28", "AU43"],
}
METHOD_NOTES = {"mediapipe": "MediaPipe's AU06 and AU09 never activate, and its AU10 follows an open mouth rather than "
                             "a raised upper lip, so these three are left out."}
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9 _-]{0,40}$")


def au_code(token):
    """'4' / '04' / 'AU4' / 'au04' -> 'AU04'; None when not an AU number."""
    t = token.strip().upper().removeprefix("AU")
    return f"AU{int(t):02d}" if t.isdigit() and 0 < int(t) < 100 else None


def parse_text(text):
    """Editor text -> ({pattern: [combination, ...]}, [problems]). One line per pattern: 'name: combo ; combo'."""
    patterns, problems = {}, []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            problems.append(f"Line {n}: write 'name: AUs', e.g. 'happiness: 6+12'.")
            continue
        name, _, rest = line.partition(":")
        name = name.strip()
        if not _NAME.match(name):
            problems.append(f"Line {n}: the name '{name}' should start with a letter (letters, digits, spaces, - _).")
            continue
        combos = []
        for c in rest.split(";"):
            c = c.strip().replace(" ", "")
            if not c:
                continue
            parts = c.split("+")
            bad = [t for p in parts for t in p.split("|") if au_code(t) is None]
            if bad:
                problems.append(f"Line {n}: '{', '.join(bad)}' is not an AU number.")
                continue
            combos.append("+".join("|".join(str(int(au_code(t)[2:])) for t in p.split("|")) for p in parts))
        if combos:
            if name in patterns:
                problems.append(f"Line {n}: '{name}' appears twice; its combinations were joined.")
            patterns.setdefault(name, []).extend(combos)
    return patterns, problems


def slug(name):
    """Pattern name -> column-safe name ('social smile' -> 'social_smile')."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower() or "pattern"


def to_text(rule_set):
    return "\n".join(f"{name}: {' ; '.join(combos)}" for name, combos in rule_set["patterns"].items())


def _parts(combo):
    return [[au_code(t) for t in p.split("|")] for p in combo.split("+")]


def check(rule_set, method):
    """For one face method: {pattern: [usable combinations]} and readable notes on what cannot be used."""
    have = set(METHOD_AUS.get(method, []))
    usable, notes = {}, []
    for name, combos in rule_set["patterns"].items():
        ok = []
        for c in combos:
            parts = _parts(c)
            missing = sorted({a for p in parts for a in p if a not in have})
            if all(any(a in have for a in p) for p in parts):
                ok.append(c)                          # an unmeasured AU inside an "|" choice is simply skipped
            else:
                notes.append(f"{name}: {c} cannot be used ({', '.join(missing)} not available with this method).")
        if ok:
            usable[name] = ok
        else:
            notes.append(f"{name}: no combination can be measured with this method; it is left out.")
    return usable, notes


def activation(au, usable_rows):
    """AU table -> each AU on the person's own 0-1 scale (median -> 95th percentile of usable frames)."""
    out = {}
    for a in [c for c in au.columns if re.fullmatch(r"AU\d\d", c)]:
        v = pd.to_numeric(au[a], errors="coerce")
        ref = v[usable_rows].dropna()
        if len(ref) < 10:
            continue
        lo, hi = float(np.median(ref)), float(np.percentile(ref, 95))
        if hi - lo <= 1e-9:
            continue                              # this AU never moved for this person: no information
        out[a] = ((v - lo) / (hi - lo)).clip(0, 1)
    return pd.DataFrame(out, index=au.index)


def scores(act, usable_patterns, present=None):
    """Pattern scores 0-1 per frame (best-matching combination). With `present` (True where an AU is present on
    the method's own scale), a combination scores 0 unless every part has a present AU."""
    res = {}
    for name, combos in usable_patterns.items():
        best = None
        for c in combos:
            cols, ok = [], None
            for p in _parts(c):
                alt = [a for a in p if a in act.columns]
                if not alt:
                    cols = None
                    break
                cols.append(act[alt].max(axis=1))
                if present is not None:
                    pa = [a for a in alt if a in present.columns]
                    here = present[pa].any(axis=1) if pa else pd.Series(False, index=act.index)
                    ok = here if ok is None else (ok & here)
            if cols is None:
                continue
            s = pd.concat(cols, axis=1).mean(axis=1)
            if ok is not None:
                s = s.where(ok | s.isna(), 0.0)
            best = s if best is None else np.fmax(best, s)
        if best is not None:
            res[name] = best
    return pd.DataFrame(res, index=act.index)


def presence(au, method, thr=None):
    """True where each AU is present on the method's own scale (see PRESENT)."""
    thr = PRESENT.get(method, 0.5) if thr is None else float(thr)
    out = {}
    for a in [c for c in au.columns if re.fullmatch(r"AU\d\d", c)]:
        if method == "landmarks" and f"{a}_present" in au:
            out[a] = pd.to_numeric(au[f"{a}_present"], errors="coerce") == 1
        else:
            out[a] = pd.to_numeric(au[a], errors="coerce") >= thr
    return pd.DataFrame(out, index=au.index)


def pattern_table(au, method, rule_set, usable_rows, face_found, present_thr=None):
    """face_patterns table: frame, time_s, face_found, '<name>_like' scores, top_pattern, top_score.
    A combination counts only where each of its AUs is present (absolute); its score is the strength of the
    AUs on the person's own scale."""
    usable, notes = check(rule_set, method)
    have = METHOD_AUS.get(method)
    if have:                                      # AUs a method outputs but that are not trustworthy are not used
        au = au.drop(columns=[c for c in au.columns if re.fullmatch(r"AU\d\d", c) and c not in have])
    act = activation(au, usable_rows)
    if act.empty:
        notes = notes + ["Too few usable face frames (at least 10 needed) to put this person's AUs on their own "
                         "scale, so no pattern scores."]
    sc = scores(act, usable, presence(au, method, present_thr))
    out = pd.DataFrame({"frame": au.frame, "time_s": au.time_s, "face_found": face_found.astype(int)})
    for name in sc.columns:
        out[f"{slug(name)}_like"] = sc[name].where(face_found == 1).round(4)
    thr = float(rule_set.get("threshold", 0.5))
    if len(sc.columns):
        top_score = sc.max(axis=1)
        top = sc.fillna(-1).idxmax(axis=1)
        out["top_pattern"] = np.where(face_found == 1, np.where(top_score >= thr, top, "no clear pattern"), "")
        out["top_score"] = top_score.where(face_found == 1).round(4)
    else:
        out["top_pattern"], out["top_score"] = "", np.nan
    return out, notes


def save_rules(path, rule_set, method, notes):
    path.write_text(json.dumps({**rule_set, "method": method, "checks": notes}, indent=2), encoding="utf-8")


def load_user_sets(prefs):
    try:
        sets = json.loads(prefs.value("pattern_sets", "") or "[]")
        return [s for s in sets if isinstance(s, dict) and s.get("patterns")]
    except Exception:
        return []


def save_user_sets(prefs, sets):
    prefs.setValue("pattern_sets", json.dumps([s for s in sets if not s.get("builtin")]))
