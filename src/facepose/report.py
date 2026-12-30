"""
report.py — reader-friendly outputs written after every analysis:

    summary.csv              one row per person, values ready for statistics
    expressions_<person>.csv expression estimates from AU combinations (labelled as estimates)
    results_guide.html       what every file and column means, with how-to examples
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from .layout import RunDir, as_dir, wpath

import numpy as np
import pandas as pd

from .au_methods import AU_NAMES

# Prototypical AU combinations (EMFACS-style; Ekman & Friesen). Used only for estimates.
EXPRESSIONS = {
    "happiness": ["AU06", "AU12"],
    "sadness": ["AU01", "AU04", "AU15"],
    "surprise": ["AU01", "AU02", "AU05", "AU26"],
    "fear": ["AU01", "AU02", "AU04", "AU05", "AU20", "AU26"],
    "anger": ["AU04", "AU05", "AU07", "AU23"],
    "disgust": ["AU09", "AU15", "AU17"],
}
# When is an AU counted as "active" (for % of time and episodes)
ACTIVE = {"mediapipe": ("value >= 0.2", lambda v: v >= 0.2),
          "landmarks": ("AUxx_present = 1 (calibrated presence threshold, or 3 robust SDs from the person's "
                        "neutral face when uncalibrated)", lambda v: v >= 0.5),
          "pyfeat": ("probability >= 0.5", lambda v: v >= 0.5),
          "openface": ("intensity >= 1 (on the 0-5 scale)", lambda v: v >= 1.0)}
NOT_MEASURABLE = {"mediapipe": {"AU06", "AU09", "AU23"}}   # flat or absent in our tests / mapping
MOVING = 1.0      # hand speed above 1 upper-arm length per second counts as "moving"


def _episodes(active: pd.Series, times: pd.Series, min_s=0.3):
    """Number of continuous bouts of activity lasting at least min_s seconds."""
    a = active.fillna(False).astype(bool).to_numpy()
    t = times.to_numpy()
    n, start = 0, None
    for i, on in enumerate(a):
        if on and start is None:
            start = t[i]
        if (not on or i == len(a) - 1) and start is not None:
            end = t[i] if on else t[i - 1]
            n += (end - start) >= min_s
            start = None
    return int(n)


def to_unit(values, method):
    """AU values on a common 0-1 scale (only for expression estimates)."""
    return values / 5.0 if method == "openface" else values


def write_reports(out_dir, labels):
    out_dir = as_dir(out_dir)
    summary = json.loads((out_dir / "summary.json").read_text())
    info = json.loads((out_dir / "au_info.json").read_text()) if (out_dir / "au_info.json").exists() else {}
    method = info.get("method", "mediapipe")
    rule_text, is_active = ACTIVE.get(method, ACTIVE["mediapipe"])
    mods = {"face": True, "body": True, **(summary.get("modules") or {})}
    if not mods["face"]:
        method = "none"
    from .patterns import EMFACS, pattern_table, save_rules, set_for, slug
    rf = out_dir / "pattern_rules.json"
    try:
        rules = json.loads(rf.read_text()) if rf.exists() else dict(EMFACS)
    except ValueError:
        rules = dict(EMFACS)
    pattern_notes = []
    rows = []
    for lab in labels:
        pose = pd.read_csv(out_dir / f"pose_{lab}.csv")
        face = pd.read_csv(out_dir / f"face_{lab}.csv")
        meas = pd.read_csv(out_dir / f"measures_{lab}.csv")
        au = pd.read_csv(out_dir / f"au_{lab}.csv") if (out_dir / f"au_{lab}.csv").exists() else None
        def step(t):                              # frame step from the whole span: time_s is rounded to 1 ms
            t = np.asarray(t, float)
            return float((t[-1] - t[0]) / (len(t) - 1)) if len(t) > 1 else 0.0
        dt = step(pose.time_s)
        r = {"person": lab, "video": summary["video"], "au_method": method,
             "body_model": summary.get("body_model", "MediaPipe"),
             "analysed_seconds": summary["analysed_seconds"], "frames_analysed": len(pose)}
        if mods["body"]:
            r["body_found_pct"] = round(100 * pose.detected.mean(), 1)
        if mods["face"]:
            # the chosen face method's own 'face found' (OpenFace and Py-Feat find faces MediaPipe misses, and
            # the other way round); its own time step, as Py-Feat may score fewer frames than were analysed
            if au is not None and "face_found" in au and len(au):
                found = au.face_found.fillna(0).to_numpy() == 1
                dt_f = step(au.time_s) if len(au) > 1 else dt
            else:
                found, dt_f = face.detected.fillna(0).to_numpy() == 1, dt
            r["face_found_pct"] = round(100 * float(found.mean()), 1)
            r["face_measurable_seconds"] = round(float(found.sum()) * dt_f, 1)
        else:
            au = None
        if mods["body"] and "hand_speed" in meas:
            hs = meas.hand_speed
            r["hand_speed_mean"] = round(float(hs.mean()), 3)
            r["hand_moving_pct"] = round(100 * float((hs > MOVING).sum() / max(1, hs.notna().sum())), 1)
        if mods["body"] and "torso_speed" in meas:
            r["torso_speed_mean"] = round(float(meas.torso_speed.mean()), 3)
        if mods["body"]:
            try:
                r["movement_unit"] = json.loads((out_dir / f"movement_unit_{lab}.json").read_text())["unit"]
            except (OSError, ValueError, KeyError):
                pass
            for c in [c for c in meas.columns if c.startswith("move_")]:
                r[f"{c}_mean"] = round(float(meas[c].mean()), 3) if meas[c].notna().any() else None
                r[f"{c}_seen_pct"] = round(100 * float(meas[c].notna().mean()), 1)
        for c in ("head_yaw", "head_pitch"):
            if mods["face"] and c in meas:
                r[f"{c}_mean_deg"] = round(float(meas[c].mean()), 1)
        if au is not None:
            ok = au.face_found == 1
            for a in sorted(c for c in au.columns if c.startswith("AU") and len(c) == 4):
                if a in NOT_MEASURABLE.get(method, set()):
                    continue
                v = au.loc[ok, a]
                if v.notna().sum() == 0:
                    continue
                pres = f"{a}_present" if method == "landmarks" and f"{a}_present" in au else None
                act = (au[pres] == 1) if pres else is_active(au[a])
                r[f"{a}_mean"] = round(float(v.mean()), 3)
                r[f"{a}_active_pct"] = round(100 * float(act[ok].mean()), 1)
                if pres and f"{a}_level" in au and au.loc[ok, f"{a}_level"].fillna("").astype(str).str.len().gt(0).any():
                    lv = au.loc[ok & act, f"{a}_level"].fillna("").astype(str)
                    r[f"{a}_marked_or_more_pct"] = round(100 * float(lv.isin(["C", "D", "E"]).sum() / max(1, ok.sum())), 1)
                if a == "AU12":
                    r["AU12_episodes"] = _episodes(act.where(ok, False), au.time_s)
                    r["AU12_episodes_per_min"] = round(r["AU12_episodes"] / max(1e-6, r["face_measurable_seconds"] / 60), 2)
            # expression patterns ("anger-like" ...) on the person's own AU scale, from usable frames
            qf = out_dir / f"quality_{lab}.csv"
            usable_rows = ok.copy()
            if qf.exists():
                qq = pd.read_csv(qf).set_index("frame").usable_face.reindex(au.frame).fillna(0).values == 1
                usable_rows = ok & qq
            au_p = au.drop(columns=[c for c in NOT_MEASURABLE.get(method, set()) if c in au])
            pt, pnotes = pattern_table(au_p, method, set_for(rules, lab), usable_rows, au.face_found.fillna(0))
            for c in [c for c in au.columns if c.startswith("emotion_")]:      # Py-Feat's own emotion model
                pt["pyfeat_" + c] = au[c].where(ok).round(4)
            pt.to_csv(out_dir / f"patterns_{lab}.csv", index=False)
            pattern_notes = pnotes
            use = ok & usable_rows
            for c in [c for c in pt.columns if c.endswith("_like")]:
                v = pt.loc[use, c]
                if v.notna().any():
                    r[f"{c}_mean"] = round(float(v.mean()), 3)
                    r[f"{c}_top_pct"] = round(100 * float((pt.loc[use, "top_pattern"].map(slug) == c[:-5]).mean()), 1)
            if "top_pattern" in pt and use.any():
                r["no_clear_pattern_pct"] = round(100 * float((pt.loc[use, "top_pattern"] == "no clear pattern").mean()), 1)
            for c in [c for c in pt.columns if c.startswith("pyfeat_emotion_")]:
                r[f"{c}_mean"] = round(float(pt.loc[use, c].mean()), 3) if use.any() else None
        if mods["face"]:
            r["pattern_set"] = set_for(rules, lab).get("name", "custom")
        rows.append(r)
    table = pd.DataFrame(rows)
    qs = out_dir / "quality_summary.json"                 # usable-frame columns survive a rewrite
    if qs.exists():
        try:
            people = json.loads(qs.read_text()).get("people", {})
            if mods["face"]:
                table["usable_face_pct"] = table.person.map(lambda p: people.get(p, {}).get("usable_face_pct"))
            if mods["body"]:
                table["usable_body_pct"] = table.person.map(lambda p: people.get(p, {}).get("usable_body_pct"))
        except ValueError:
            pass
    table.to_csv(out_dir / "summary.csv", index=False)
    if mods["face"]:
        save_rules(rf, rules, method, pattern_notes)
    (out_dir / "results_guide.html").write_text(_guide(out_dir, labels, summary, info, method, rule_text, table),
                                                encoding="utf-8")
    return table


# ------------------------------------------------------------------- the guide
def _guide(out_dir, labels, summary, info, method, rule_text, table):
    L = list(labels) if len(labels) > 1 else [labels[0], labels[0]]   # one-person videos reuse the name
    esc = html.escape
    mods = {"face": True, "body": True, **(summary.get("modules") or {})}
    off = [n for n, k in (("Face analysis (action units, expressions, head angles)", "face"),
                          ("Body analysis (movement measures)", "body")) if not mods[k]]
    off_note = (f'<div class="card"><b>Switched off for this run:</b> {esc("; ".join(off))}. The sections about '
                'it below do not apply. Body tracking still ran, because it keeps who is who.</div>') if off else ""
    au_cols = info.get("aus", [])
    missing = NOT_MEASURABLE.get(method, set())
    try:
        prules = json.loads((out_dir / "pattern_rules.json").read_text())
    except (OSError, ValueError):
        prules = {"name": "", "patterns": {}, "checks": []}
    expr_rows = "".join(f"<tr><td><b>{esc(n)}-like</b></td><td>{esc(' ; '.join(c))}</td></tr>"
                        for n, c in prules.get("patterns", {}).items())
    pattern_checks = "".join(f"<li>{esc(n)}</li>" for n in prules.get("checks", [])) or "<li>All patterns can be measured with this method.</li>"
    pattern_set = esc(prules.get("name", ""))
    pattern_thr = prules.get("threshold", 0.5)
    pyfeat_note = ("<p><b>Py-Feat's own emotion model</b> (columns <code>pyfeat_emotion_…</code>): ResMaskNet's "
                   "probabilities for anger, disgust, fear, happiness, sadness, surprise and neutral, trained on photos of "
                   "adults. On a posed test recording it matched the posed expression better than AU rules for anger and "
                   "disgust, but not for fear or surprise.</p>") if method == "pyfeat" else ""
    au_rows = "".join(f"<tr><td><code>{a}</code></td><td>{esc(AU_NAMES.get(a, ''))}</td>"
                      f"<td>{'<span class=warn>not measurable with this method</span>' if a in missing else ''}</td></tr>"
                      for a in au_cols)
    cov_rows = "".join(f"<tr><td>{esc(l)}</td><td>{summary['coverage'][l]['body_pct']}%</td>"
                       f"<td>{summary['coverage'][l]['face_pct']}%</td></tr>" for l in L)
    summary_cols = "".join(f"<tr><td><code>{esc(c)}</code></td><td>{esc(_describe_summary_col(c, rule_text))}</td></tr>"
                           for c in table.columns)
    notes = "".join(f"<li>{esc(n)}</li>" for n in info.get("notes", []))
    scale = esc(info.get("scale", ""))
    mname = esc(info.get("method_name", method))
    files = [
        ("summary.csv", "One row per person. The quickest place to start: values ready for statistics (see table below)."),
        (f"au_{L[0]}.csv, au_{L[1]}.csv", f"Facial action units for every analysed frame ({mname})."),
        (f"patterns_{L[0]}.csv, …", "Expression patterns per frame (e.g. anger-like, 0-1) and the strongest pattern."),
        (f"measures_{L[0]}.csv, …", "Smile, mouth, brow, blink, head angles and movement speed per frame."),
        (f"pose_{L[0]}.csv, …", "The 33 body points per frame (x, y in pixels; visibility 0-1)."),
        (f"face_{L[0]}.csv, …", "Face box, head angles and the 52 MediaPipe blendshapes per frame."),
        ("flagged_frames.csv", "Frames where the app was unsure who was who, and why."),
        (f"crops_{L[0]}.csv, …", "Each person's face crop per frame (centre, size, from the face or the body pose), "
                                  "the warning flags, and your review decisions (status: auto, approved, edited, "
                                  "excluded). Every face method used these crops."),
        ("crop_review.json", "Whether the crops were reviewed, and how many frames were approved, edited or excluded."),
        (f"face_{L[0]}_tracking.csv, …", "Faces found during tracking, kept for reference; face_<person>.csv holds the "
                                         "faces found on the reviewed crops."),
        ("summary.json / au_info.json", "Settings, coverage, method and scale (for the methods section of a paper)."),
    ]
    new = isinstance(out_dir, RunDir)
    if new:                                      # results layout 1: researchers' files in results\
        files = [
            ("summary.csv", "One row per person. The quickest place to start: values ready for statistics (see table below)."),
            (f"face_aus_{L[0]}.csv, …", f"Facial action units for every analysed frame ({mname})."),
            (f"face_patterns_{L[0]}.csv, …", "Expression patterns per frame (e.g. anger-like, 0-1), the strongest "
                                              "pattern, and Py-Feat's own emotion model when Py-Feat was used."),
            (f"head_pose_{L[0]}.csv, …", "Head turn (yaw), up-down (pitch) and tilt (roll) in degrees per frame."),
            (f"body_movement_{L[0]}.csv, …", "Torso and hand speed per frame (only when Body was on)."),
            (f"body_points_{L[0]}.csv, …", "The 33 body points per frame used for movement (only when Body was on)."),
            ("README_results.html", "This guide."),
            ("run_settings.json, summary.json, au_info.json (one folder up)",
             "Every setting of this run, coverage, the method and its scale (for the methods section of a paper)."),
            ("work (folder, one folder up)", "The method's own working files (for checking, not for analysis)."),
            ("tracking (folder, in the video's results folder)", "Who is who, face and body positions and the face "
             "crops (with your review decisions), shared by every run that used the same tracking. Its name is in "
             "run_settings.json."),
            ("index.json (in the video's results folder)", "A map of every run and each person's result files, "
             "for scripts and for the app's later features."),
        ]
    file_rows = "".join(f"<tr><td><code>{esc(a)}</code></td><td>{esc(b)}</td></tr>" for a, b in files)
    from .engine import BODY_REGIONS, REGION_NAMES
    region_rows = "".join(f"<tr><td><code>move_{r}</code> ({REGION_NAMES.get(r, r)})</td><td>"
                          f"{', '.join(str(i) for i in pts)}</td></tr>" for r, pts in BODY_REGIONS.items())
    py_block = (f"""<pre>import pandas as pd
a = pd.read_csv("au_{esc(L[0])}.csv")
a = a[a.face_found == 1]
print(a.AU12.describe())   # how much smiling, frame by frame</pre>
""" if len(labels) == 1 else f"""<pre>import pandas as pd
a = pd.read_csv("au_{esc(L[0])}.csv"); b = pd.read_csv("au_{esc(L[1])}.csv")
both = a.merge(b, on="frame", suffixes=("_{esc(L[0])}", "_{esc(L[1])}"))   # same moments side by side
both = both[(both.face_found_{esc(L[0])} == 1) &amp; (both.face_found_{esc(L[1])} == 1)]
print(both["AU12_{esc(L[0])}"].corr(both["AU12_{esc(L[1])}"]))   # do they smile together?</pre>
<p>For synchrony analyses, line the two people up on <code>frame</code> (as above) and use only frames where both
faces were found.</p>
""")
    second = f" and <b>{esc(L[1])}</b> (green)" if len(labels) > 1 else ""
    from . import __version__
    from .citations import html_section
    from .patterns import EMFACS
    try:
        cite_rules = json.loads((out_dir / "pattern_rules.json").read_text())
    except (OSError, ValueError):
        cite_rules = dict(EMFACS)
    try:
        try:
            ver = json.loads((out_dir / "run_settings.json").read_text()).get("app_version") or __version__
        except (OSError, ValueError):
            ver = __version__
        cite_block = html_section(summary, method, cite_rules, ver, esc)
    except Exception:                       # the README must still be written
        cite_block = ""
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>How to read these results</title>
<style>
 body {{ font-family: "Segoe UI", Inter, Arial, sans-serif; color:#1f2328; background:#f6f7f9; margin:0; line-height:1.55 }}
 main {{ max-width: 920px; margin: 0 auto; padding: 28px 18px 60px }}
 h1 {{ font-size: 26px; margin: 0 0 4px }} h2 {{ font-size: 19px; margin: 34px 0 8px; border-bottom: 1px solid #e3e6ea; padding-bottom: 4px }}
 h3 {{ font-size: 15px; margin: 20px 0 6px }}
 .sub {{ color:#57606a; margin-bottom: 18px }}
 .card {{ background:white; border:1px solid #e3e6ea; border-radius:10px; padding:14px 18px; margin:12px 0 }}
 table {{ border-collapse: collapse; width: 100%; font-size: 14px; background:white }}
 th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid #eef0f2; vertical-align: top }}
 th {{ background:#f3f5f8; font-weight:600 }}
 code {{ background:#f0f2f5; padding:1px 5px; border-radius:4px; font-size: 13px }}
 pre {{ background:#0f1720; color:#e6edf3; padding:12px 14px; border-radius:8px; overflow-x:auto; font-size:13px }}
 .warn {{ color:#b3261e; font-weight:600 }} .ok {{ color:#1a7f37; font-weight:600 }}
 .pill {{ display:inline-block; background:#e8f0fe; color:#1a4fb4; border-radius:12px; padding:2px 10px; font-size:13px; margin-right:6px }}
</style></head><body><main>
<h1>How to read these results</h1>
<div class="sub">Video <b>{esc(summary['video'])}</b> · people: <b>{esc(L[0])}</b> (orange){second} ·
analysed {summary['analysed_seconds']} s · AU method: <b>{mname}</b></div>

{off_note}<div class="card"><b>In one minute.</b> Open <code>summary.csv</code>: one row per person with numbers you can use
directly (for example how much of the time each person smiled). Everything else is the frame-by-frame detail behind
those numbers. Each row of a frame-by-frame file is one analysed moment of the video; <code>time_s</code> is the time
in seconds, and rows with the same <code>frame</code> in different files describe the same moment, so the two
people can be lined up directly.</div>

<h2>1. How good is this recording?</h2>
<p>Check these first. A face found in less than about half of the frames means facial results describe only part of
the interaction (usually because the person turned away).</p>
<table><tr><th>Person</th><th>Body found</th><th>Face found</th></tr>{cov_rows}</table>
<p>Frames marked uncertain: <b>{summary['flagged_frames']}</b> (listed in <code>flagged_frames.csv</code>; shown as a
red bar in the app). The file says why for each frame: either one person's data was left empty rather than risk mixing
up the two people, or a person was found again after being lost.</p>

<h2>2. Files in this folder</h2>
<table><tr><th>File</th><th>What it contains</th></tr>{file_rows}</table>

<h2>3. summary.csv, column by column</h2>
<table><tr><th>Column</th><th>Meaning</th></tr>{summary_cols}</table>

<h3>Raw data: nothing is cleaned here</h3>
<p>The files in this folder are raw: every frame and body point the models found, with the models' own
confidence scores (for example <code>openface_confidence</code>, and visibility for body points). No frame or point
is removed, so you can see what the models gave. Clean the data in the app's <b>Preprocessing</b> tab: choose the
steps (unsure frames, head turn, face too small, uncertain identity, jumps, gaps and more; the recommended ones are
ticked), press Apply, and the cleaned files, the settings, the references and a Python script of the exact steps
are written to the <code>preprocessed</code> folder. Report those settings in your methods. Averages in summary.csv
are from the raw data.</p>

<h2>4. Action units (<code>au_&lt;person&gt;.csv</code>)</h2>
<p><span class="pill">{mname}</span> Scale: <b>{scale}</b></p>
<p>Each row is one analysed frame. <code>face_found</code> = 1 means this person's face was measured in that frame;
when it is 0 the AU cells are empty or should be ignored. AU columns are named by their FACS number:</p>
<table><tr><th>Column</th><th>Facial movement</th><th></th></tr>{au_rows}</table>
<h3>About this method</h3><ul>{notes}</ul>
<p><b>Comparing methods:</b> values from different AU methods are on different scales and are not interchangeable.
Use one method for a whole study, and report which one (it is stored in <code>au_info.json</code>).</p>

<h2>5. Expression patterns (<code>patterns_&lt;person&gt;.csv</code>)</h2>
<p>Each column <code>&lt;name&gt;_like</code> (0-1) says how closely the face matches an AU combination, for example an
<b>anger-like pattern</b>. AUs are first put on the person's own scale (0 = their usual value in this video, 1 = their
strong values), so a resting frown does not count. A pattern scores its best-matching combination; "+" means
together, "|" either AU. <code>top_pattern</code> is the strongest pattern, or <b>no clear pattern</b> when none reaches
{pattern_thr}. These are <b>facial configurations, not measures of what the person feels</b> (Barrett et al., 2019,
Psychological Science in the Public Interest); for most research questions, analyse the AUs themselves.</p>
<p><b>Infants.</b> All AUs and patterns are given for infants too, but only smile-related values (AU6, AU12, the
Duchenne smile and the happiness-like pattern) are validated in infants (Zaharieva et al., 2024; Ahn et al., 2023).
AU models trained on adults are poor on other infant AUs (Onal Ertugrul et al., 2022), and infants' fear, anger, disgust
and sadness faces are not specific to those emotions (Camras &amp; Shutter, 2010). Treat the other values as not
reliable for infants. A pattern counts only in frames where all its AUs are present.</p>
<p><b>Each person is scored on their own.</b> With two people, the same pattern set and AU method are used for both,
but each person's AUs are scaled to their own usual face, using only the frames where their face was found (at least 10 are
needed; with fewer, that person gets no pattern scores). Two things follow:</p>
<ul><li><b>Scores are relative to the person.</b> 0.8 means "strong for this person", not "stronger than the other
person". Use pattern scores for when patterns happen (for example, both people at the same moment); to compare how
much two people moved, use the AU values in <code>face_aus</code>.</li>
<li><b>The scale depends on what the person usually does.</b> If someone smiles through most of the video, smiling
becomes their usual face and their happiness-like scores come out lower. With short or one-sided clips, check the
AU values too.</li></ul>
<p>Pattern set: <b>{pattern_set}</b> (change it, or write your own, in the app: Results tab, <i>Expression patterns…</i>;
the set used is saved in <code>pattern_rules.json</code>).</p>
<table><tr><th>Pattern</th><th>AU combinations</th></tr>{expr_rows}</table>
<p>With this AU method:</p><ul>{pattern_checks}</ul>
{pyfeat_note}

<h2>6. Movement (<code>measures_&lt;person&gt;.csv</code>)</h2>
<table><tr><th>Column</th><th>Meaning</th></tr>
<tr><td><code>smile</code>, <code>mouth_open</code>, <code>brow_raise</code>, <code>eye_blink</code></td><td>MediaPipe blendshapes (0-1) for these movements, available with every method.</td></tr>
<tr><td><code>head_yaw</code>, <code>head_pitch</code>, <code>head_roll</code></td><td>Head turn left-right, up-down and tilt, in degrees (0 = facing the camera).</td></tr>
<tr><td><code>hand_speed</code>, <code>torso_speed</code></td><td>How fast the wrists / shoulders move, in <b>upper-arm lengths per second</b>. Using the person's own arm length as the unit makes adults and children comparable. Above {MOVING:g} counts as "moving" in summary.csv.</td></tr>
<tr><td><code>move_&lt;region&gt;</code></td><td>Movement of one body region, frame by frame (a time series on the same
clock as the face files): the average frame-to-frame speed of the region's points that were seen in both frames, in
upper-arm lengths per second, with a median over about 0.2 s to remove one-frame jumps. Empty = none of the
region's points was seen (not the same as still). The unit is measured once per person on the tracking points, so
it is the same whichever body model gave the points. When the elbows are hardly ever seen it is the person's torso
length (shoulder centre to hip centre) and, in head-and-shoulders views, their shoulder width;
<code>movement_unit</code> in summary.csv says which. <b>The unit does not change synchrony</b> (correlation and
coherence compare the shape of two time series, not their size); it matters when comparing amounts of movement
between people or videos. Regions and the body points used are listed below.</td></tr></table>
<table><tr><th>Region</th><th>Body points (MediaPipe numbers)</th></tr>{region_rows}</table>
<p>Left and right are the person's own sides. Arm and hand share the wrist. Points a body model does not have are
skipped: with ViTPose, a hand is its wrist only and a leg is knee and ankle; OpenPose has no hand points.
<code>whole_body</code> averages whichever points were seen, so when the legs are hidden it is mostly head, torso
and arms. In summary.csv, <code>move_&lt;region&gt;_seen_pct</code> says how often each region was seen.</p>
<p><b>Hands (body model "Balanced + hands"):</b> <code>hand_points_&lt;person&gt;.csv</code> has MediaPipe's 21 hand
points for each side (<code>&lt;side&gt;_h0</code> wrist, h1-h4 thumb, h5-h8 index, h9-h12 middle, h13-h16 ring,
h17-h20 little finger; video pixels) and <code>&lt;side&gt;_found</code>. A hand is given to the person whose body wrist
is nearest. <code>move_left_fingers</code> / <code>move_right_fingers</code> are finger movement within the hand (the
wrist's own movement taken away), same unit; empty when the hand was not found. Small hands in wide shots may be
missed.</p>
<p><b>Check before use:</b> tracking jitter adds a small movement even when someone is still (in our webcam test
about 0.04-0.06 upper-arm lengths per second for head and torso). Hidden body parts (legs under a table, a hand
behind the infant) are sometimes guessed by the body model and then look like movement, so look at the video
for regions with low <code>seen_pct</code> or surprising values. Movement towards or away from the camera is barely
seen, and a moving camera adds movement to everyone. For synchrony, analyse every frame or at least 15 per
second. Movement from body points follows the approach of Fujiwara &amp; Yokomitsu (2021, Behavior Research
Methods), who found it gave the same synchrony results as frame differencing of pixels (Motion Energy Analysis).</p>

<h2>7. Using the data</h2>
<h3>Excel or SPSS</h3>
<p>Open <code>summary.csv</code> for one value per person. For a time course, open an <code>au_</code> file, filter
<code>face_found</code> = 1, and average a column over time windows (for example every 10 s using <code>time_s</code>).</p>
<h3>R</h3>
<pre>library(readr); library(dplyr)
au &lt;- read_csv("au_{esc(L[0])}.csv") |&gt; filter(face_found == 1)
au |&gt; mutate(window = floor(time_s / 10) * 10) |&gt;
  group_by(window) |&gt; summarise(smile = mean(AU12, na.rm = TRUE))</pre>
<h3>Python</h3>
{py_block}
<h2>8. Things to keep in mind</h2>
<ul>
<li>Results depend on camera angle: faces seen from the side are often not measured, and joints hidden under a table are guesses (drawn faint in the app; visibility below 0.5 in <code>pose_</code> files).</li>
<li>AU methods were developed mainly on adult faces; values for infants and young children are less certain.</li>
<li>Report in your methods section: the app version, the AU method and its scale, the frames analysed per second and the body model (all in <code>summary.json</code>).</li>
<li>Cite the tools this run used and keep to their terms of use: see section 9 for the references and a ready-made methods sentence.</li>
</ul>
{cite_block}
</main></body></html>"""
    if new:                                      # the published file names of results layout 1
        for a, b in (('"au_', '"face_aus_'), ("<code>au_&lt;person&gt;.csv</code>", "<code>face_aus_&lt;person&gt;.csv</code>"),
                     ("<code>au_</code>", "<code>face_aus_</code>"),
                     ("<code>patterns_&lt;person&gt;.csv</code>", "<code>face_patterns_&lt;person&gt;.csv</code>"),
                     ("<code>measures_&lt;person&gt;.csv</code>",
                      "<code>head_pose_&lt;person&gt;.csv</code>, <code>body_movement_&lt;person&gt;.csv</code>"),
                     ("<code>pose_</code> files", "<code>body_points_</code> files"),
                     ("<code>flagged_frames.csv</code>", "<code>flagged_frames.csv</code> (in the tracking folder)"),
                     ("all in <code>summary.json</code>", "all in <code>run_settings.json</code> and <code>summary.json</code>, one folder up")):
            page = page.replace(a, b)
    return page


def _describe_summary_col(c, rule_text):
    fixed = {
        "person": "The name given to this person in the app.",
        "video": "The analysed video file.",
        "au_method": "Which AU method produced the AU values.",
        "body_model": "Which model gave the body points (MediaPipe, OpenPose or ViTPose).",
        "analysed_seconds": "Length of video analysed, in seconds.",
        "frames_analysed": "Number of analysed frames (rows in the frame-by-frame files).",
        "body_found_pct": "Percentage of analysed frames in which this person's body was found.",
        "face_found_pct": "Percentage of analysed frames in which this person's face was measured.",
        "face_measurable_seconds": "Seconds of video in which the face was measured (the base for facial percentages).",
        "hand_speed_mean": "Average hand speed, in upper-arm lengths per second.",
        "hand_moving_pct": f"Percentage of time the hands were moving (speed above {MOVING:g} upper-arm length per second).",
        "torso_speed_mean": "Average speed of the shoulders, in upper-arm lengths per second (overall body movement).",
        "movement_unit": "Body-size unit of all movement values, measured on the tracking points: the person's "
                         "typical upper-arm length; torso length when the elbows were hardly ever seen; shoulder "
                         "width in head-and-shoulders views.",
        "head_yaw_mean_deg": "Average head turn left/right in degrees (0 = facing the camera).",
        "head_pitch_mean_deg": "Average head tilt up/down in degrees.",
        "AU12_episodes": "Number of separate smiles (AU12 active for at least 0.3 s).",
        "AU12_episodes_per_min": "Smiles per minute of measurable face time.",
    }
    if c in fixed:
        return fixed[c]
    if c.startswith("move_"):
        from .engine import REGION_NAMES
        reg, _, kind = c[5:].rpartition("_")
        if kind == "pct":
            reg = reg.rsplit("_", 1)[0]
        name = REGION_NAMES.get(reg, reg).lower()
        if c.endswith("_seen_pct"):
            return f"Percentage of analysed frames in which the {name} was seen (base of its movement values)."
        return f"Average movement of the {name}, in upper-arm lengths per second, over frames where it was seen."
    if c.endswith("_active_pct"):
        a = c[:4]
        return f"Percentage of measurable face time in which {a} ({AU_NAMES.get(a, '')}) was active ({rule_text})."
    if c.endswith("_marked_or_more_pct"):
        a = c[:4]
        return (f"Percentage of measurable face time in which {a} ({AU_NAMES.get(a, '')}) reached FACS-style level C "
                "(marked) or stronger (calibrated landmark AUs only).")
    if c.endswith("_mean") and c.startswith("AU"):
        a = c[:4]
        return f"Average {a} ({AU_NAMES.get(a, '')}) over frames where the face was measured, on the method's own scale."
    if c.endswith("_estimate_mean"):
        return f"Average {c.split('_')[0]} expression estimate (0-1; see section 5)."
    if c.endswith("_like_mean"):
        return f"Average {c[:-10]}-like pattern score over frames with a face (raw) (0-1; see section 5)."
    if c.endswith("_like_top_pct"):
        return f"Percentage of frames with a face (raw) in which the {c[:-13]}-like pattern was the strongest and clear."
    if c == "no_clear_pattern_pct":
        return "Percentage of frames with a face (raw) in which no pattern reached the threshold (see section 5)."
    if c == "pattern_set":
        return "The expression pattern set used (saved in pattern_rules.json)."
    if c.startswith("pyfeat_emotion_"):
        return f"Average probability of {c[15:-5]} from Py-Feat's own emotion model, over frames with a face (raw)."
    if c in ("usable_face_pct", "usable_body_pct"):
        return "Percentage of usable frames from the old quality filter (results made before 23 Nov 2026)."
    return ""
