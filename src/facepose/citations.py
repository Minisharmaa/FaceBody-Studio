"""
citations.py — the published work behind each method a run used, for the "How to cite" section of the results
README and its ready-made methods sentence. Keep in step with docs/references.md (the full list with reasons).
"""
from __future__ import annotations

from pathlib import Path

# key: (short citation for a sentence, full reference, licence / terms of use)
REFS = {
    "facepose": ("FaceBody Studio", "Sharma, M. (2026). FaceBody Studio (Version {version}) [Computer software]. "
                 "https://github.com/Minisharmaa/FaceBody-Studio", ""),
    "mediapipe": ("Lugaresi et al., 2019", "Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., "
                  "Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. "
                  "(2019). MediaPipe: A framework for building perception pipelines. arXiv:1906.08172.",
                  "Apache License 2.0"),
    "blazepose": ("Bazarevsky et al., 2020", "Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F., & "
                  "Grundmann, M. (2020). BlazePose: On-device real-time body pose tracking. arXiv:2006.10204.",
                  "Apache License 2.0 (MediaPipe)"),
    "facemesh": ("Kartynnik et al., 2019", "Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Grundmann, M. (2019). "
                 "Real-time facial surface geometry from monocular video on mobile GPUs. arXiv:1907.06724.",
                 "Apache License 2.0 (MediaPipe)"),
    "turrisi": ("Turrisi et al., 2026", "Turrisi, R., Iacono Isidoro, S., Bruschetta, R., Famà, F., Campisi, A., "
                "Aiello, S., Cusimano, G., Ruta, L., Pioggia, G., & Tartarisco, G. (2026). Blendshape features meet "
                "action units: a clinical mapping for enhancing facial expression analysis. Computers in Human "
                "Behavior Reports, 101125. https://doi.org/10.1016/j.chbr.2026.101125", ""),
    "ctoraq": ("CToraq, 2024", "CToraq (2024). Defining emotions using action point via MediaPipe. Stackademic "
               "(blog). https://blog.stackademic.com/defining-emotions-using-auction-point-via-mediapipe-c1aec5db1991",
               ""),
    "openface": ("Baltrušaitis et al., 2018", "Baltrušaitis, T., Zadeh, A., Lim, Y. C., & Morency, L.-P. (2018). "
                 "OpenFace 2.0: Facial behavior analysis toolkit. 13th IEEE International Conference on Automatic "
                 "Face & Gesture Recognition (FG 2018), 59-66.",
                 "Academic or non-commercial use only (OpenFace licence); cite this paper"),
    "pyfeat": ("Cheong et al., 2023", "Cheong, J. H., Jolly, E., Xie, T., Byrne, S., Kenney, M., & Chang, L. J. "
               "(2023). Py-Feat: Python facial expression analysis toolbox. Affective Science, 4, 781-796.",
               "MIT licence (code); its models have their own terms"),
    "openpose": ("Cao et al., 2021", "Cao, Z., Hidalgo, G., Simon, T., Wei, S.-E., & Sheikh, Y. (2021). OpenPose: "
                 "Realtime multi-person 2D pose estimation using part affinity fields. IEEE Transactions on Pattern "
                 "Analysis and Machine Intelligence, 43(1), 172-186.",
                 "Non-commercial research use only (OpenPose licence); cite this paper"),
    "vitpose": ("Xu et al., 2022", "Xu, Y., Zhang, J., Zhang, Q., & Tao, D. (2022). ViTPose: Simple vision transformer "
                "baselines for human pose estimation. Advances in Neural Information Processing Systems 35 "
                "(NeurIPS 2022).", "Apache License 2.0 (code)"),
    "hands": ("Zhang et al., 2020", "Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., "
              "& Grundmann, M. (2020). MediaPipe Hands: On-device real-time hand tracking. arXiv:2006.10214.",
              "Apache License 2.0 (MediaPipe)"),
    "snoek": ("Snoek et al., 2023", "Snoek, L., Jack, R. E., Schyns, P. G., Garrod, O. G. B., Mittenbühler, M., "
              "Chen, C., Oosterwijk, S., & Scholte, H. S. (2023). Testing, explaining, and exploring models of facial "
              "expressions of emotions. Science Advances, 9, eabq8421.", ""),
    "emfacs": ("Friesen & Ekman, 1983", "Friesen, W. V., & Ekman, P. (1983). EMFACS-7: Emotional Facial Action "
               "Coding System. Unpublished manual, University of California, San Francisco.", ""),
    "matsumoto": ("Matsumoto et al., 2008", "Matsumoto, D., Keltner, D., Shiota, M. N., O'Sullivan, M., & Frank, M. "
                  "(2008). Facial expressions of emotion. In M. Lewis, J. M. Haviland-Jones, & L. F. Barrett (Eds.), "
                  "Handbook of Emotions (3rd ed., pp. 211-234). Guilford Press.", ""),
    "barrett": ("Barrett et al., 2019", "Barrett, L. F., Adolphs, R., Marsella, S., Martinez, A. M., & Pollak, S. D. "
                "(2019). Emotional expressions reconsidered: Challenges to inferring emotion from human facial "
                "movements. Psychological Science in the Public Interest, 20(1), 1-68.", ""),
    "fujiwara": ("Fujiwara & Yokomitsu, 2021", "Fujiwara, K., & Yokomitsu, K. (2021). Video-based tracking approach "
                 "for nonverbal synchrony: A comparison of Motion Energy Analysis and OpenPose. Behavior Research "
                 "Methods, 53(6), 2700-2711.", ""),
}

TRACKING_NAMES = {"pose_landmarker_full.task": "Balanced", "pose_landmarker_heavy.task": "Accurate",
                  "pose_landmarker_lite.task": "Fast"}
FACE = {"openface": ("OpenFace 2.0", ["openface"]),
        "mediapipe": ("MediaPipe Face Landmarker blendshapes mapped to AUs", ["facemesh", "turrisi"]),
        "landmarks": ("distances between MediaPipe face landmarks", ["facemesh", "ctoraq"]),
        "pyfeat": ("Py-Feat", ["pyfeat"])}
BODY = {"MediaPipe": ("MediaPipe Pose", ["blazepose"]), "OpenPose (BODY_25)": ("OpenPose (BODY_25)", ["openpose"]),
        "ViTPose-Base": ("ViTPose-Base", ["vitpose"])}


def _cite(keys):
    return "; ".join(REFS[k][0] for k in keys)


def for_run(summary, method, rules, version):
    """(keys used, methods sentence) for one run. method = AU method key or "none" (Face off)."""
    mods = {"face": True, "body": True, **(summary.get("modules") or {})}
    st = summary.get("settings") or {}
    track = TRACKING_NAMES.get(Path(str(st.get("pose_model", ""))).name, "Balanced")
    keys = ["facepose", "mediapipe", "blazepose"]
    n = len(summary.get("labels") or [])
    fps, per_s = summary.get("fps"), summary.get("analysed_per_second")
    rate = (f"every frame ({fps:g} per second)" if fps and per_s and float(per_s) >= float(fps) - 0.01
            else f"{float(per_s):g} frames per second" if per_s else "")
    s = [f"Videos were analysed with FaceBody Studio version {version}"
         + (f" at {rate}" if rate else "") + ". "
         + f"{'Each person was' if n > 1 else 'The person was'} tracked with MediaPipe Pose ({track}; "
         + f"{_cite(['mediapipe', 'blazepose'])})."]
    if mods["face"] and method in FACE:
        name, k = FACE[method]
        keys += k
        s.append(f"Facial action units were estimated from each person's face crop with {name} ({_cite(k)}).")
        rname = str(rules.get("name", ""))
        pk, pname = ((["matsumoto"], "Matsumoto prototypes") if "Matsumoto" in rname else
                     (["emfacs"], "EMFACS prototype combinations") if "EMFACS" in rname else ([], ""))
        if rules.get("builtin") and pk:
            keys += pk + ["snoek", "barrett"]
            s.append(f"Expression patterns (AU configurations, not felt emotions; {REFS['barrett'][0]}) were scored "
                     f"with the {pname} ({_cite(pk)}, as tabulated by {REFS['snoek'][0]}) on AUs scaled to each "
                     f"person's own range.")
        else:
            keys.append("barrett")
            s.append(f"Expression patterns (AU configurations, not felt emotions; {REFS['barrett'][0]}) were scored "
                     f"with a user-defined set of AU combinations (\"{rules.get('name', 'own set')}\"; see "
                     f"pattern_rules.json).")
    if mods["body"]:
        bname, bk = BODY.get(str(summary.get("body_model", "MediaPipe")), BODY["MediaPipe"])
        keys += [k for k in bk if k not in keys]
        hands = bool(summary.get("hands_found_pct"))
        if hands:
            keys.append("hands")
        keys.append("fujiwara")
        s.append(f"Body points came from {bname} ({_cite(bk)})"
                 + (f", hand points from MediaPipe Hands ({REFS['hands'][0]})" if hands else "")
                 + f"; movement of each body region was computed as the frame-to-frame speed of its points in "
                   f"the person's own body size per second ({REFS['fujiwara'][0]}).")
    s.append("Frames were included according to the quality filter recorded in quality_summary.json.")
    return keys, " ".join(s)


def html_section(summary, method, rules, version, esc):
    keys, sentence = for_run(summary, method, rules, version)
    rows = "".join(
        f"<tr><td>{esc(REFS[k][0])}</td><td>{esc(REFS[k][1].format(version=version))}</td>"
        f"<td>{esc(REFS[k][2])}</td></tr>" for k in dict.fromkeys(keys))
    return f"""<h2>9. How to cite</h2>
<p>FaceBody Studio is built on the published tools below. Please cite the ones this run used, and keep to their terms of
use (OpenFace and OpenPose are free for academic, non-commercial use only).</p>
<h3>A sentence for your methods section</h3>
<div class="card">{esc(sentence)}</div>
<p>Check and adapt it: it is filled in from this run's settings.</p>
<h3>References used by this run</h3>
<table><tr><th>Cite as</th><th>Reference</th><th>Terms of use</th></tr>{rows}</table>
"""
