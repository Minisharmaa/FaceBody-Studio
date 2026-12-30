# Third-party notices

FaceBody Studio runs other people's tools. Each keeps its own licence, and using FaceBody Studio means agreeing to the terms of
the tools you use. This file lists them, says which are included in the FaceBody Studio download and which you install
yourself, and points to their full licence texts. Please also cite the tools you use (each run's
`README_results.html` has a "How to cite" section).

Licences change; always check the tool's own page. Last checked: 24 November 2026.

## Included in the FaceBody Studio download, or fetched by its installer

The download contains Python and the MediaPipe model files. With the small download, the installer fetches the
other libraries from the Python Package Index (PyPI). The offline download contains them, unmodified, in the folder
`wheels`. The texts of the GPL and LGPL, and where to get the source code of the parts under them, are in the folder
`third_party_licences`.

| Component | Used for | Licence | Source |
|---|---|---|---|
| MediaPipe (Google) and its model files `face_landmarker.task`, `pose_landmarker_{lite,full,heavy}.task`, `hand_landmarker.task` | face mesh and blendshapes, body points, hands, tracking | Apache License 2.0 | https://github.com/google-ai-edge/mediapipe |
| OpenCV (`opencv-python`) | reading and writing video, drawing | Apache License 2.0 | https://opencv.org |
| PySide6 / Qt for Python | the window and controls | GNU LGPL v3 (used unmodified, as separate libraries you can replace) | https://doc.qt.io/qtforpython |
| NumPy, pandas, SciPy | calculations and tables | BSD 3-Clause | https://numpy.org, https://pandas.pydata.org, https://scipy.org |
| Matplotlib | plots | Matplotlib licence (PSF-based, permissive) | https://matplotlib.org |
| Python | runs the app | Python Software Foundation Licence | https://www.python.org |
| sounddevice (with PortAudio) | recording sound in the live camera tab | MIT Licence | https://python-sounddevice.readthedocs.io |
| imageio-ffmpeg (with the FFmpeg program) | joining sound and picture in camera recordings | imageio-ffmpeg: BSD 2-Clause; FFmpeg 7.1 ("essentials" build by gyan.dev): GNU GPL v3, run as a separate program | https://github.com/imageio/imageio-ffmpeg, https://ffmpeg.org |

## Installed by you (optional add-ons, not included)

| Component | Used for | Licence | Why it is not included |
|---|---|---|---|
| **OpenFace 2.2** (Baltrušaitis et al., Carnegie Mellon University) | AUs, head pose, gaze | OpenFace Software Licence Agreement: academic or non-profit organisation, non-commercial research use only. It also asks you to respect the licences of dlib, OpenBLAS, OpenCV and the datasets its models were trained on. Commercial licences from CMU. | The licence does not allow others to distribute it. Download it yourself from https://github.com/TadasBaltrusaitis/OpenFace and accept its licence. |
| **OpenPose** (Cao et al., Carnegie Mellon University) | body points (BODY_25) | OpenPose Licence: academic or non-profit organisation, non-commercial research use only; no redistribution; the OpenPose and CMU names may not be used without permission. | Same as OpenFace. Download it yourself from https://github.com/CMU-Perceptual-Computing-Lab/openpose. |
| **Py-Feat** (Cheong et al.) | AUs and emotion probabilities | Code: MIT Licence. Its README says pretrained weights, third-party code and datasets have separate terms, and some permissions are still unresolved. | To leave the choice, and the model terms, with you. Installed from its official source: https://github.com/cosanlab/py-feat |
| **ViTPose-Base** (`usyd-community/vitpose-base-simple`, Xu et al.) via Hugging Face Transformers and PyTorch | body points | Model: Apache License 2.0. Transformers: Apache License 2.0. PyTorch: BSD-style licence. | Size (about 0.3 GB model plus PyTorch); downloaded on first use. |

## Demo videos (included)

| Data | Licence |
|---|---|
| Three shortened 720p copies of Pexels videos 7437107, 8046966 and 5977460, in the `demo videos` folder, for learning the app | [Pexels licence](https://www.pexels.com/license/); credits in `demo videos/About the demo videos.txt`. The people shown do not endorse FaceBody Studio. |

## Data used only to test FaceBody Studio (not included)

| Data | Licence |
|---|---|
| RAVDESS (Livingstone & Russo, 2018), actors 01 and 02 | CC BY-NC-SA 4.0 |
| Other stock video clips from Pexels used in tests (listed in `docs/references.md`) | Pexels licence |

## Methods taken from publications

Rules, thresholds and pattern tables taken from published studies (for example the EMFACS and Matsumoto
expression tables, and the cleaning steps) are listed with their references in `docs/references.md`.
