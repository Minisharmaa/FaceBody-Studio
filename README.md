<p align="center"><img src="user_docs/images/facebody_studio_logo.png" alt="FaceBody Studio logo" width="160"></p>

# FaceBody Studio

**Free, no-code software for analysing faces and bodies in video, for behavioural researchers.**

FaceBody Studio runs established, published tools (MediaPipe, OpenFace, Py-Feat, OpenPose, ViTPose) from one window.
You load your videos, say who is who, and get frame-by-frame files with facial action units, expression patterns,
head pose, body points and body movement for each person, plus a guide that explains every column. It handles one
person or two (for example a mother and her infant), runs on your own computer and never uploads your videos.

> **Status:** version 1.0. Replies to questions and bug reports may be slow until February 2027.

![FaceBody Studio](user_docs/images/01_main_window.png)

## What FaceBody Studio adds

FaceBody Studio does not bring new models; it runs published ones and gives exactly the numbers they give on
their own. What it adds is what a study of one or two people needs around them, without code:

- **Who is who, for face and body together.** With two people, each person's face and body are linked to the
  name you choose and kept on that person through the video, by body size and clothing rather than screen side.
  You confirm the names before analysis. On 17 public two-person videos the names stayed right throughout in 10
  (two of these had one misplaced face box), and one more was put right by the check before analysis. In the other six
  the names went wrong for part of the video. The automatic step had trouble mainly when one body
  covered the other (a piggyback, a parent lying over a child), in heads-only close-ups, or when someone left the
  picture with a moving camera; for those moments you exclude the stretches in the crop review, and they are
  left out of both the face and the body results. See the [user guide](user_docs/USER_GUIDE.md#12-how-accurate-is-it).
- **A check you can see and repeat.** Before faces are measured you can look at each person's face crop, frame
  by frame, move a box, and leave frames out (of the face and, when cleaning, the body results). Every decision
  is saved with the results.
- **Face and body of both people on one clock**, frame by frame, ready for synchrony analysis.
- **Cleaning with published settings, written up for you:** a methods paragraph, references and a script that
  repeats the cleaning exactly.

## What it does

**Face**
- Action units (AUs) frame by frame, with a choice of method: **MediaPipe** (built in, fast), **OpenFace 2.2**
  (intensity 0-5 and presence), **Py-Feat** (probabilities, plus its own emotion model), and an
  **experimental landmark method** (FaceBody Studio's own measure from MediaPipe face points; not validated against FACS
  coding).
- Head pose (turn, up-down, tilt) and, with OpenFace, gaze.
- **Expression patterns** such as "happiness-like" or "surprise-like", scored from published AU combinations
  (EMFACS by default, or Matsumoto et al. 2008, or your own). They describe facial configurations, not what a
  person feels.

**Body**
- Body points with **MediaPipe** (33 points; Fast, Balanced or Accurate), **OpenPose** (BODY_25) or **ViTPose**,
  and optionally **hands** (21 points per hand).
- **Movement per body region** (head, torso, each arm, hand and leg, whole body, fingers), in body sizes per
  second so values do not depend on camera distance.

**People and videos**
- One person, or two people kept apart through the whole video by body size and clothing; a who-is-who check
  before analysis, with your own names.
- Batches of videos, a quality check for each video (frame rate, brightness, sharpness, face size), and a live
  camera tab that records with a clock time for every frame (to line up with fNIRS, EEG or other recordings).
- **Crop review:** check and correct each person's face crop, by 2-second stretch or frame by frame.

**Cleaning (Preprocessing tab)**
- Raw results keep everything the models found. Cleaning happens in a separate step, with 12 face steps and
  12 body steps (unsure frames, head turns, jumps, short gaps, smoothing and more). The recommended steps follow
  published studies, and each step can be switched on or off. Frames you excluded in the crop review are left out of the body
  results too.
- A table of every summary number raw and cleaned side by side, a ready-made methods sentence with references,
  and a stand-alone Python script that rebuilds the cleaned files.

**Results**
- One folder per video and run, with CSV files (one row per analysed frame), a summary table and
  `README_results.html` explaining every file and column. Plots under the video, and an overlay video export.

## Is it accurate?

FaceBody Studio does not invent new models; it runs published ones. We checked that it gives **exactly** what each tool
gives when run on its own with the same input (every AU, body point and hand point matched), and that every
cleaning step does exactly what its written rule says (checked with separate code). We also tested posed
expressions (RAVDESS) and who-is-who on 17 public two-person videos.

The tools themselves have limits, and you should know them:
- All face methods were trained on adults. For infants, only smile-related values (AU6, AU12, smile patterns) are
  supported by research, and MediaPipe often misses infant faces: use OpenFace or Py-Feat.
- On posed faces, happiness-like is reliable with every method; disgust- and surprise-like are fair with
  OpenFace; fear-, anger- and sadness-like are weak.
- The landmark AU method is experimental.

More detail: section 12 of the [user guide](user_docs/USER_GUIDE.md#12-how-accurate-is-it). What each feature takes from which
paper: [`docs/references.md`](docs/references.md).

## Installation (Windows 10 or 11, 64-bit)

There are two downloads with the same app, in the **Releases** section of the project's GitHub page. Choose one:

| Download | Size | Internet during installation |
|---|---|---|
| `FaceBody_Studio-1.0-windows.zip` | about 85 MB | yes, once: it downloads about 500 MB of libraries |
| `FaceBody_Studio-1.0-windows-offline.zip` | about 560 MB | no |

1. Unzip the download where you want to keep the app (for example your Documents folder). You get a folder
   **FaceBody Studio**.
2. In that folder, double-click **Install FaceBody Studio.bat**. A window shows the steps; wait until it says the
   installation is finished (a few minutes, or up to 20 minutes on a slow connection). No administrator rights
   are needed. If Windows says it protected your PC, choose *More info*, then *Run anyway*: the installer is a plain
   text script that you can open in Notepad to read.
3. Start FaceBody Studio from the new icon on your desktop (there is also one in the folder).

The app runs from that folder, so keep it where it is. Everything it needs, including its own copy of Python, is
inside the folder, and nothing else on the computer is changed. If the installation stops, the window says why
and the details are in `logs\install_log.txt`. **To remove FaceBody Studio**, delete the folder and the desktop
icon.

The basic app (MediaPipe face and body, hands, live camera, preprocessing) works straight away. The other tools
are optional add-ons:

| Add-on | How to get it | Why it is not in the zip |
|---|---|---|
| **OpenFace 2.2** | Download from the [OpenFace releases page](https://github.com/TadasBaltrusaitis/OpenFace/releases), unzip it into the FaceBody Studio folder and run its `download_models.ps1` once. FaceBody Studio finds it by itself. | Its licence allows academic, non-commercial use and does not allow others to redistribute it. |
| **OpenPose** (needs an NVIDIA graphics card) | Download the GPU version from the [OpenPose releases page](https://github.com/CMU-Perceptual-Computing-Lab/openpose/releases) into the FaceBody Studio folder. | Same reason as OpenFace. |
| **Py-Feat** | Double-click **Add Py-Feat** in the `add-ons` folder (about 3 GB, needs internet). It gets its own Python environment inside the FaceBody Studio folder. | Some of its pretrained models have their own terms. |
| **ViTPose** | Double-click **Add ViTPose** in the `add-ons` folder (about 3 GB with PyTorch, needs internet). | Size only. |

**Computer:** 16 GB of memory or more is recommended. An NVIDIA graphics card makes ViTPose and Py-Feat several
times faster and is needed for OpenPose. As a rough guide, a 10-minute two-person video at 30 frames per second
takes about half an hour with MediaPipe and 1.5 hours with ViTPose on a mid-range laptop; analysing fewer frames
per second shortens this.

## Running from the source code

This repository holds the code and documents. It does not hold the MediaPipe model files, OpenFace, OpenPose or the
demo videos. With Python 3.13: `pip install -r requirements-lock.txt`, put MediaPipe's `face_landmarker.task`,
`pose_landmarker_lite.task`, `pose_landmarker_full.task`, `pose_landmarker_heavy.task` and `hand_landmarker.task` in a folder
named `models`, then `python run_demo.py`.

## Getting started

See [`QUICK_START.md`](user_docs/QUICK_START.md) for your first analysis in about ten minutes (three short demo videos are
included in the `demo videos` folder, so you can learn the app before using participant data), and
the user guide for every option: [`USER_GUIDE.md`](user_docs/USER_GUIDE.md).

## Privacy

Everything runs on your computer. Videos and results are not uploaded anywhere. The internet is used only to
install: the installer fetches the app's libraries once, and the optional add-ons download their tools. The app's
log (`logs\app_log.txt`) records the steps and any error, never pictures or measurements, and stays on your
computer.

## How to cite

If you use FaceBody Studio in your work, please cite it **and the tools you used**. There is no paper to cite yet, so
please cite the software itself:

> Sharma, M. (2026). *FaceBody Studio* (Version 1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25787602

The same reference is in [`CITATION.cff`](CITATION.cff). For the tools, each run's `README_results.html` has a "How to cite" section listing exactly the tools that run used, with a
ready-made methods sentence.

## Licence

Copyright (c) 2026 Mini Sharma. FaceBody Studio is free for noncommercial use, including research and teaching at
universities and public research organisations, under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). You may
read, change and share the code under the same terms. For commercial use, please ask the author.

The tools FaceBody Studio runs keep their own
licences; see [`THIRD_PARTY_NOTICES.md`](user_docs/THIRD_PARTY_NOTICES.md). OpenFace and OpenPose are for non-commercial
research only.

## Questions and bugs

See [`REPORTING_BUGS.md`](user_docs/REPORTING_BUGS.md). What is in this version: [release notes](user_docs/RELEASE_NOTES_v1.0.md).

## Author

Mini Sharma.
