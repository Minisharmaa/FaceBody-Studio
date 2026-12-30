<p align="center"><img src="images/facebody_studio_logo.png" alt="FaceBody Studio logo" width="120"></p>

# FaceBody Studio: user guide

This guide walks through FaceBody Studio in the order you will use it: install, open videos, say who is who,
check the face crops, analyse, read the results, clean them, and report them. For a ten-minute first try, see
[`QUICK_START.md`](QUICK_START.md). Every button and option in the app also explains itself when you rest the
mouse on it.

**Contents**

1. [What FaceBody Studio adds](#1-what-facebody-studio-adds)
2. [Install](#2-install)
3. [The window](#3-the-window)
4. [Analyse one video](#4-analyse-one-video)
5. [Who is who](#5-who-is-who)
6. [Check the face crops (Review crops)](#6-check-the-face-crops-review-crops)
7. [Read the results](#7-read-the-results)
8. [Clean the results (Preprocessing)](#8-clean-the-results-preprocessing)
9. [Analyse many videos (batch)](#9-analyse-many-videos-batch)
10. [Record with a camera (Live camera)](#10-record-with-a-camera-live-camera)
11. [Which face method and body model?](#11-which-face-method-and-body-model)
12. [How accurate is it?](#12-how-accurate-is-it)
13. [Limits](#13-limits)
14. [Settings, speed and privacy](#14-settings-speed-and-privacy)
15. [When something goes wrong](#15-when-something-goes-wrong)
16. [Reporting and citing](#16-reporting-and-citing)

---

## 1. What FaceBody Studio adds

FaceBody Studio does not bring new face or body models. It runs published ones (MediaPipe, OpenFace, Py-Feat,
OpenPose, ViTPose) and gives exactly the numbers they give when run on their own. What it adds is everything
around them that a behavioural study of one or two people needs, without writing code:

- **Who is who, for face and body together.** In a video of two people, the app links each person's face and
  body to the name you choose (Mother and Infant, Therapist and Client, any names) and keeps that name on the
  same person through the whole video, even when they sit close, lean towards each other, turn away or move
  around. It recognises people by their size and clothing, not by which side of the screen they are on. The
  established tools leave this to you: OpenFace numbers the faces it finds, but the numbers can change hands,
  and it gives no body. Before analysis, the app always shows you who it thinks is who, so you confirm or swap
  the names first.
- **A check you can see and repeat (Review crops).** Before the faces are measured, you can look at each
  person's face crop through the whole video, frame by frame, move a box that sits wrong, and leave out frames
  where, say, a hand covers the face. Every decision is saved with the results, so you and a reviewer can see
  exactly which frames were used.
- **Face and body of both people on one clock.** Action units, expression patterns, head angles, body points
  and movement per body region come out frame by frame on the same time line, ready for synchrony analysis.
- **Cleaning with published settings, written up for you.** Each cleaning step can be switched on or off,
  with the values published studies used. The app writes a methods paragraph, the references and a
  stand-alone Python script that repeats the cleaning exactly.

**How well does who-is-who work?** In typical recordings it works by itself, and where it cannot, you stay in
control. On 17 public two-person videos from Pexels (9 to 37 seconds; parent and child, two adults talking,
walking and dancing), the names stayed on the right people from start to end in 10, including people side-on,
turning away, leaning close or moving around. In one more, the app marked the video **check names**, so the
names were put right before analysis. In the other six, the names went wrong for part of the video. This happened in particular situations: when one
body covered the other (a piggyback, a child on a parent's shoulders, a parent lying over a child), in a close-up
showing only heads, and when one person walked out of the picture while the camera moved. People hiding each
other is a recognised hard case for tracking people in ordinary video (Zhang et al., 2019). For these moments you are not stuck with
the automatic answer: you confirm the names before analysis, and in **Review crops** you see each person's face
crop, can move a box to the right face, or exclude the overlapping stretches. What you exclude is left out of
the face results and, with the recommended Preprocessing setting, out of the body results too (section 8).
Details are in section 12.

## 2. Install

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

**Computer:** Windows 10 or 11, 16 GB of memory or more. An NVIDIA graphics card is optional: it makes ViTPose
and Py-Feat several times faster and is needed for OpenPose.

**Add-ons you install yourself.** MediaPipe (face and body) works straight away. The other tools have licences
that do not allow us to include them, or are large:

| Add-on | How | Notes |
|---|---|---|
| **OpenFace 2.2** | Download it from the [OpenFace releases page](https://github.com/TadasBaltrusaitis/OpenFace/releases), unzip it into the FaceBody Studio folder, then inside the OpenFace folder right-click `download_models.ps1` and choose *Run with PowerShell* once. | The app finds it by itself. If you keep it elsewhere, use **Locate OpenFace…** next to the face method. Academic, non-commercial licence. |
| **OpenPose** | Download the GPU version from the [OpenPose releases page](https://github.com/CMU-Perceptual-Computing-Lab/openpose/releases) into the FaceBody Studio folder. | Needs an NVIDIA graphics card. Academic, non-commercial licence. |
| **Py-Feat** | Double-click **Add Py-Feat** in the `add-ons` folder (about 3 GB, needs internet). It gets its own Python environment inside the FaceBody Studio folder. | The app finds it by itself; restart the app after adding it. The log is `logs\pyfeat_env_setup.txt`. |
| **ViTPose** | Double-click **Add ViTPose** in the `add-ons` folder (about 3 GB with PyTorch, needs internet). | Restart the app after adding it. The log is `logs\add_vitpose_log.txt`. |

**Time.** On our test laptop (Core i7, 32 GB, NVIDIA T2000), a 10-minute two-person video analysed at 30 frames
per second takes about half an hour with MediaPipe, 1.5 hours with ViTPose and 5 hours with OpenPose.
Analysing fewer frames per second shortens this in proportion.

## 3. The window

![The main window](images/01_main_window.png)

- **Left panel:** *One video* or *Batch*, the list of videos, the current video's details and progress, and the
  **People** box (how many people, and their names).
- **Above the video:** the analysis options (face method, body model, frames per second, length, crops, and
  what to analyse).
- **Under the video:** play controls, the display switches (**Face mesh**, **Skeleton**, **Names**,
  **AU values**) and **Plots…**. The switches change only the picture, never the numbers saved. The face drawn
  is always MediaPipe's face mesh, whichever method measured the action units.
- **Tabs:** *Analysis*, *Review crops*, *Results*, *Preprocessing* and *Live camera*.
- **?** (top right): open earlier results, open the results folder, how to read the results, About, and
  **Reset settings to defaults…**.

## 4. Analyse one video

1. Press **＋ Open videos**, or drop a video file onto the window. To learn the app, start with one of the
   three clips in the `demo videos` folder. As soon as a video is added, the app checks
   its quality (frame rate, steady timing, brightness, sharpness, face size, how often both people are seen)
   and marks it green, amber or red; rest the mouse on the mark for the reasons.
2. In **People**, choose **1 person** or **2 people (dyad)** and the names: a ready-made pair (Mother / Infant,
   Parent / Child, Therapist / Client, Teacher / Student, Person A / Person B) or your own. Each name keeps its
   colour in every video, plot and file.
3. Choose the options above the video:

   | Option | Choices | Default |
   |---|---|---|
   | **Face / AU method** | MediaPipe (built-in), OpenFace, Py-Feat, MediaPipe landmarks (experimental) | MediaPipe |
   | **Body model** | Balanced, Accurate (slower), Fast (preview), OpenPose (BODY_25), ViTPose-Base, Balanced + hands | Balanced |
   | **Frames analysed** | 30, 15, 10 or 5 per second | 10 |
   | **Length** | Whole video, First 30 s (try out), First 2 min, First 5 min | Whole video |
   | **Crops** | Review first, Automatic | |
   | **Analyse** | Face, Body | both on |

   Frames are picked by time, so videos recorded at 25 and 30 frames per second are analysed at the same rate.
   For synchrony, analyse at 15 frames per second or more. Turning **Face** off halves the time; turning
   **Body** off saves little, because body tracking still runs to keep who is who.
4. Press **▶ Analyse this video**. For two people, the app first shows who it thinks is who (section 5).
5. The video shows the frames being analysed, and the left panel shows the progress and the time left.
   **■ Stop** keeps what is done so far.
6. When it is done, play the video, drag the slider or click a plot to jump there. **Plots…** lets you choose
   up to six things to plot (any action unit, expression pattern, head angle or body movement); both people
   are drawn in their colours.

The analysis runs in three stages: **tracking** (who is who, body points and a face crop for each person in
every analysed frame), then the optional **crop review** (section 6), then **face analysis** on the crops with
the chosen method. With **Crops** set to *Automatic* the three run straight through.

## 5. Who is who

![Check who is who](images/02_who_is_who.png)

With two people, names go from left to right in the first frame where both are seen. If the names are an
adult and a child (Mother / Infant, Parent / Child and similar), the larger person gets the adult name when
the size difference is clear; otherwise the video is marked **check names**.

Before analysis starts, the **Check who is who** window shows the frame with the names drawn on. Press
**⇄ Swap names** if they are on the wrong people, then **Start analysing**. In a batch, the window shows every
video at once (section 9). Your choice, and whether you checked it, is saved with the results.

From then on, the app follows each person by their size and clothing, so the names stay put when people move
around and come close. It can lose track when one body covers the other (section 12). Frames where it was
unsure are listed in the results and can be removed in Preprocessing (*Remove uncertain identity*). Stretches
where the wrong face shows in **Review crops** can be excluded there; they are then left out of the face results,
and of the body results when you clean them (section 8).

## 6. Check the face crops (Review crops)

![Review crops, frame by frame](images/03_review_crops.png)

Set **Crops** to *Review first*. After tracking, the **Review crops** tab shows each person's face crop, one
picture per 2-second stretch. **Orange** stretches are ones the app is unsure about: the face was placed from
the body only, the other person's head was close, or the box jumped.

- Click a picture to see the whole frame large. Then:
  - **Approve (A)** if the box is right, **Exclude (X)** to leave the whole stretch out, or
  - click on the face in the large picture to move the box, set its size with the slider, and press
    **Apply change**.
- **Next flagged ▸** jumps to the next orange stretch. **Approve all the rest** marks every stretch you have
  not decided on as checked.
- To decide on several stretches at once, Ctrl-click or Shift-click them, then press Approve, Exclude or Reset.
- **Frame by frame.** Under the large picture, step through every analysed frame of the stretch with the
  slider, **◀ ▶** or the arrow keys (past the end you move on to the next stretch). **Leave frame out (F)**
  drops the frame shown, for example when a hand covers the face. For several frames in a row: go to the first,
  press **Start range here**, step to the last, and press **Leave these N frames out** (**Put these N frames
  back** undoes it; **Cancel range** stops). A range can cross stretches.
- Stretches you exclude and frames you leave out are empty in the face results. In Preprocessing, the box
  **Leave out frames excluded in Review crops** (ticked by default) leaves them out of that person's body
  results too (section 8). **Reset** on a stretch puts its frames back.
- Press **Continue: analyse faces ▶** when you are done. Stretches you did not look at are used as they are.

The crops and every decision are saved with the results (`crops_<person>.csv`, `crop_review.json`).

## 7. Read the results

![The Results tab](images/04_results.png)

The **Results** tab shows the summary numbers for the video in plain words (rest the mouse on a row for what
it means), with buttons to open the results folder, the guide to every column (**How to read results**) and
**Export overlay video** (the video with the face mesh, skeleton and names drawn on).

Results go into a folder next to the video, `<video>_facepose`. Each analysis has its own folder inside
`runs`, named after the face method, body model and frames analysed (for example
`mediapipe_balanced_allframes`), so analysing again with other settings never overwrites earlier results.
Inside, the `results` folder holds:

| File | What it holds |
|---|---|
| `face_aus_<person>.csv` | Action units, frame by frame, from the chosen face method |
| `face_patterns_<person>.csv` | Expression patterns (happiness-like and so on), frame by frame |
| `head_pose_<person>.csv` | Head turn, nod and tilt |
| `body_points_<person>.csv` | Body points, frame by frame |
| `body_movement_<person>.csv` | Movement per body region (section 7.2) |
| `hand_points_<person>.csv` | 21 points per hand, with *Balanced + hands* |
| `summary.csv` | One row per person: averages, how often the face and each body region were seen |
| `README_results.html` | Every column explained, the methods paragraph and how to cite |

All files are raw: every frame and point the models gave, with the models' own confidence. Nothing is
removed until you clean it in Preprocessing (section 8).

### 7.1 Expression patterns

Expression patterns combine action units by published rules: **EMFACS** (the default) or **Matsumoto**, chosen
under **Expression patterns…**. You can also make your own set (**New set**, **Copy to edit**). Each person is
scored against their own usual face: 0 is their usual value and 1 their strong values, from the frames where
their face was found. So 0.8 means "strong for this person", not "stronger than the other person". To compare
how much two people moved their faces, use the action units themselves. A person with fewer than 10 usable face
frames gets no pattern scores.

### 7.2 Body movement

`body_movement_<person>.csv` gives, for every analysed frame, how much each region moved: head, torso, left and
right arm, left and right hand, left and right leg, and the whole body (`move_<region>`). The unit is the
person's own upper-arm length per second: a value of 1 means the region moved by one upper-arm length in one
second. Left and right are the person's own sides.

**Why this unit.** Dividing by each person's own body size makes the numbers independent of how far the person
is from the camera and of the video resolution, and puts a parent and a child on comparable scales; pixels
per second would make a small child far away look almost still. Published studies scale movement by a body
segment in the same way (for example infant body length in Passmore et al., 2024, or shoulder width in Rosales
et al., 2024). We chose the upper arm because it usually stays visible when people sit at a table or on the
floor, where the hips and legs are often hidden.

**How it is measured, and the fall-backs.** The upper-arm length (shoulder to elbow, both arms) is measured in
every frame where it is clearly seen, and the median over the whole video is used, so a single frame with the
arm pointing at the camera does not change it. If the upper arm is seen in fewer than 10 frames, the torso
length (shoulders to hips) is used instead, and if that is not seen either, the shoulder width. If none of
them is seen, movement is left empty. `movement_unit` in `summary.csv` says which one was used for each
person, so check it before comparing people. The unit does not change synchrony measures (correlation or
coherence), only the size of the movement values.

- **Empty means not seen**, not still. `move_<region>_seen_pct` in `summary.csv` says how often each region was
  seen.
- A person sitting still still shows a little movement from tracking jitter (about 0.04–0.06 for head and torso
  in our webcam test).
- With *Balanced + hands*, finger movement within each hand is added (`move_left_fingers`,
  `move_right_fingers`).

## 8. Clean the results (Preprocessing)

![Preprocessing, body side](images/06_preprocessing_body.png)

The **Preprocessing** tab has a **Body** side and a **Face** side. Nothing is cleaned until you press
**Apply to this video** or **Apply to all analysed videos**; the raw files are never changed, and the cleaned
files go to the run's `results\preprocessed` folder.

**Before cleaning: your Review crops decisions.** At the top of the Body side, **Leave out frames excluded in
Review crops** (ticked by default) takes what you excluded for a person in Review crops (whole stretches, single
frames and ranges) and leaves that person's body points, and hands, out of those frames before any other step.
These gaps are not filled, unless you tick **also frames excluded in Review** in the gap step. It is how a stretch where the two people were mixed up is removed from the body
results as well as the face results. The line under the box says how many frames are excluded for each person.
Untick it only if you excluded frames for reasons that concern the face alone (say, a hand over the face) and
want to keep the body there. If you change your Review crops decisions after cleaning, the status line asks you
to press Apply again.

Each step can be ticked or unticked. A step is ticked by default only when at least two or three published
studies we read used it, and each **?** gives only values from published studies. The steps run in the order
shown.

**Body steps:** remove unsure points (MediaPipe 0.5, OpenPose 0.3, ViTPose 0.6), fix left/right swaps, remove
sudden jumps, check limb lengths, fill short gaps (up to 0.2 s, straight line), correct camera movement, remove slow drift,
smooth the points (Butterworth, below 5 Hz), scale to body size, flag extreme values, smooth the movement
signal, and warn when usable data is low. The **measure** can be speed, motion energy (as in MEA) or vertical
position.

**Face steps:** remove unsure frames (OpenFace confidence 0.70), failed frames as missing, remove uncertain
identity, remove too-small faces (40 px), remove tracking jumps, check face size, remove turned-away frames
(30°), fill short gaps, smooth, log transform, mark an action unit as present (0.5), and warn when usable frames
are low (75%). Expression patterns are recalculated from the cleaned action units. Frames you excluded in Review
crops are left out of the face results too (status `review_excluded`).

**Filling gaps (body and face).** A gap is a stretch where the model lost the person. Only gaps with real values on
both sides are filled, so the start and end of a recording stay empty, and every filled frame is marked `+filled`.
You choose: **up to** how many seconds (published studies used 0.2-0.33 s; some set no limit), or **any length**;
**by** a straight line (linear, the usual choice) or a smooth curve (PCHIP, which follows the trend on both sides
and never overshoots them); and **also frames excluded in Review** (off by default), which fills short stretches you
excluded in the same way and marks them `review_excluded+filled`. Filled values are estimates, not measurements:
when you fill gaps longer than 1 s the report warns you, because long filled stretches in both people can look
like synchrony.

**The plot** shows any person (or both), body region or action unit, raw and cleaned, after all steps or after
any single step, with removed, filled and flagged values marked. Scroll to zoom in time, drag to move,
double-click to see the whole video. **Save image…** saves PNG, PDF or SVG at 300 dpi. The table under it says
how much each step removed or filled.

**What Apply writes:** the cleaned files (`body_movement_<person>.csv`, `body_points_<person>.csv`,
`face_aus_<person>.csv`, `face_patterns_<person>.csv`), how usable each person and region is
(`usability.csv`, `face_usability.csv`), every setting with the methods sentence and references
(`preprocessing.json`, `face_preprocessing.json`), a README, and `summary_raw_vs_cleaned.csv`, which shows what
the cleaning changed. **Export pipeline as Python…** saves a stand-alone script that rebuilds the cleaned files
from the raw ones, so a reviewer can read and repeat every step.

**Frame rate and smoothing.** A filter can only work below half the frames analysed per second. At 10 frames
per second, keeping movement below 5 Hz removes very little; use 2–3 Hz, or analyse more frames per second.

## 9. Analyse many videos (batch)

![A batch](images/08_batch.png)

1. Press **Add folder**, or choose **Batch** and press **＋ Open videos**. Each video is checked for the people
   as soon as it is added.
2. Set the names and options once; they apply to every video.
3. Press **▶▶ Analyse all**. The **Check who is who** window shows every video's first two-person frame with
   the names drawn on. Videos marked **check names** are those where the two people look about the same size, or
   where the larger person sits on the other side than in most videos. Swap names on any video, untick videos to
   leave them out (**Include all** ticks or unticks every video), then press **Start analysing**.
4. While the batch runs, the video being analysed is highlighted. A video that fails is marked red (rest the
   mouse on it for the reason) and the batch carries on. Click any finished video to see its results.
5. With **Crops** set to *Review first*, all videos are tracked first, then you review them, then the faces are
   analysed.
6. At the end, one table with every person in every video is saved next to the videos
   (`facepose_batch_summary_<date>.csv`; **Open summary of all videos** in the Results tab).

Right-click a video to remove it, leave it out of *Analyse all*, include it again, or save a video quality
report. Select several first (Ctrl-click, Shift-click, Ctrl+A) to do this for many. Videos that already have
results are left out of a new batch unless you tick them.

## 10. Record with a camera (Live camera)

1. Open the **Live camera** tab and press **Find cameras**.
2. Choose the camera and picture size; tick **Record sound** to record the microphone too.
3. **Start preview** shows the face mesh, skeleton and strongest action units live (MediaPipe, a quick look
   only; nothing is saved).
4. **● Record** saves the plain camera picture at a steady frame rate. The first time, the app asks where to
   save recordings.
5. After stopping, **Analyse this recording ▶** adds the file to the list for the full analysis.

Next to each recording you get `_timestamps.csv` (the computer's clock time of every frame, for lining up with
fNIRS, EEG or other recordings), `_recording.json` (camera settings and any dropped frames) and `_sound.wav` if
sound was recorded. Analysis cannot run while the camera is on.

## 11. Which face method and body model?

**Face methods**

| Method | Use it for | Watch out |
|---|---|---|
| **OpenFace** | Reporting action units, side-on faces, infants (with care) | Install it yourself (section 2) |
| **Py-Feat** | Reporting action units, infants (with care) | Large install; slow without a graphics card |
| **MediaPipe (built-in)** | A quick look; works straight away | Often misses side-on and infant faces; AU06 and AU09 do not move |
| **MediaPipe landmarks (experimental)** | Exploring | FaceBody Studio's own measure from MediaPipe face points; not validated against FACS coding. Do not report it as action units. |

- **Side-on faces: choose OpenFace.** In a public clip where the mother sat side-on, OpenFace found her face in
  77% of frames and MediaPipe in 1%. Finding a face is not the same as measuring it well; published studies used
  a ±30° head-turn limit, which the *Remove turned-away frames* step applies.
- **Infants.** All face methods were trained on adult faces. They find infant faces, but whether their action
  units are right for infants has not been shown (Onal Ertugrul et al., 2022; Zaharieva et al., 2024). For people
  named Infant or Baby, every value is shown but all except AU06, AU12, the Duchenne smile and happiness-like are
  flagged "not validated in infants".
- **Values from different methods are on different scales** (OpenFace 0–5, the others 0–1). Use one method for
  a whole study.

**Body models**

All body models were trained mainly on adults. On our public parent–child clips:

- **Use one body model for a whole study and report it.** Movement from different models agrees only
  moderately (head and arms r = 0.5–0.8 between models, legs about 0).
- **Legs and far arms: OpenPose or ViTPose.** They saw legs two to three times as often as MediaPipe, and the
  mother's far arm in 77–99% of frames against 25%.
- **MediaPipe Accurate** saw infants' arms more often than Balanced but lost a side-on mother in a third of one
  clip. Check it on a few of your own videos.
- **Hands:** *Balanced + hands* adds MediaPipe's hand model (21 points per hand). It searches the whole frame,
  so small hands in wide shots may be missed.

## 12. How accurate is it?

- **The app gives exactly what each tool gives.** We ran every face method, body model and the hand model
  outside the app on the same input, and every preprocessing step and movement measure with separate code
  written from its published rule. All matched (face methods r = 1.000; body points equal; every preprocessing
  setting equal).
- **Expression patterns on posed faces (RAVDESS):** happiness-like is reliable with every method (7–8 of 8).
  With OpenFace, disgust- and surprise-like are fair (5 of 8) and neutral faces get "no clear pattern" 81% of the
  time. Fear-like was never produced, and anger- and sadness-like are weak, so read them with care. EMFACS did
  better than Matsumoto (OpenFace 50% against 44%).
- **The landmark method is experimental** (section 11).

### Who is who

17 public Pexels videos with two people, checked by eye every half second (every second for videos longer than 20 seconds):

| Result | Videos |
|---|---|
| Names right from start to end | 10 (2 with one misplaced face box) |
| Names the wrong way round from the start, video marked **check names** | 1 |
| Names the wrong way round from the start, not marked; then short swaps | 1 (a girl standing on a bed looked bigger than her father, then climbed on his back) |
| Names swapped for a while, then right again | 1 (a father lying over his child, about 10 seconds) |
| Right names at the start, then the child's face box displaced near the end | 1 (a mother holding the child close) |
| Mixed up for most of the video | 3 (a child on the mother's shoulders; heads-only close-up; camera above, mother leaving) |

It works when both people's upper bodies are in view most of the time. It goes wrong when one body covers the
other, when only heads are in view, or when one person leaves the picture. When it goes wrong, the other
person's face shows up in the **Review crops** pictures, so you can see it and exclude those stretches, from
the face results and, through Preprocessing, the body results. The
orange marks alone are not enough: in videos with people close together, many stretches are marked even when
every name is right.

## 13. Limits

- One or two people; both must appear somewhere in the first 20 seconds.
- One camera at a time.
- No separate review screen for body skeletons yet: a frame you exclude in Review crops is left out of both the
  face and the body results, and a frame cannot be left out of the body alone by hand.
- Infant faces and bodies: see section 11.
- Joints under a table and strongly turned faces are unreliable; the cleaning steps and the *seen* percentages
  show how often this happens.
- The name check compares sizes, so with two adults of similar build most videos are marked **check names**,
  and the Check who is who window is the check.
- Who is who goes wrong when one person is on top of or carried by the other, when only heads are in view, or
  when one person leaves the picture while the camera moves (section 12). Film so that both people's upper
  bodies are in view, from the front or side, with the camera still.
- With adult–child names, the larger person gets the adult name. A child standing higher or nearer the camera
  can look larger, so always check the names before analysing.

## 14. Settings, speed and privacy

- **At every start**, Participants goes back to 2 people and the names back to the defaults, so a name from
  the last session is never put on someone else. Your study choices (methods, frames per second, switches,
  preprocessing settings, pattern set, plots) are kept, so a study run over several days stays the same.
  **? → Reset settings to defaults…** resets those too. The choices are saved in `settings\facebody_studio.ini` inside the FaceBody
  Studio folder, so each copy of the app keeps its own, and deleting the folder removes them.
- **One window at a time:** if you start FaceBody Studio again while it is open, no second window opens; the open
  one comes to the front (or its taskbar button blinks). Dropping a video on the icon adds it to the open window.
- **Speed:** the people found in each video are remembered in the `cache` folder, so opening the same videos
  again is instant. Delete the folder to clear it.
- **Privacy:** everything runs on your computer; no video, picture or number is sent anywhere. The internet is
  used only to install (the installer fetches the app's libraries once) and for the optional add-ons. The log
  (`logs\app_log.txt`) records the steps and any error, never pictures or measurements. The face crop
  videos made for OpenFace are deleted after each run unless you tick **? → Keep OpenFace videos**.

## 15. When something goes wrong

- **"Two people were not visible together in the first 20 seconds":** both people must be in view at the
  same time somewhere in the first 20 seconds. Try
  *Accurate (slower)* as the body model, or check the video's quality mark.
- **A face is missed a lot:** try OpenFace (side-on faces) and check the face size in the quality mark.
- **Names on the wrong people:** swap them in the Check who is who window before analysing. If they swap
  partway through, leave those frames out in Review crops, or use *Remove uncertain identity* in Preprocessing,
  and tell us (section 16).
- **OpenFace or Py-Feat not offered:** check the installation in section 2.
- **Anything else:** see [`REPORTING_BUGS.md`](REPORTING_BUGS.md). The log file `logs\app_log.txt` records the
  steps and any error, never your video.

## 16. Reporting and citing

Each results folder's `README_results.html` and each Apply in Preprocessing give a methods paragraph and the
references for the tools and settings you used. Please cite FaceBody Studio ([`CITATION.cff`](../CITATION.cff)) and
the tools you used. Report the face method, the body model, the frames analysed per second and the cleaning
settings.

To report a problem or ask for a feature, see [`REPORTING_BUGS.md`](REPORTING_BUGS.md).
