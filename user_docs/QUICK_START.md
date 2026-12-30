# Quick start: your first analysis

This takes about ten minutes. **Try it first on a demo video:** the `demo videos` folder inside the FaceBody Studio
folder has three short clips (one person, a parent and a baby, two adults talking), so you can learn every step
before using participant data.

## 1. Add a video

Start FaceBody Studio and press **Open videos** (or drag video files or a whole folder onto the window). The video
appears in the list on the left with a quality rating. "Check" or "Problem" means something to look at, such as a
variable frame rate or a very small face; hover over it for the reason.

## 2. Say who is in the video

Under **People**, choose **1 person** or **2 people (dyad)**, then pick a name pair (for example Mother / Infant)
or type your own names.

For two people, the app shows a frame with the names drawn on. If a name is on the wrong person, press
**Swap names for this video**. With adult-child names, the app already gives the larger person the adult name
when the difference is clear, and marks the video "check names" when it is not.

## 3. Choose what to measure

- **Face / AU method:** OpenFace if you have installed it (the most used in research); otherwise MediaPipe. For
  infants, use OpenFace or Py-Feat.
- **Body model:** Balanced (MediaPipe) is a good start. OpenPose and ViTPose are more accurate on infants but
  slower.
- **Frames analysed:** 10 per second is a good balance. Use more for fast movements.
- **Length:** "First 30 s" to try the settings out.
- **Crops:** "Review first" if you want to check each person's face crop before the face analysis.

## 4. Analyse

Press **Analyse this video** (or **Analyse all** for the whole list). The progress bar shows the time left.
With "Review first", the **Review crops** tab opens after tracking: check the orange pictures, approve or fix them,
then press **Continue: analyse faces**.

## 5. Look at the results

The **Results** tab plays the video with the face mesh and skeleton drawn on, with plots underneath and a summary
table. **Open results folder** shows the files. Start with `README_results.html`, which explains every file and
column.

These results are **raw**: nothing has been removed yet.

## 6. Clean the data

Open the **Preprocessing** tab. The recommended steps are already ticked; hover over any step to see what it does
and which studies used it. Press **Apply to this video** (or **Apply to all analysed videos**). The cleaned
files go to a `preprocessed` folder, with a table of every
summary number raw and cleaned, a methods sentence you can adapt for your paper, and the references.

## Next

- Every option is described in the user guide, [`USER_GUIDE.md`](USER_GUIDE.md) (with screenshots).
- Known limits of the tools: section 12 of [`USER_GUIDE.md`](USER_GUIDE.md).
- When you publish, cite FaceBody Studio and the tools you used (see `README_results.html`, "How to cite").
