# FaceBody Studio 1.0: release notes (draft)

Released 30 December 2026.

The first public version of FaceBody Studio: free, no-code analysis of faces and bodies in video for behavioural
research, running established tools from one window on your own computer.

## In this version

- **Face:** AUs with MediaPipe, OpenFace 2.2 or Py-Feat (and an experimental landmark method); head pose; gaze
  (OpenFace); expression patterns from the EMFACS or Matsumoto tables, or your own.
- **Body:** MediaPipe (three speeds), OpenPose or ViTPose body points, optional hands; movement per body region in
  body sizes per second.
- **One or two people**, kept apart through the video, with a who-is-who check before analysis; tested on 17
  public two-person videos.
- **Crop review**, by 2-second stretch or frame by frame; what you exclude is left out of the face results and,
  when cleaning, of the body results too.
- **Preprocessing:** 12 face and 12 body cleaning steps based on published studies, a raw-versus-cleaned table, a
  methods sentence with references, and a stand-alone Python script.
- **Results:** CSV files per frame, a summary table, a guide to every column, plots and overlay video export.
- **Live camera recording** with a clock time for every frame.
- **One-click installation** with its own Python (no Python needed on the computer), in a small download
  that fetches its libraries once or an offline download that needs no internet; the user documents as PDF.
- **Three demo videos** to learn the app without participant data.

## Checked before release

The app gives exactly what each tool gives on the same input (all face methods, all body models, hands), and
every cleaning step does exactly what its rule says; details in section 12 of `USER_GUIDE.md`. Who-is-who was tested on 17
public two-person videos (Pexels). Bugs found during these checks were fixed.

## Known limits

- Face models were trained on adults: for infants only smile-related values are supported by research, and
  MediaPipe often misses infant faces.
- Fear-, anger- and sadness-like patterns are weak on posed faces; happiness-like is reliable.
- The landmark AU method is experimental.
- Who-is-who can lose track when one body covers the other (a piggyback, a child on a parent's shoulders), in
  heads-only close-ups, or when someone leaves the picture with a moving camera; exclude those stretches in the
  crop review.
- No separate review screen for body skeletons yet.
- Windows only.
