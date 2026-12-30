# References: what FaceBody Studio takes from where, and why

Every method, rule or threshold that comes from published work is listed here, with what the app uses it for
and where in the code. Choices the app makes itself (for example the head-turn limits of the quality filter)
are not literature.

## Face: AU methods

| Reference | What the app takes | Where | Why |
|---|---|---|---|
| Baltrušaitis, T., Zadeh, A., Lim, Y. C., & Morency, L.-P. (2018). OpenFace 2.0: Facial behavior analysis toolkit. *IEEE FG 2018*. | The OpenFace program itself: AU intensity (AU_r, 0-5), AU presence (AU_c), head pose, 68 landmarks, confidence | `au_methods.py` (OpenFace) | Most used open AU tool in behavioural research; the method of earlier lab papers |
| Baltrušaitis, T., Mahmoud, M., & Robinson, P. (2015). Cross-dataset learning and person-specific normalisation for automatic action unit detection. *IEEE FG 2015*. [PDF](https://www.cl.cam.ac.uk/~mmam3/pub/FG2015.pdf) | Argument for scaling AUs to each person's own usual face | `patterns.py` (`activation`) | People's resting faces differ; per-person scaling removes that |
| Cheong, J. H., Jolly, E., Xie, T., Byrne, S., Kenney, M., & Chang, L. J. (2023). Py-Feat: Python facial expression analysis toolbox. *Affective Science, 4*, 781-796. | Py-Feat detector (xgb AUs, resmasknet emotions); processor speed figure for the first time estimate (1.5 s per face) | `pyfeat_worker.py`, `au_methods.py`, `gui.py` (`PYFEAT_S_PER_FACE`) | Second deep-learning AU method with its own emotion model, for comparison |
| Lugaresi, C., et al. (2019). MediaPipe: A framework for building perception pipelines. *arXiv:1906.08172*. | MediaPipe Face Landmarker (478 points, 52 blendshapes) | `engine.py`, `au_methods.py` | Fast, runs on any computer; gives the face mesh and tracking |
| Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Grundmann, M. (2019). Real-time facial surface geometry from monocular video on mobile GPUs. *arXiv:1907.06724*. | The face mesh model behind MediaPipe Face Landmarker (cited for the MediaPipe and landmark AU methods) | `citations.py` | Credit for the face points every face-crop method relies on |
| Turrisi, R., Iacono Isidoro, S., Bruschetta, R., Famà, F., Campisi, A., Aiello, S., Cusimano, G., Ruta, L., Pioggia, G., & Tartarisco, G. (2026). Blendshape features meet action units: a clinical mapping for enhancing facial expression analysis. *Computers in Human Behavior Reports*, 101125. [doi](https://doi.org/10.1016/j.chbr.2026.101125) | Which MediaPipe blendshapes stand for which AU | `au_methods.py` (`BLEND_FOR_AU`) | Published expert mapping instead of our own guess |
| CToraq (2024). Defining emotions using action point via MediaPipe. *Stackademic* (blog). [link](https://blog.stackademic.com/defining-emotions-using-auction-point-via-mediapipe-c1aec5db1991) | The idea of measuring AUs from distances between MediaPipe landmarks (the landmark method) | `landmark_au.py` | Credited in the method description |
| Ekman, P., & Friesen, W. V. (1978); Ekman, P., Friesen, W. V., & Hager, J. C. (2002). *Facial Action Coding System*. | AU numbers and names; FACS-style levels A-E | `au_methods.py` (`AU_NAMES`), `landmark_au.py` | The common language of all AU methods |

## Face: expression patterns

| Reference | What the app takes | Where | Why |
|---|---|---|---|
| Friesen, W. V., & Ekman, P. (1983). *EMFACS-7* (unpublished manual), as tabulated in Snoek et al. (2023), Table 1. | Built-in set "EMFACS combinations" (prototypes and major variants) | `patterns.py` (`EMFACS`) | Most widely used FACS-based emotion prototypes |
| Matsumoto, D., Keltner, D., Shiota, M. N., O'Sullivan, M., & Frank, M. (2008). Facial expressions of emotion. In *Handbook of Emotions* (3rd ed.), as tabulated in Snoek et al. (2023), Table 1. | Built-in set "Matsumoto et al. (2008) prototypes" | `patterns.py` (`MATSUMOTO`) | A second published set, so users can check a finding does not depend on the rules |
| Snoek, L., Jack, R. E., Schyns, P. G., Garrod, O. G. B., Mittenbühler, M., Chen, C., Oosterwijk, S., & Scholte, H. S. (2023). Testing, explaining, and exploring models of facial expressions of emotions. *Science Advances, 9*, eabq8421. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9916981) | The tables of both built-in sets | `patterns.py` | One peer-reviewed source for both sets |
| Camras, L. A., & Shutter, J. M. (2010). Emotional facial expressions in infancy. *Emotion Review, 2*(2), 120-129. [doi](https://doi.org/10.1177/1754073909352529) | Infants' fear, anger and sadness faces are not specific to those emotions; disgust may become specific by the end of the first year | `patterns.py` (`infant_unreliable`) | Why infants' values other than smile-related ones are flagged |
| Oster, H., Hegley, D., & Nagel, L. (1992). Adult judgments and fine-grained analysis of infant facial expressions: Testing the validity of a priori coding formulas. *Developmental Psychology, 28*(6), 1115-1131. [doi](https://doi.org/10.1037/0012-1649.28.6.1115) | A priori formulas for discrete infant negative emotions were not supported; adults saw distress in "anger" faces | `patterns.py` (`infant_unreliable`) | Same |
| Ahn, Y. A., et al. (2023), *Infancy*; Onal Ertugrul, I., et al. (2022), *Behavior Research Methods* (see Preprocessing (face)) | Smile AUs (AU6, AU12) reliable in infants; a combination is present when all its AUs are present | `patterns.py` (`INFANT_VALID`, `presence`) | Which infant values are valid; the presence (AND) rule |
| Barrett, L. F., Adolphs, R., Marsella, S., Martinez, A. M., & Pollak, S. D. (2019). Emotional expressions reconsidered. *Psychological Science in the Public Interest, 20*(1), 1-68. | Naming: "anger-like pattern", not "anger"; the warning that patterns are configurations, not felt emotions | `patterns.py`, `report.py` (README section 5) | Avoids claiming the app measures emotions |

## Body

| Reference | What the app takes | Where | Why |
|---|---|---|---|
| Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F., & Grundmann, M. (2020). BlazePose: On-device real-time body pose tracking. *arXiv:2006.10204*. | MediaPipe Pose Landmarker (33 points; lite/full/heavy) | `engine.py` | Tracking of who is who and default body points |
| Cao, Z., Hidalgo, G., Simon, T., Wei, S.-E., & Sheikh, Y. (2021). OpenPose: Realtime multi-person 2D pose estimation using part affinity fields. *IEEE TPAMI, 43*(1), 172-186. | OpenPose BODY_25 body points | `body_models.py` | Widely used in movement-synchrony research |
| Xu, Y., Zhang, J., Zhang, Q., & Tao, D. (2022). ViTPose: Simple vision transformer baselines for human pose estimation. *NeurIPS 2022*. | ViTPose-Base, COCO 17 points | `body_models.py` | Current high-accuracy top-down model |
| Fujiwara, K., & Yokomitsu, K. (2021). Video-based tracking approach for nonverbal synchrony: A comparison of Motion Energy Analysis and OpenPose. *Behavior Research Methods, 53*(6), 2700-2711. | Movement time series from body points per frame, as the base for synchrony | `engine.py` (`BODY_REGIONS`, `move_<region>`), README section 6 | Gave the same synchrony results as pixel frame differencing |
| Ramseyer, F., & Tschacher, W. (2011). Nonverbal synchrony in psychotherapy: Coordinated body movement reflects relationship quality and outcome. *Journal of Consulting and Clinical Psychology, 79*(3), 284-295. | Motion Energy Analysis (MEA), the pixel-based method our body-point movement is compared with | (background for the movement design) | Standard movement-synchrony method |
| Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., & Grundmann, M. (2020). MediaPipe Hands: On-device real-time hand tracking. *arXiv:2006.10214*. | MediaPipe Hand Landmarker, 21 points per hand (body model "Balanced + hands"); its point numbering and connections | `hands.py` | Finger and gesture detail; finger movement within the hand |
| Amprimo, G., et al. (2023). Hand tracking for clinical applications: validation of the Google MediaPipe Hand (GMH) and the depth-enhanced GMH-D frameworks. *arXiv:2308.01088*. | Evidence that MediaPipe Hand works best close up; reason for the "small hands may be missed" note and for hand crops later | `hands.py`, guide | Small hands in wide dyad shots may be missed |

## Preprocessing (body) (Preprocessing tab, `preprocess.py`)

Twelve steps, numbered in the order they run. Rule: a step is on by default only when at least 2-3
of the studies below (methods read in full) used it; no paper presets; tooltips give the values researchers used;
nothing is cleaned until the researcher presses Apply. Each run's `preprocessing.json`, README and exported script
list these references.

| Reference | What the app takes | Steps | Why |
|---|---|---|---|
| Passmore, E., Kwong, A. K. L., Olsen, J. E., Eeles, A. L., Cheong, J. L. Y., Spittle, A. J., & Ball, G. (2024). Quantifying spontaneous infant movements using state-space models. *Scientific Reports, 14*, 28598. [doi](https://doi.org/10.1038/s41598-024-80202-x) | DeepLabCut confidence < 0.2 removed; outliers judged against the infant's size (ellipses) and > 3 SD; linear fill of gaps < 5 frames (0.2 s); camera-movement rotation (phone video); 4th-order zero-phase Butterworth 0.01-5 Hz; scaling to crown-mid-hip length; videos with < 70% of points excluded | 1, 3, 5 (0.2 s default), 6, 7 (0.01 Hz), 8 (5 Hz default), 9, 12 | The only study reporting every cleaning setting |
| Kayis et al. (2026). Leveraging point-of-view camera and MediaPipe for objective hyperactivity assessment in preschool ADHD. *Frontiers in Psychiatry*. [doi](https://doi.org/10.3389/fpsyt.2026.1769322) (full text) | MediaPipe landmark confidence < 0.50 invalid; linear fill up to 10 frames (0.33 s), longer by Kalman; One Euro smoothing; pelvis-centred, no body-size scaling (named as a limitation); sessions with > 20% missing excluded; region movement indices | 1 (MediaPipe default 0.5), 5, 8, 12 (80%); speed measure | Only MediaPipe study with a stated cut-off |
| Efthimiou, T. N., et al. (2025). duet: An R package for dyadic analysis of motion data generated by OpenPose. *Behavior Research Methods*. [doi](https://doi.org/10.3758/s13428-025-02817-w) (full text) | Confidence threshold set by the user (manual default 0.3); cubic-spline gap fill without a limit; smoothing options; velocity in pixels/s; motion energy; example 80% completeness; wavelet coherence | 1 (OpenPose default 0.3), 5, 8, 12; motion energy and pixel options | Dyadic OpenPose tool closest to ours |
| McNaughton, K. A., et al. (2026). Automated quantification of head motion synchrony in peer interactions of autistic and non-autistic youth. *Developmental Science*. [doi](https://doi.org/10.1111/desc.70285) (full text) | OpenPose nose confidence 0.80 (checked against a human coder) used for data quality; >= 80% in frame and >= 75% frames above 0.80; Stineman imputation without a limit; Morlet wavelet coherence 0.0625-4 Hz; half-swap pseudo-pairs | 1 (tooltip value), 12; synchrony plan | Only study that checked its cut-off against human coding |
| Rosales, et al. (2024). Quantifying arm and leg movements in 3-month-old infants using pose estimation. *Sensors, 24*, 7586. [doi](https://doi.org/10.3390/s24237586) (full text) | MediaPipe full body at 30 fps; Gaussian filter, window 8 frames; pixels to metres by shoulder width | 8 (tooltip), 9 | MediaPipe on young infants, validated movement counts |
| Gama, F., et al. (2025). Automatic infant 2D pose estimation from videos: Comparing seven deep neural network methods. *Behavior Research Methods*. [doi](https://doi.org/10.3758/s13428-025-02816-x), [arXiv](https://arxiv.org/abs/2406.17382) (full text) | Model confidences correlate only 0.2-0.5 with real accuracy and are not comparable across models; errors scaled to torso length; on infants ViTPose most accurate (6% torso-length error), OpenPose 12%, MediaPipe 35% | 1 (cut-off set per model), 9; guide (models on infants) | Why one global cut-off is wrong |
| Sotoodeh, et al. (2026). Automatic pose estimation in newborn infants: Lessons from the Baby Grow study. *Behavior Research Methods*. [doi](https://doi.org/10.3758/s13428-026-02943-z) (full text; table values from a summary, to spot-check) | Model comparison on newborn home videos: ViTPose among the most robust, MediaPipe and OpenPose lowest; hips hardest | guide (models on infants) | |
| Kleinbub, J. R., & Ramseyer, F. T. (2020). rMEA. *Psychotherapy Research*. [manual](https://cran.r-project.org/web/packages/rMEA/refman/rMEA.html), [source](https://rdrr.io/cran/rMEA/src/R/rMea_filter.R) | `MEAoutlier` 10 x SD; `MEAsmooth` 0.5 s; `MEAscale` own SD, not centred; `shuffle` between dyads | 10, 11; synchrony scaling option | Standard MEA synchrony tool |
| Ramseyer, F. T. (2020). Motion energy analysis (MEA): A primer. *Journal of Counseling Psychology*. [PDF](https://psync.ch/wp-content/uploads/2016/02/Ramseyer_JCP_MEA_special_issue_2019.pdf) | z-standardised movement, 60 s windows, lags +-5 s, pseudo-interactions | synchrony plan | |
| Ronchi, M. R., & Perona, P. (2017). Benchmarking and error diagnosis in multi-instance pose estimation. *ICCV*. [arXiv](https://arxiv.org/abs/1707.05388) | Left/right "inversions" about as common as jitter, mostly lower body; "swaps" between people more frequent with OpenPose | 2 (reason it exists; off by default) | |
| Li, R., et al. (2019). Constraint-based optimized human skeleton extraction from single-depth camera. *Sensors*. [link](https://consensus.app/papers/details/7a407e0baf3d513c956582d2d99f04e1/) | Skeleton length-conservation priors to detect outlier joints (depth camera) | 4 (reason it exists; off by default; only lengthening checked in 2D) | |
| Rocha, S., & Addyman, C. (2022). Assessing sensorimotor synchronisation in toddlers using Lookit. *Frontiers in Psychology*. [doi](https://doi.org/10.3389/fpsyg.2022.897230) (full text) | OpenPose; linear interpolation; identity swaps fixed by hand; spectrum below 1 Hz cut; vertical hand position | 5, 7 (tooltips); vertical-position measure | |
| Grinspun, N., et al. (2024). Dance with me? *Behavior Research Methods, 57*, 12. [doi](https://doi.org/10.3758/s13428-024-02563-5) (full text) | OpenPose head vertical position, linear interpolation, wavelet coherence vs pseudo-dyads (mother-child) | vertical-position measure; synchrony plan | |
| Reich, S., et al. (2021). Novel AI driven approach to classify infant motor functions. *Scientific Reports*. [doi](https://doi.org/10.1038/s41598-021-89347-5) (full text) | OpenPose; missing joints set to 0 (not followed: zeros invent jumps); skeleton scaled to 1 | 9 (tooltip) | |
| Romero, V., Chowdhury, T., Paxton, A., & Nafees, M. (2026). The MultiSOCIAL Toolbox. *Behavior Research Methods*. [doi](https://doi.org/10.3758/s13428-026-03176-w) (full text) | MediaPipe raw points only, no point cleaning; z-scored movement before CRQA (outside the tool) | comparison with other tools | Closest free no-code tool; no preprocessing |
| Diaz-Rojas, et al. (2024). KinOP 3D: Azure Kinect + OpenPose for parent-infant interaction. *MethodsX*. [doi](https://doi.org/10.1016/j.mex.2024.102861) (full text) | OpenPose found infants in 98% of frames vs 48% for Azure Kinect | guide (models on infants) | |
| FaceBody Studio's own settings (not published values) | ViTPose cut-off 0.6. Step 3 uses a leap-and-return rule in body sizes instead of a Hampel identifier (Pearson et al., 2016, [doi](https://doi.org/10.1186/s13634-016-0383-6)) | 1 (ViTPose 0.6), 3 | Stated as our own choices |

## Preprocessing (face) (Preprocessing tab, Face side, `preprocess_face.py`)

Methods read in full. These set the face cleaning steps and their tooltip values.

| Reference | What it reports | Used for |
|---|---|---|
| Hsu, C.-T., & Sato, W. (2023). Electromyographic validation of spontaneous facial mimicry detection using automated facial action coding. *Sensors, 23*(22), 9076. [doi](https://doi.org/10.3390/s23229076) | Confidence cut-offs OpenFace 0.75, Py-Feat 0.75, FaceReader 0.6; all-zero OpenFace AU12 trials (45%) removed; AU12 lags EMG by 33-100 ms (OpenFace) to 167-333 ms (FaceReader); per-trial neutral baseline | Unsure frames, failed frames, smoothing tooltip |
| Hsu, C.-T., et al. (2026). Multivariate timing and Granger causality analysis of spontaneous facial mimicry in response to android dynamic facial expressions. *Sensors, 26*(6), 1881. [doi](https://doi.org/10.3390/s26061881) | No cleaning of raw AUs; smoothing only of result curves | Smoothing off by default |
| Cheong, J. H., et al. (2023). Py-Feat: Python facial expression analysis toolbox. *Affective Science, 4*, 781-796. [doi](https://doi.org/10.1007/s42761-023-00191-4) | Face confidence score; AU accuracy drops at 45 degree head turn | Head-turn tooltip |
| Baltrušaitis, T., Zadeh, A., Lim, Y. C., & Morency, L.-P. (2018). OpenFace 2.0. *IEEE FG 2018*, 59-66. [doi](https://doi.org/10.1109/FG.2018.00019) | Tracking-failure check behind the success flag; built-in per-person median subtraction | Failed frames; no extra baseline step |
| Tanaka, H., et al. (2025). Analysis of social performance and action units during social skills training: Focus group study of adults with autism spectrum disorder and schizophrenia. *JMIR Formative Research, 9*, e59261. [doi](https://doi.org/10.2196/59261) | OpenFace confidence < 0.7 set to missing; 3 s moving average | Unsure frames, smoothing tooltip |
| Blasberg, J. U., Kanske, P., & Engert, V. (2025). Little evidence for a role of facial mimicry in the transmission of stress from parents to adolescent children. *Communications Psychology, 3*, 78. [doi](https://doi.org/10.1038/s44271-025-00260-3) | Random fill of gaps; log transform and 10-frame moving average | Gap and log tooltips |
| Fora, et al. (2026). Characterizing multidimensional facial synchrony for relationship quality detection. *PLOS One, 21*(10), e0356071. [doi](https://doi.org/10.1371/journal.pone.0356071) | All-zero rows = missing; only frames valid for both partners; at least 60 s overlap | Failed frames, usability, synchrony |
| Zang, & Yang (2025). Dynamic facial emotional expressions in self-presentation predicted self-esteem. *Behavioral Sciences, 15*(5), 709. [doi](https://doi.org/10.3390/bs15050709) | Expression scores as AU sums; no cleaning reported | Expression rules note |
| Zaharieva, M. S., et al. (2024). Baby FaceReader 9. *Behavior Research Methods, 56*, 5709-5731. [doi](https://doi.org/10.3758/s13428-023-02301-3) | Certainty < .50 fails; head turn beyond ±30 degrees fails; no interpolation; AU12 alone AUC .86 | Head-turn tooltip, infants note |
| Ahn, Y. A., et al. (2023). Automated measurement of infant and mother Duchenne facial expressions in the Face-to-Face/Still-Face. *Infancy, 28*(5), 910-929. [doi](https://doi.org/10.1111/infa.12556) | AU present at probability ≥ 0.5; Duchenne = AU6+AU12; infants lose 16.9% of frames, mothers 1.5% | AU present step, infants note |
| Trinhammer, et al. (2026). Evaluating open-source solutions for computerized inference of infant facial affect. *Developmental Science, 29*(2), e70156. [doi](https://doi.org/10.1111/desc.70156) | Exclude recordings > 25% uncodable; frames dropped, not filled | Usability warning |
| Onal Ertugrul, I., et al. (2022). Infant AFAR: Automated facial action recognition in infants. *Behavior Research Methods, 55*(3), 1024-1035. [doi](https://doi.org/10.3758/s13428-022-01863-y) | Adult AU tools fail on infants (OpenFace AU4 worse than chance); infant model better by 14-48 points | Infants note |

## Movement unit (body size)

The app divides movement by the person's own body size (upper-arm length; torso length or shoulder width as
fall-backs, measured on the tracking points), so values do not depend on camera distance or resolution and
amounts can be compared between people and videos. Synchrony is not affected by the unit.

| Reference | What the literature does | Why it matters for us |
|---|---|---|
| Efthimiou, T. N., et al. (2025). duet: An R package for dyadic analysis of motion data generated by OpenPose. *Behavior Research Methods*. [doi](https://doi.org/10.3758/s13428-025-02817-w) | Movement = distance between frames / frame interval, in pixels per second; no body-size scaling | The pixel alternative (option B); fine for synchrony, not for comparing amounts |
| Passmore et al. (2024), *Scientific Reports* (see Preprocessing) | Infant keypoints scaled to infant length (crown to mid-hip) | Supports scaling by body size (our choice) and torso length as a size measure |
| Schoenherr, D., et al. (2019). Identification of movement synchrony: Validation of windowed cross-lagged correlation and -regression with peak-picking algorithm. *PLOS ONE, 14*(2), e0211494. [doi](https://doi.org/10.1371/journal.pone.0211494) | For pixel-based movement (MEA): standardise by the size of each person's region of interest; overview of studies that z-transform each person's series | Size standardisation is established; z-scoring is common inside synchrony |
| Kleinbub & Ramseyer, rMEA (see Preprocessing) | `MEAscale`: each person's series scaled by its standard deviation | Per-person scaling is an alternative |

## Citing the tools (results README, section 9)

`citations.py` holds the citation, full reference and terms of use for every tool above, and writes a "How to
cite" section with a ready-made methods sentence into each run's README, listing only what that run used.
Keep `citations.py` and this file in step.

## Head angles

| Reference | What the app takes | Where | Why |
|---|---|---|---|
| OpenFace wiki, *Output Format* (Baltrusaitis et al.). [link](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Output-Format) | Rotation convention R = Rx·Ry·Rz (pitch, yaw, roll) | `engine.euler_from_matrix`, `upgrade.py` | MediaPipe's head angles are split in the same order, so turn, tilt and roll mean the same as OpenFace's and a tilted head does not inflate the turn |

## Validation and limits

| Reference | What the app takes | Where | Why |
|---|---|---|---|
| Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLoS ONE, 13*(5), e0196391. [doi](https://doi.org/10.1371/journal.pone.0196391) | Posed emotions (actors 01-02, strong intensity and neutral) as a labelled test set for AUs and patterns; CC BY-NC-SA | user guide, section 12 | Free labelled video set for the accuracy check |
| Pexels stock videos (free licence, https://www.pexels.com/license/): clips 8046966, 8047419, 8047232, 4159202, 7218708, 5894600, 5894597, 4820084, 4820859, 7437107, 5309549, 7491440, 8047513, 5252440, 5977460, 5940732, 5977046, 6972528, each at `https://www.pexels.com/video/<id>/` | Public two-person videos for the who-is-who test, and the user-guide screenshots | user guide, section 12 | Anyone can download the same clips and repeat the test; the licence allows showing frames |
| Zhang, S.-H., Li, R., Dong, X., Rosin, P., Cai, Z., Han, X., Yang, D., Huang, H., & Hu, S.-M. (2019). Pose2Seg: Detection free human instance segmentation. *CVPR 2019*. [link](https://openaccess.thecvf.com/content_CVPR_2019/html/Zhang_Pose2Seg_Detection_Free_Human_Instance_Segmentation_CVPR_2019_paper.html) | Heavily overlapping people (their OCHuman benchmark) are a recognised hard case for person detection and pose estimation | user guide (section 1, who-is-who limits) | Why who-is-who can fail when one body covers the other, and why the crop review and the body step "Leave out frames excluded in Review crops" exist |
| Snoek et al. (2023) (see Face: expression patterns) | Cosine-similarity scoring of AU configurations, tested against the app's rule | user guide, section 12 | Did worse on real faces, so the app's rule was kept |
| Zaharieva, M. S., et al. (2024). Automated facial expression measurement in a longitudinal sample of 4- and 8-month-olds: Baby FaceReader 9 and manual coding of affective expressions. *Behavior Research Methods*. [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11335827/) | The caution that AU tools trained on adults need checking on infant faces | user guide (limits) | All four face methods were trained on adults |
