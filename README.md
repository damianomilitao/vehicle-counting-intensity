# Temporal image-intensity vehicle counting: code, data and results

Archived version: https://doi.org/10.5281/zenodo.24434282

Code, annotations, extracted signals and results of the article

F. S. Rodrigues, J. S. Dominguez, R. Fabbri, J. T. de Assis and D. S. Militão,
"Temporal Image-Intensity Analysis for Low-Cost Vehicle Counting: Event-Level Evaluation and Sensitivity to Spatial Resolution," *IEEE Access* (under review).

The method follows the mean gray level of a polygonal region of interest (ROI) covering one lane,
computes its absolute deviation from a median baseline and counts vehicles as peaks with a threshold
in gray levels and a minimum separation in seconds. It is compared with frame differencing, an MOG2
virtual loop and YOLOv8n + ByteTrack on the same ROIs and against an adjudicated two-annotator ground truth.

## Layout

- `tvic.py`: the method: ROI handling, streaming signal extraction, baselines (global, centered moving and causal median), peak detection, camera-motion estimation.
- `baselines.py`: frame differencing, MOG2 virtual loop, YOLOv8n + ByteTrack (Ultralytics).
- `evaluation.py`: event lists and one-to-one matching.
- `annotate.py`, `estabilizar.py`, `*.bat`: annotation tool (ROI drawing, event marking) and camera-motion estimation, with Windows shortcuts.
- `experiments/`: every script and data file used for the results of the article (below).
- `original_code/`: processing script of the original submission (Listing 1 of its Supporting Information), kept unchanged for reference.

### `experiments/`

- `common.py`, `core.py`: recordings, evaluation windows, time base, calibration/test split, matching, detectors, calibration grids.
- `timestamps.py`: decoded timestamp of every frame (`ts/`); all event times are taken from these timestamps.
- `retime_annotations.py`: conversion of the annotation times to decoded time (run once; the consensus lists keep the frame indices of the marks they were formed from).
- `timebase_check.py`: comparison of the decoded timestamps with t = k/f and of the results obtained in the two time bases.
- `resample.py`, `fullextract.py`: ROI signals at the 99 + 3 processing sizes in one decoding pass (exact OpenCV `INTER_AREA`/`INTER_LINEAR` weights), frame differencing, Monte Carlo and sensitivity ROIs.
- `signals_streaming.py`: full-resolution signals with the streaming implementation, with and without camera-motion compensation.
- `mog2_signals.py`, `yolo_run.py`: MOG2 occupancy and YOLOv8n + ByteTrack tracks (calibration and test segments in separate runs).
- `analysis_main.py`: per-recording calibration, test results of all methods (tolerances 1.0, 1.5 and 2.0 s), bootstrap CIs.
- `analysis_extra.py`: transfer from Video A, rain/night transfer, camera motion on/off, resolution sweep, sensitivity, error list, detector vs. each annotator, check of the global median against frames far from every reference event.
- `wstar.py`: stability of the resolution transition w* (tolerances, two-stage bootstrap, leave-one-out, calibration segments).
- `mc_signals.py`, `montecarlo.py`: Monte Carlo evaluation (perturbed-ROI signals, one ROI per trial; parameters drawn from the joint calibration plateau). `polyfill.py`: pixel mask of many convex polygons at once, identical to that of `cv2.fillPoly` (used by `mc_signals.py`, which checks it against `cv2.fillPoly` while it runs).
- `agreement.py`, `dataset_table.py`, `paired_bootstrap.py`: inter-annotator agreement, data-set table and reference-count uncertainty, paired differences between methods.
- `fail_montage.py`, `fail_examples.py`, `carry_classification.py`: frames and signals used to classify the errors; example figure (pixelated); transfer of the classification of the previous evaluation (`fail/errors_classified_previous.csv`, times k/f) to the decoded time base.
- `dusk.py`: dusk recording of the Olaria camera (Supplementary Table S3c): signal extraction with decoded timestamps and the global, centered moving and causal median baselines.
- `make_tables.py`, `make_figures.py`: all tables (`tables/`, `si_tables/`) and figures (`figures/`).
- `timing/`: timing protocol (`medir_tempo.py`: Videos E and B; `medir_tempo2.py`: complete smartphone pipeline with camera-motion estimation, Videos B, H and I; Windows shortcuts). The reported timings (`results/timing_pc*.json`) were measured in one session on 6 December 2026; the earlier session of 20 November 2026, used in the previous version of the manuscript, is kept as `results/timing_pc_20261120.json` and `timing_pc_yolo_20261120.json`.
- `rois/`: ROI polygons (normalized coordinates).
- `gt/`: event lists of each annotator (`*_A.csv`: F. S. Rodrigues; `*_B.csv`: second annotator; index of the marked frame and its decoded time), consensus lists (time, class, origin and the frame indices of the marks of each event) and `adjudication_decisions.csv`.
- `stab/`: camera-motion transforms (current frame to anchor frame, normalized coordinates).
- `ts/`: decoded timestamps (s) of every frame.
- `full/`, `sig/`, `bsig/`, `yolo/`, `dusk/`: extracted signals, MOG2 occupancy, YOLO tracks (frame index of every box) and the signals of the dusk recording.
- `results/`: all result files; `fail/errors_classified.csv`: every error with its cause.
- `videos/`: place for the recordings (see `videos/README.txt`).

## Recordings

- `A` (Video A): smartphone, site 1, day (transfer test only).
- `B` (Video B): smartphone, site 2, day, 60-frames/s file, evaluated 0–125 s.
- `olaria_dia` (Video C): Olaria camera, sunny day.
- `olaria_tarde_chuva` (Video D): Olaria camera, rain.
- `olaria_noite` (Video E): Olaria camera, night.
- `raul_tarde_chuva` (Video F): Raul Sertã camera, rain.
- `raul_noite` (Video G): Raul Sertã camera, night.
- `S1` (Video H): smartphone, site 1, rain, through window glass.
- `S2` (Video I): smartphone, site 1, rain.
- `olaria_transicao`: Olaria camera at dusk, 20 November 2026; two intervals annotated, before sunset (17:56–18:05) and after it (18:10–18:19) (supplementary test, not in the pooled results).

Event times are the decoded timestamps of the frames. The evaluation intervals of B (125 s) and of the camera recordings (300 s) were set on the display of the annotation tool, which showed t = k/f; they comprise the frames listed by `dataset_table.py` (decoded durations 125.0 s and 255.6-309.0 s). Calibration segment: first 40 % of each evaluation interval (decoded time); test segment: remaining 60 %.

## Reproducing the results

Requirements: Python ≥ 3.10 with `opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`
(`pip install -r requirements.txt`); `ultralytics` and `psutil` only for the YOLO baseline and the timing.

Without the videos (from the released signals, tracks and annotations):

```
python experiments/dataset_table.py
python experiments/agreement.py
python experiments/analysis_main.py
python experiments/analysis_extra.py
python experiments/paired_bootstrap.py
python experiments/wstar.py
python experiments/timebase_check.py
python experiments/montecarlo.py        # parameters only, unless the perturbed-ROI signals are present
python experiments/dusk.py evaluate
python experiments/make_tables.py
python experiments/make_figures.py
```

With the videos in `experiments/videos/` (signal extraction, baselines and timing):

```
python experiments/timestamps.py
python experiments/fullextract.py
python experiments/signals_streaming.py
python experiments/mog2_signals.py
python experiments/yolo_run.py B olaria_dia olaria_tarde_chuva olaria_noite raul_tarde_chuva raul_noite S1 S2
python experiments/mc_signals.py         # perturbed-ROI signals of the Monte Carlo evaluation (large; not archived)
python experiments/timing/medir_tempo.py
python experiments/timing/medir_tempo2.py
```

`fail_examples.py` (error examples) also needs the videos.

## Data availability

The smartphone recordings (A, B, H, I) are deposited on Zenodo in a separate record with restricted access (https://doi.org/10.5281/zenodo.24434433), because they show license plates and passers-by; access is granted upon request for research use. The surveillance-camera
recordings (C–G and the dusk recording) were made from the public live streams of the Programa Nova Friburgo Cidade Inteligente
(https://nfci.pmnf.rj.gov.br/camerasaovivo.html). Their use is authorized by the Central de Monitoramento
(Prefeitura Municipal de Nova Friburgo, Ofício SESOP No. 000078/2026) exclusively for academic research,
and their redistribution to third parties without prior authorization is not allowed (LGPD, Law
13.709/2018). They are therefore not included; requests can be sent to the corresponding author
(dmilitao@iprj.uerj.br) and will be forwarded to the Central de Monitoramento. Their ROIs, annotations,
extracted signals, detections and results are included. Without the recordings, every accuracy result can
be recomputed (calibration and evaluation of all methods, confidence intervals, transfer, sensitivity and
resolution analyses, w* stability and the Monte Carlo trials with the parameters varied); the signal
extraction, including the perturbed ROIs of the Monte Carlo evaluation, the camera-motion estimation, the
MOG2 and YOLO runs, the visual classification of the errors and the timings require the recordings. Image credit: Central de Monitoramento – Programa Nova Friburgo Cidade Inteligente,
Prefeitura Municipal de Nova Friburgo.

## License

The code and the released data files are distributed under the MIT License (see `LICENSE`).
