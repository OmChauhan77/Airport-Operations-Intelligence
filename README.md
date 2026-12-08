# Multi-Camera People Counting and Ground-Plane Tracking

An offline multi-camera people detection and tracking pipeline for the [WILDTRACK dataset](https://www.vision.rwth-aachen.de/page/wildtrack). It processes synchronized views from seven calibrated cameras, detects people, tracks them within each view, projects detections onto a shared ground plane, fuses observations, and assigns global track IDs. It can also evaluate predictions against WILDTRACK ground truth and provide a live dashboard over HTTP and WebSocket.

## Example output

The repository includes sample top-down ground-plane visualizations under [`output/`](output/). Green circles and labels are tracked people and global IDs; gray crosses are ground-truth positions when evaluation data is available.

![Example ground-plane tracking output](output/00000050.png)

These are still frames, not a video. Generate a new set of visualization frames with the run command below. To make a video, encode the resulting numbered PNGs with a tool such as FFmpeg:

```bash
ffmpeg -framerate 2 -i output/%08d.png -c:v libx264 -pix_fmt yuv420p output/tracking.mp4
```

The sample images in this repository are spaced at five frame indices (for example `00000000.png`, `00000005.png`). For video encoding of those samples specifically, use a glob input or copy them into a consecutively numbered sequence first; the command above is intended for a freshly generated sequence whose frame indices are consecutive.

## Performance and evaluation

The pipeline reports accuracy metrics when run with ground-truth evaluation enabled. Values depend on the dataset frames and configuration, so use the JSON printed by your own run rather than treating the sample visualization as a benchmark.

| Metric | Meaning |
| --- | --- |
| `count_mae` | Mean absolute error in people count per frame |
| `modp` | Mean matched ground-plane position error, in meters |
| `mota` | Multiple Object Tracking Accuracy |
| `idf1` | Identity F1 score |
| `id_switches` | Number of ground-truth identities matched to a different global ID over time |
| `fp` / `fn` | False positives / false negatives across evaluated frames |

Inference throughput is hardware-dependent. The program currently does not record elapsed processing time or FPS, so no runtime figure is reported here. The dataset's configured `fps: 2` is its annotated sampling rate, not the pipeline's processing speed.

### Reported 20-frame evaluation

The following results were supplied from a previous 20-frame run. They are included as reported results and have not been independently reproduced in this environment. The `min_views: 2` setting requires a person to be observed in at least two cameras before fusion accepts the observation.

| Configuration | Count MAE | FP | FN | MODP (m) | MOTA | IDF1 | ID switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 72.6 | 1552 | 176 | 0.23 | -1.94 | 0.38 | 145 |
| After projection, fusion, and threshold fixes | 12.35 | 400 | 233 | 0.22 | -0.09 | 0.49 | 59 |
| After fixes with `min_views: 2` | 13.5 | 92 | 362 | 0.19 | 0.27 | 0.56 | 11 |

Reported changes included rejecting image rays that do not intersect the ground plane, filtering projected points outside the WILDTRACK ground bounds (with a 1 m margin), disabling noisy per-camera velocity gating for fusion, setting detector confidence to `0.5`, and setting the fusion distance gate to `0.8 m`. The projection and bounds filters reportedly removed 73 of 170 stray observations.

The reported validation found approximately 10 cm median projection error against ground-truth bounding boxes. It also identified per-view person detection as the main remaining accuracy limit: YOLOv8n/s reportedly recalled only about 40–50% of people in crowded, occluded views, with roughly 20 false detections per frame. `min_views: 2` substantially reduced false positives and ID switches, while increasing missed detections. These accuracy figures are specific to the supplied run and configuration; they are not runtime or FPS benchmarks.

## Requirements

- Python 3.10 or newer recommended
- WILDTRACK dataset files (download is approximately 7 GB)
- Optional NVIDIA GPU with a compatible PyTorch/CUDA setup for accelerated inference

Install dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The default detector configuration uses `yolov8n.pt`; the weights are included in this repository. The included `config/config.yaml` has a placeholder dataset path. Update `dataset.root` to your extracted WILDTRACK directory, or pass `--root` when running a command.

## Get the dataset

The project includes a downloader:

```bash
python main.py download --dst data/Wildtrack
```

Alternatively, obtain WILDTRACK from its official project page, extract it, and point `dataset.root` to the directory containing `Image_subsets/`, `calibrations/`, and `annotations_positions/`.

## Run offline tracking

Process the dataset and print ground-truth metrics:

```bash
python main.py run --root data/Wildtrack
```

Limit the run and write visualizations plus a JSON result file:

```bash
python main.py run --root data/Wildtrack --frames 50 --visualize --out output
```

This writes numbered ground-plane PNGs and `output/tracking_results.json`. Use `--no-eval` to skip evaluation, `--json-out path.json` to choose a result path, or `--config path/to/config.yaml` to load another configuration.

## Live dashboard

Replay the dataset through the API and dashboard:

```bash
python main.py serve --root data/Wildtrack --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The dashboard shows camera feeds, camera fields of view, current tracks and counts, and controls for enabling or disabling cameras. The API also exposes `GET /api/tracking/summary`, `GET /api/tracking/people`, and `WS /ws/tracking`.

## Configuration

Edit [`config/config.yaml`](config/config.yaml) to change the detector model, confidence threshold, inference image size, device (`auto`, `cpu`, or `cuda:0`), local tracker, multi-view fusion gates, global tracker settings, and evaluation matching distance. The default setup uses YOLOv8, ByteTrack when `supervision` is available, calibrated ground-plane projection, and a global Kalman tracker.

## Project layout

- `main.py` — command-line interface for offline runs, serving, and dataset download
- `pipeline.py` — end-to-end synchronized multi-camera pipeline
- `detection/`, `tracking/`, `geometry/`, `ingestion/` — detection, association, calibration projection, and frame loading
- `evaluation/` — ground-truth tracking metrics
- `visualization/` — ground-plane frame rendering
- `api/` — FastAPI/WebSocket server and dashboard
