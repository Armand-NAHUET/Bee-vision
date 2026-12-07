# Bee Vision: detecting and tracking bees with YOLO
 
Detect and track bees in images and video with YOLO26, and compare models and tracking methods with quantitative metrics.
 
**Trained models:** https://huggingface.co/Armand-NAHUET/bee-vision-yolo26
 
Bees are small, numerous and often overlapping, which makes them a demanding test for object detectors. This project provides:
 
- **Detection**: two single-class YOLO26 models (nano and small) fine-tuned on a bee dataset at 1280 px.
- **Preprocessing**: optional border cropping and CLAHE contrast enhancement, to measure their effect on detection.
- **Evaluation**: tools to compare models (precision, recall, F1), export Ultralytics metrics (mAP, curves, confusion matrix) and measure inference time.
- **Tracking**: a comparison of ByteTrack, BoT-SORT and BoT-SORT + ReID on a video, scored with HOTA, IDF1 and MOTA.
 
Ferrandi · Huet · Cosse
 
## Pretrained models
 
The trained weights are published on Hugging Face: **[Armand-NAHUET/bee-vision-yolo26](https://huggingface.co/Armand-NAHUET/bee-vision-yolo26)**.
 
| File | Model | mAP50 | mAP50-95 |
|---|---|---|---|
| `yolo26n_bee_v1.pt` | YOLO26 nano | 0.968 | 0.682 |
| `yolo26s_bee_v1.pt` | YOLO26 small | 0.972 | 0.756 |
 
These are validation-split metrics recorded during training, not test-set results. Use `export_metrics.py` or `compare_models.py` for a held-out evaluation.
 
To use them with this project, download them into `data/models/`:
 
```bash
pip install huggingface_hub
```
 
```python
from huggingface_hub import hf_hub_download
 
for name in ("yolo26n_bee_v1.pt", "yolo26s_bee_v1.pt"):
    hf_hub_download("Armand-NAHUET/bee-vision-yolo26", name, local_dir="data/models")
```
 
Or from the command line:
 
```bash
curl -L --create-dirs -o data/models/yolo26n_bee_v1.pt https://huggingface.co/Armand-NAHUET/bee-vision-yolo26/resolve/main/yolo26n_bee_v1.pt
curl -L --create-dirs -o data/models/yolo26s_bee_v1.pt https://huggingface.co/Armand-NAHUET/bee-vision-yolo26/resolve/main/yolo26s_bee_v1.pt
```
 
To run a model directly, without this project:
 
```python
from ultralytics import YOLO
 
model = YOLO("data/models/yolo26s_bee_v1.pt")
results = model.predict("image.jpg", imgsz=1280, conf=0.25)
```
 
Use `imgsz=1280`, the size the models were trained at.
 
## Contents
 
```
config.py                    shared paths and parameters (read this first)
vision/                      shared code
    images.py                reading images/labels, cropping, CLAHE
    detection.py             IoU, matching predictions to labels, precision/recall/F1
    tracking.py              tracking metrics (HOTA, IDF1, MOTA…, TrackEval formulas)
    files.py                 CSV writing, weights check
 
train.py                     train a model, then evaluate it on the test split
compare_models.py            compare several models: statistics + figures
export_metrics.py            P, R, F1, mAP, curves and confusion matrix (via model.val)
measure_time.py              time per image: preprocessing / inference / postprocessing
compare_trackers.py          compare tracking methods on a video
evaluate_trackers.py         evaluate existing tracking files (with or without ground truth)
preview_clahe.py             show before / after CLAHE
explore_preprocessing.py     histogram, CLAHE, Fourier spectrum (abandoned lead)
```
 
## Installation
 
Python 3.9 or newer.
 
```bash
pip install -r requirements.txt
```
 
The starting weights (`yolo26n.pt`, `yolo26s.pt`) are downloaded automatically by Ultralytics if they are not in the current folder. A CUDA GPU greatly speeds up training and detection, but is not required.
 
## Data layout
 
Data is not versioned. By default, scripts look for it in `data/` and write their results to `output/`.
 
```
data/
├── continuous_bee_dataset/             full dataset
│   ├── images/
│   └── labels/                         one .txt per image, YOLO format
├── continuous_bee_dataset_training/    randomly split dataset
│   ├── training/{images,labels}
│   ├── val/{images,labels}
│   └── test/{images,labels}
├── models/
│   ├── yolo26n_bee_v1.pt               trained weights (see "Pretrained models")
│   └── yolo26s_bee_v1.pt
├── videos/best_video.mp4               video to track
└── gt/gt.txt                           video ground truth, MOTChallenge format (optional)
```
 
The `training` / `val` / `test` split must be made before training: this repository does not contain a script for it.
 
To use other locations, set two environment variables (or edit `config.py`):
 
```powershell
# Windows (PowerShell)
$env:VISION_DATA = "C:\Users\me\Downloads\Dataset"
$env:VISION_OUTPUT = "C:\Users\me\Desktop\Bee Vision"
```
 
```bash
# Linux / macOS
export VISION_DATA=~/Dataset VISION_OUTPUT=~/results
```
 
The weights to compare, the crop margins, the thresholds (confidence 0.25, IoU 0.5) and the image size (1280) are also set in `config.py`.
 
## Usage
 
Every script prints its help with `--help`. The `--max-images` (or `--n-images`) options give a quick test on a few images.
 
### 1. Train
 
```bash
python train.py                                           # yolo26n, 50 epochs -> run yolo26n_bee_v1
python train.py --weights yolo26s.pt --batch 4            # -> run yolo26s_bee_v1
```
 
The script writes `data.yaml`, trains, then prints mAP50 and mAP50-95 on the test split. The run name defaults to `<starting weights>_bee_v1` (change it with `--name`). The weights are in `continuous_bee_dataset_training/runs/<name>/weights/best.pt`: copy them to `data/models/<name>.pt` to compare them. On out-of-memory errors, lower `--batch`.
 
### 2. Compare models
 
```bash
python compare_models.py                         # test split
python compare_models.py --split val --show      # validation split, figures on screen
```
 
The compared models are listed in the `MODELS` dictionary at the top of the script. Each entry can set the image size (`imgsz`), the preprocessing (`"original"`, `"gray"` or `"clahe"`) and `ignore_class` for a COCO model not trained on bees. To measure the effect of CLAHE, add the same model with `preprocessing="clahe"`.
 
Results in `output/`: one CSV row per image and per model, a summary in the terminal, and figures in `visual_comparisons/` (labels in green, predictions in red).
 
The `test` split should only be used for the final evaluation; use `val` for experiments.
 
### 3. Detailed metrics and execution time
 
```bash
python export_metrics.py --split test
python measure_time.py --passes 3
```
 
`export_metrics.py` creates a folder per model in `output/metrics/` (precision/recall/F1, mAP, confusion matrix) and a `metrics_summary.csv`. The mAP and curves use the standard threshold of 0.001; the confusion matrix uses the confidence threshold from `config.py`. `measure_time.py` discards the first predictions (warm-up) and counts neither image reading nor cropping.
 
### 4. Track bees in a video
 
```bash
python compare_trackers.py --max-images 100              # quick test
python compare_trackers.py --no-clahe --methods bytetrack botsort
```
 
For each method, the script produces in `output/tracking/` an annotated video, the positions in MOTChallenge format (`predictions/`) and a `metrics.csv` table. If `data/gt/gt.txt` exists, it computes HOTA, DetA, AssA, IDF1, MOTA and the number of identity switches.
 
To analyze existing results in detail (including without ground truth):
 
```bash
python evaluate_trackers.py --trackers output/tracking/predictions/*.txt
python evaluate_trackers.py --gt data/gt/gt.txt --trackers output/tracking/predictions/*.txt --out output/tracking/report
```
 
Without ground truth, only approximate stability indicators are computed (track length, gaps, likely identity switches).
 
### 5. Explore preprocessing
 
```bash
python preview_clahe.py --preprocessings original gray clahe
python explore_preprocessing.py
```
 
## Evaluation principles
 
- **Cropping.** Image borders are removed before any detection (`MARGINS` in `config.py`). Labels are recomputed: a box that sticks out is clipped, a box entirely outside the area is removed. The same margins are used everywhere, including tracking (positions are then put back in the frame of the original video). Models are trained on full images; cropping only applies at inference and evaluation.
- **Detection.** Predictions are processed by decreasing confidence, and each one is matched to the free label with the best IoU. It counts as a true positive if the IoU reaches 0.5 (and the class matches). The rest gives false positives and false negatives.
- **CLAHE.** Adaptive histogram equalization on the grayscale image, rendered on 3 channels for YOLO.
- **Tracking.** HOTA, DetA, AssA and LocA are averaged over IoU thresholds from 0.05 to 0.95; IDF1, MOTA and identity switches use an IoU of 0.5. The formulas are those of TrackEval. The ground truth is restricted to the cropped area, and rows whose confidence is 0 are ignored (MOTChallenge convention).
 
## Notes
 
- The image size (`imgsz`) must be the one used when training the evaluated model (see `args.yaml` in its `runs` folder).
- Detecting bees is hard because they are small and numerous: a large image size (1280) helps, at the cost of memory and speed.
 
## License
 
Released under the **GNU AGPL-3.0** (see `LICENSE`), the license of Ultralytics YOLO, on which this project and the trained models are built. The dataset may carry its own terms; check them before reuse.
