# Crop Disease Detection and Early Warning System

An end-to-end crop disease system: a CNN classifies leaf photos into 38 crop/disease classes, an LSTM forecasts 7-day disease risk from weather, and a fusion model combines the two. It is served by a FastAPI backend to a Flutter app, with a separate Streamlit dashboard.

The repository also contains a study comparing Linear SVM, Random Forest and EfficientNet-B4 on the same data.

## Results at a glance

| Condition | Dataset | Model | Accuracy | Macro F1 |
|---|---|---|---:|---:|
| Controlled (lab) images | PlantVillage validation, 8,146 images | CNN v1 | **99.51%** | 0.9928 |
| Controlled (lab) images | PlantVillage test, 8,146 images | CNN v2 (used by the app) | **98.99%** | not recorded |
| Real-world (field) images | PlantDoc test, 219 images | CNN v1 | **32.88%** | 0.3186 |
| Real-world (field) images | none available | CNN v2 (used by the app) | **not measured** | not measured |

**The app's real-world accuracy is currently unknown.** The app runs CNN v2, which was fine-tuned on every PlantDoc split, including the test split. Scoring it on PlantDoc would be testing on training data. CNN v1 never saw PlantDoc, so 32.88% is the only valid field result here, and it shows how poorly lab accuracy carries over to field photos. Measuring v2 needs a new, unseen set of field images.

These scores are for the classifier on whole images. They do not include the quality check and leaf segmentation that the API runs first.

## Detailed results

### Controlled images: three-model comparison

All models were scored on the same PlantVillage validation split (8,146 images, 38 classes).

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Linear SVM | 64.08% | 0.5782 | 0.6372 | 0.5961 | 0.6496 |
| RBF SVM (Nystroem approximation) | 56.51% | 0.5748 | 0.5734 | 0.5147 | 0.5789 |
| Random Forest (300 trees) | 81.46% | 0.7603 | 0.8084 | 0.7674 | 0.8102 |
| **EfficientNet-B4 (CNN v1)** | **99.51%** | **0.9942** | **0.9916** | **0.9928** | **0.9951** |

- The SVMs and Random Forest use 8,196 handcrafted features (HSV colour histograms and HOG) and a 9,299-image training subset. The CNN trained on all 38,013 training images, so the gap reflects data as well as architecture.
- This split was also used to select models, so the scores may be slightly optimistic.

### Real-world images: CNN v1 on PlantDoc

| PlantDoc test variant | Images | Correct | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| All mapped images | 219 | 72 | 32.88% | 0.3186 | 0.3274 |
| Without conflicting-label duplicates | 211 | 70 | 33.18% | 0.3191 | 0.3321 |
| Without any train/test duplicates | 208 | 69 | 33.17% | 0.3158 | 0.3307 |

- Accuracy falls by 66.63 percentage points from PlantVillage to PlantDoc. Likely causes are cluttered backgrounds, uneven light, and several or partly hidden leaves per photo.
- PlantDoc covers 25 of the 38 classes; 17 of its 236 test images have no matching class and are excluded.
- The SVMs and Random Forest were not evaluated on field images.

### Speed and size

End-to-end time per image, including preprocessing but not disk reads. Measured on an Intel i5-13450HX and an RTX 4050 Laptop GPU.

| Model | Device | Single image | Throughput, batch of 32 | Size |
|---|---|---:|---:|---:|
| Linear SVM | CPU | 3.17 ms | 374.35 img/s | 1.38 MB |
| Random Forest | CPU | 75.16 ms | 110.89 img/s | 489.28 MB |
| EfficientNet-B4 | CPU | 773.31 ms | 2.91 img/s | 71.24 MB |
| EfficientNet-B4 | GPU | 97.04 ms | 46.18 img/s | 71.24 MB |

Random Forest uses one thread for single images and all cores for batches.

### Weather, fusion and yield models

| Model | Test result | What it was measured against |
|---|---|---|
| Weather LSTM | MAE 0.0664 (target was below 0.05) | Disease risk scores computed from weather rules |
| Fusion | MAE 0.0170, or 0.0154 calibrated | Targets blended from CNN outputs and the same rule-based scores |
| Yield loss (XGBoost) | MAE 0.0146, R² 0.6781 | Synthetic data |

None of these were checked against observed outbreaks or harvests. They show how well the models reproduce their generated targets, not how well they predict real farm outcomes.

### Where the numbers come from

- Metrics: `models/configs/*_metrics.json` and `standardized_inference_benchmark_v2.json`
- CNN v2, LSTM, fusion and yield: saved outputs in `notebooks/`
- Full analysis: [reports/phase4d_final_comparative_analysis.md](reports/phase4d_final_comparative_analysis.md)
- Figure guide: [reports/figures/cca1/README.md](reports/figures/cca1/README.md)

## How the app analyses a photo

1. **Quality check:** rejects photos that are too blurry, dark, bright, low-contrast or small, and asks for a retake.
2. **Leaf segmentation:** HSV masking and GrabCut separate the leaf from its background.
3. **Classification:** CNN v2 returns the top five classes and flags confidence below 45%.
4. **Weather risk:** the LSTM uses the last 30 days of NASA POWER weather to forecast 26 diseases for 7 days, with a bundled CSV as fallback.
5. **Fusion:** combines the image, weather, crop and growth stage into a risk score with an uncertainty estimate.
6. **Yield and explanation:** estimates yield loss and, on request, returns a Grad-CAM heatmap.

The Flutter app also has history, forecast, crop comparison and treatment recommendation screens, Supabase login and storage, and English, Hindi and Marathi text.

## Project structure

```
crop-disease-detection/
├── backend/
│   ├── api.py                    # FastAPI app and inference pipeline
│   └── modules/
│       ├── image_quality.py      # Photo quality check
│       ├── leafseg.py            # Leaf segmentation
│       └── disease_localisation.py  # Lesion area and severity from Grad-CAM
├── frontend/                     # Flutter app
│   └── lib/                      # config, core, models, providers, screens, services, widgets
├── dashboard/
│   ├── dashboard_clean.py        # Streamlit dashboard (use this one)
│   └── dashboard.py              # Older version
├── scripts/
│   ├── increment_1_cnn.py        # CNN training and PlantDoc fine-tuning
│   ├── increment_2_lstm.py       # Weather LSTM training
│   ├── increment_3_fusion.py     # Fusion and yield model training
│   ├── dataset_protocol.py       # Dataset splits and duplicate checks
│   ├── feature_extraction.py     # HSV and HOG features
│   ├── train_svm.py              # Linear SVM
│   ├── train_rbf_svm.py          # RBF SVM
│   ├── train_random_forest.py    # Random Forest
│   ├── cnn_adapter.py            # CNN loading for evaluation
│   ├── evaluate_cnn.py           # CNN v1 on PlantVillage and PlantDoc
│   ├── benchmark_inference.py    # Speed benchmark
│   ├── generate_phase4d_figures.py
│   └── generate_cca1_graphs.py
├── notebooks/                    # Notebook versions, with training output
├── models/
│   ├── configs/                  # Class names, model configs, metrics
│   └── weights/                  # Trained models
├── data/                         # Weather data, split manifests, predictions (not in git)
├── reports/                      # Study report and figures
├── archive/increment_1_cnn/      # Datasets, CNN v1 and earlier artifacts (mostly not in git)
├── tests/
├── docs/                         # Project context and April 2026 test report
├── CHANGES.md
└── requirements.txt
```

## Setup

You need Python 3.11 or newer (3.12 was used for testing) and, for the app, the Flutter SDK.

```bash
git clone https://github.com/arya20072004/crop-disease-detection.git
cd crop-disease-detection
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

### Files that are not in git

Datasets, neural network weights, several configs and PNG/SVG figures are ignored by git, so a fresh clone cannot run the API. Get these separately or regenerate them with the training scripts:

| Location | Files |
|---|---|
| `models/weights/` | `best_model_v2.pth`, `best_lstm.pth`, `best_fusion.pth` |
| `models/configs/` | `class_names.json`, `lstm_config.json`, `fusion_config.json`, `yield_model.json`, `calibrators.pkl`, `weather_scaler.pkl` |
| `data/` | `weather_features.csv`, `dcws_scores.csv`, `dashboard_data.csv` |
| `archive/increment_1_cnn/` | `best_model.pth`, `plantvillage dataset/`, `PlantDoc-Dataset/` (study only) |

## Usage

Run all commands from the repository root.

### API

```bash
python -m backend.api
```

The API runs at `http://localhost:8000`, with interactive docs at `/docs`. To save recommendations to Supabase, set `SUPABASE_URL` and either `SUPABASE_SERVICE_ROLE_KEY` or `SUPABASE_ANON_KEY`.

| Endpoint | Purpose |
|---|---|
| `POST /analyze` | Analyse a JPEG, PNG or WebP leaf photo (up to 15 MB) |
| `POST /recommend` | Treatment recommendations |
| `GET /forecast` | 7-day disease risk for a location |
| `GET /compare` | Risk across crop types |
| `GET /historical` | Past risk scores for a disease |
| `GET /config` | Supported crops, growth stages and classes |
| `GET /health` | Health check |

`/analyze` takes its options, such as `crop_type` and `include_gradcam`, as query parameters.

### Mobile app

```bash
cd frontend
flutter pub get
flutter run
```

The default API address is `http://10.0.2.2:8000`, which works from the Android emulator. On a physical device, change it in the app's settings.

### Dashboard

The dashboard looks for its CSV in its own folder, so copy it there first:

```bash
cp data/dashboard_data.csv dashboard/
streamlit run dashboard/dashboard_clean.py
```

### Reproducing the study

```bash
python scripts/dataset_protocol.py
python scripts/train_svm.py
python scripts/train_rbf_svm.py
python scripts/train_random_forest.py
python scripts/evaluate_cnn.py
python scripts/benchmark_inference.py
python scripts/generate_phase4d_figures.py
python scripts/generate_cca1_graphs.py
```

These overwrite the saved models, metrics and figures.

## Tests

```bash
python -m pytest tests/tests.py tests/test_phase1.py tests/test_phase2_svm.py tests/test_phase2_rbf_svm.py tests/test_phase3_random_forest.py tests/test_phase4_cnn_evaluation.py
```

Last run on 26 December 2026, Python 3.12:

| Test file | Result |
|---|---|
| `tests.py` (API and app models) | 16 passed, 3 failed, 1 skipped |
| `test_phase1.py` | 9 passed |
| `test_phase2.py` | 1 passed, 6 failed |
| `test_phase2_svm.py` | 8 passed |
| `test_phase2_rbf_svm.py` | 8 passed |
| `test_phase3_random_forest.py` | 9 passed |
| `test_phase4_cnn_evaluation.py` | 14 passed |

- The three `tests.py` failures upload a plain green square, which `/analyze` rejects with a 422 response.
- `test_phase2.py` looks for old Random Forest filenames and is superseded by the later phase tests.
- `test_phase1.py` needs OpenCV 4; it fails on OpenCV 5, which lacks `cv2.HOGDescriptor`.
- `test_leaf_detect.py` is a manual script that needs Segment Anything. See [CHANGES.md](CHANGES.md).

## Known limitations

- Performance on field photos is the main weakness, and the deployed model has no valid field score.
- The Flutter app sends the location, crop and farm details to `/analyze` as form fields, but the API reads them as query parameters. They are ignored, so the API uses its defaults (Tomato, fruiting stage, Pune) for weather risk, fusion and yield. The CNN classification is not affected.
- `/result/{job_id}` and `/explain/{job_id}` always return 404 because nothing creates jobs. Use `include_gradcam=true` on `/analyze` instead.
- `dashboard/dashboard.py` is saved as UTF-16, so Python cannot run it.

## Datasets

- **PlantVillage:** 54,305 lab images in 38 classes, split into 38,013 training, 8,146 validation and 8,146 test images.
- **PlantDoc:** field images. 4,839 were used to fine-tune CNN v2; the 236-image test split was used to evaluate CNN v1.

## License

The code is under the [MIT License](LICENSE). The PlantVillage and PlantDoc photos have their own terms.
