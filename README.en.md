# Raspberry Pi Edge System for Disaster Risk Assessment

[简体中文](README.md) · English

This project estimates the risk of casualties after a disaster. It takes a snapshot of field conditions, such as the type and severity of the disaster, the proportion of collapsed buildings, the estimated number of people trapped, and the expected time for rescuers to arrive. It returns a risk score and one of four severity levels.

During training, DeepSeek generates reference labels for disaster scenarios. A smaller LightGBM model learns to approximate those scores. The trained model runs locally on a Raspberry Pi 5 without an internet connection or an API key. This makes it possible to produce an initial risk assessment when connectivity is limited. The system is a prototype for investigating how offline scoring could support early response planning.

## Quick start

Use Python 3.11 or later. Run the following commands from the repository root. The repository does not include the trained `student/model.pkl` or optional `student/calibrator.pkl`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Train a demo model using the included historical records and the local rule-based teacher. This workflow requires no API key.

```bash
python3 tools/csv_to_jsonl.py data/starter_real.csv --out data/raw_samples.jsonl
python3 scripts/run_labeling.py --provider mock
python3 scripts/filter.py
python3 student/train.py
```

Training writes `student/model.pkl`. If you already have a compatible model, place it at that path or pass `--model /path/to/model.pkl` to `deploy/inference.py`. With no calibrator installed, inference uses the uncalibrated model score.

## Run an assessment

Pass a JSON object describing one scenario.

```bash
disaster_sample='{
  "disaster_type": "earthquake",
  "magnitude": 7.5,
  "building_collapse_rate": 0.4,
  "estimated_trapped": 50,
  "temperature_c": 5,
  "hours_since_disaster": 12,
  "rescue_eta_hours": 4,
  "road_accessibility": 0.3,
  "medical_accessibility": 0.5,
  "rescue_skill_level": 0.5,
  "night_time": 1,
  "holiday_event": 0
}'
python3 deploy/inference.py --json "$disaster_sample"
```

The command returns `score` (0–100) and `risk_level`. The short output uses the Chinese labels below. The exact score depends on the trained model and any calibration.

| Score | `risk_level` in short output | `level` in full output |
| --- | --- | --- |
| 0 to below 25 | 一般 | `GENERAL` |
| 25 to below 50 | 较大 | `LARGE` |
| 50 to below 75 | 重大 | `MAJOR` |
| 75 to 100 | 特别重大 | `EXTREME` |

Use `--full` for the detailed JSON report, including SHAP feature contributions, a generated explanation, and rule-based response suggestions. You can also attach a device ID and coordinates. Some report text is currently in Chinese.

```bash
python3 deploy/inference.py --full --json "$disaster_sample"
```

For batch inference, use a JSONL file with one input object per line. The quick-start CSV conversion produces a file in this format.

```bash
python3 deploy/inference.py --file data/raw_samples.jsonl
python3 deploy/inference.py --file data/raw_samples.jsonl --full
```

A Chinese-language interactive prompt is available via `python3 tools/predict_interactive.py`.

## Input fields

| Field | Description |
| --- | --- |
| `disaster_type` | `earthquake`, `flood`, `urban_fire`, `forest_fire`, or `landslide` |
| `magnitude` | Earthquake magnitude or the mapped severity of another disaster type |
| `building_collapse_rate` | Estimated fraction of buildings that collapsed, from 0 to 1 |
| `estimated_trapped` | Estimated number of people trapped |
| `temperature_c` | Ambient temperature in °C |
| `hours_since_disaster` | Hours elapsed since the event |
| `rescue_eta_hours` | Estimated time until rescuers arrive, in hours |
| `road_accessibility` | Road accessibility, from 0 to 1 |
| `medical_accessibility` | Access to medical resources, from 0 to 1 |
| `rescue_skill_level` | Rescue team skill level, from 0 to 1 |
| `night_time` | `1` for a nighttime event, otherwise `0` |
| `holiday_event` | `1` during a holiday or major event, otherwise `0` |

The model encodes these inputs as 16 features. To import your own records, follow the [CSV template](data/template.csv) and [data schema (Chinese)](docs/data_schema.md). The CSV converter expects the first eight field names in the table and accepts optional event metadata. The JSON interface also accepts the four additional inputs.

## DeepSeek labeling and model evaluation

To use DeepSeek for dataset labeling, set `DEEPSEEK_API_KEY` in `.env` and check the `teacher` section of [`config.yaml`](config.yaml). Copy `.env.example` if you need to create `.env`. Run the following with your imported training samples in `data/raw_samples.jsonl`.

```bash
python3 scripts/run_labeling.py --provider deepseek
python3 scripts/filter.py
python3 student/train.py
python3 student/evaluate.py
```

If you have already run the mock workflow, rerun the labeling command with `--reset` to replace its cached labels and failed-sample records.

To fit the optional isotonic calibrator, provide a separate labeled JSONL file with `input` and reference `score` fields. Run the command with a freshly trained model and no existing `student/calibrator.pkl`.

```bash
python3 student/calibration.py --fit --eval-data path/to/calibration.jsonl
```

### Reported results

The [Chinese README](README.md) reports the following results on 138 scenarios generated by the DeepSeek teacher.

| Metric | Before calibration | After calibration |
| --- | ---: | ---: |
| RMSE | 8.03 | 5.92 |
| MAE | 5.99 | 3.60 |
| Risk-level agreement with teacher labels | 91.3% | 96.4% |

These figures measure agreement with teacher-generated labels. The calibration script reports before-and-after scores on the data used to fit the calibrator. Evaluating performance on real disasters would require independently labeled data.

Use `python3 deploy/benchmark.py` to measure single-scenario scoring latency on your device. The [checked-in benchmark log](deploy_benchmark.txt) records a P99 of 0.079 ms for 1,000 calls after 50 warm-up calls. The log does not specify the hardware for that run.

## Repository layout

| Path | Contents |
| --- | --- |
| [`data/`](data/) | Historical records and a CSV import template |
| [`scripts/`](scripts/) | Sample generation, teacher labeling, and quality filtering |
| [`teacher/`](teacher/) | DeepSeek client, rule-based teacher, and prompt templates |
| [`student/`](student/) | Feature encoding, LightGBM training, evaluation, and calibration |
| [`deploy/`](deploy/) | Local inference and latency benchmarking |
| [`tools/`](tools/) | CSV conversion and interactive inference |
| [`docs/`](docs/) | Data schema documentation |
