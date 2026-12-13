# Freight rate prediction

This solution estimates the total posted rate for a load. On 4,853 October 2025 loads, CatBoost averaged **$108.24 in absolute error per load**, compared with **$138.28** for a mileage baseline. The final run prices 12,000 November and December loads and produces a daily forecast for the fixed December route.

## Reproduce the results

Use Python 3.13 and place the four supplied CSVs next to `train.py` with these filenames.

| File | Role |
| --- | --- |
| `train-test.csv` | Labeled January through October 2025 loads |
| `validation.csv` | Unlabeled November and December loads |
| `validation-predictions-template.csv` | Submission IDs and column order |
| `december-chart-inputs.csv` | The Lexington-to-Fort Wayne load on each December date |

Run these commands in PowerShell from the repo root. Training fits several models and can take a few minutes.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

In Git Bash on Windows, use `./.venv/Scripts/python.exe` in the same commands. On macOS and Linux, use `./.venv/bin/python`. To read the input files from another folder, add `--data-dir "PATH"` to the training command.

## How the model was chosen

The baseline uses the median rate per mile for a given equipment type and distance band. Huber regression and CatBoost also predict dollars per mile. Their inputs include equipment, weight, locations, direction, distance, and date. The script treats zero and negative weights as missing. A lookup built from the training rows supplies city coordinates where needed, including for the fixed route.

January through July trained the models for the August test. Adding August to training gave a second test on September. CatBoost using shipment inputs had the lowest average error across both months. Adding the market index helped in August and increased error in September. Adding the quote signal increased error in both months.

October was reserved for a separate check after model selection. A second check held eight cities out of training and measured performance on September loads involving those cities. The chosen CatBoost model was then fitted on all 48,000 labeled loads. Predictions are matched to the template by `load_id`.

## Submission files

- [Predictions CSV](validation_predictions.csv) contains 12,000 rows with the columns `load_id,predicted_rate`.
- [Freight rate report](output/pdf/freight_rate_report.pdf) explains the validation split and model choice and includes the December chart.

Training also writes `december_predictions.csv` and `validation_metrics.json`. Spotter's scorer checks the two prediction files and creates `scorer_results/candidate_december.png`. Spotter evaluates accuracy against the actual November and December rates it holds.
