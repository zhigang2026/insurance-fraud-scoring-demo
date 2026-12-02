# Motor Insurance Fraud Scoring Demo

[简体中文](README.md)

Claims teams see different information at intake and after document review. This runnable demo scores the same synthetic claims at both points to show how to enforce feature boundaries, calibrate probabilities, and model the cost of referring claims for manual review.

| Stage | Available information | Purpose |
| --- | --- | --- |
| **T0 · At intake** | Claim amount, reporting delay, policy age, and recent claims | Triage before document review |
| **T1 · After review** | T0 fields, missing-document count, and estimate difference | Reassess priority with additional information |

## Run locally

Use Python 3.11 or 3.12, preferably in a virtual environment.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m streamlit run app.py
python -m unittest -v
```

The CLI prints a JSON report. The bilingual Streamlit app lets you edit a synthetic claim, change the assumed cost of missed fraud, and inspect reliability curves and confusion-matrix counts on the holdout set.

## Evaluation

The dataset contains 6,000 synthetic claims (seed 42). Training, calibration, and holdout use three disjoint chronological windows. A stage-specific allowlist excludes deliberately leaked closure status, the outcome label, record IDs, and split dates. Strict scoring also rejects unexpected inputs. Independent gradient-boosted tree ensembles are calibrated on the middle window with a sigmoid. The later window is held out for evaluation.

| Score | ROC AUC ↑ | Average precision ↑ | Brier score ↓ | Referral rate | Scenario cost ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| T0 raw | 0.561 | 0.248 | 0.1723 | 48.7% | 1,741 |
| T0 calibrated | 0.561 | 0.248 | 0.1676 | 76.0% | 1,618 |
| T1 raw | 0.715 | 0.403 | 0.1528 | 40.5% | 1,270 |
| T1 calibrated | 0.715 | 0.403 | 0.1513 | 52.0% | 1,256 |

The default holdout contains 2,030 claims. Scenario cost assigns one unit to a false positive and five to a false negative. The corresponding referral threshold is 1/6. The simulation deliberately gives T1 more predictive information. These numbers describe the synthetic benchmark only and cannot establish performance on real claims.

The code is an independently written example, with all data generated at runtime. The code is available under the [MIT License](LICENSE).
