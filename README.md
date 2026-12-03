# Early Prediction of Lithium-Ion Battery Cycle Life

Can we tell how long a battery will last from its first 100 charge/discharge cycles, before its capacity has visibly faded?

This project reproduces and extends the data-driven approach of Severson et al., "Data-driven prediction of battery cycle life before capacity degradation," *Nature Energy* 4, 383–391 (2019), using their public dataset of 124 commercial lithium-iron-phosphate/graphite cells.

**Author:** Minh Le (Tommy) Pham · **Status:** in progress

## Dataset

| Attribute | Value |
| --- | --- |
| Cells | 124 A123 APR18650M1A (LFP cathode / graphite anode) |
| Nominal capacity | 1.1 Ah |
| Cycling | Fast-charging protocols, cycled until end of life |
| End of life | 80% of nominal capacity |
| Cycle lives | About 150 to 2,300 cycles |
| Splits (from the paper) | 41 train, 43 primary test, 40 secondary test |

Download the three batch files from <https://data.matr.io/1/> and place them in `data/raw/`:

- `2017-05-12_batchdata_updated_struct_errorcorrect.mat`
- `2017-06-30_batchdata_updated_struct_errorcorrect.mat`
- `2018-04-12_batchdata_updated_struct_errorcorrect.mat`

The files are large. The first run converts them into small pickle files in `data/processed/` that keep only what this project needs.

## Approach

1. **Clean the data** exactly as the authors' public loading code does: remove cells that never reached end of life and noisy channels, and merge cells whose testing continued into a second batch.
2. **Build early-cycle features.** The key one is the change in the discharge curve between cycle 10 and cycle 100, ΔQ(V) = Q₁₀₀(V) − Q₁₀(V). Its variance across voltage tracks degradation that has started inside the cell but not yet shown up as lost capacity.
3. **Train models** that predict log₁₀(cycle life): elastic net (as in the paper), random forest and gradient boosting, on three feature sets (variance only, discharge features, full).
4. **Evaluate** on the paper's primary and secondary test sets with RMSE (cycles) and mean absolute percent error.

## Results

Real data, all 124 cells (41 train / 43 primary test / 40 secondary test, same split as the paper). Error = mean absolute percent error of predicted cycle life (lower is better). Full table: `results/metrics.csv`.

| Model | Features | Train (%) | Primary test (%) | Secondary test (%) |
| --- | --- | --- | --- | --- |
| Elastic net | Variance (1 feature) | 14.1 | 14.8 | 11.4 |
| Elastic net | Discharge | 9.0 | 17.5 | 11.7 |
| Elastic net | Full | 7.8 | 12.7 | 12.6 |
| Random forest | Discharge | 6.4 | 14.8 | 13.6 |
| Random forest | Full | 5.0 | 15.0 | 12.2 |
| Gradient boosting | Discharge | 0.6 | **10.8** | 12.9 |
| Gradient boosting | Full | 0.3 | 11.8 | 16.3 |

What this shows:
- A single feature, the variance of ΔQ(V) = Q100(V) − Q10(V), predicts cycle life within about 15% before any capacity fade is visible. This reproduces the paper's central finding.
- Gradient boosting on the discharge features gave the lowest primary-test error (10.8%), but it nearly memorizes the training set (0.6% train error) and is not better on the secondary test set. With 41 training cells, the simple linear models generalize about as well.
- For reference, the paper's best model reached 9.1% test error using the first 100 cycles; differences come from hyperparameter tuning and feature details.

Figures (in `figures/`): capacity fade of all cells, ΔQ(V) curves colored by cycle life, the variance feature against cycle life, and predicted vs. observed cycle life for the best model.

![dQ curves](figures/delta_q.png)
![variance feature](figures/variance_feature.png)

## Extension: how early can cycle life be predicted?

The paper uses the change in the discharge curve between cycle 10 and cycle 100. Here the later cycle N is moved earlier (N = 20, 30, ..., 100), and only data from the first N cycles is used. To make sure the trend is not luck of one train/test split, each setting is repeated on 20 random splits (41 training cells, 83 test cells). Error is the median absolute percent error on the test cells (the median is robust to the occasional cell whose prediction blows up when N is very small).

![early prediction sweep](figures/early_prediction_sweep.png)

| Cycles used | Gradient boosting, discharge features | Elastic net, discharge features | Elastic net, variance only |
| --- | --- | --- | --- |
| 20 | 20.9 ± 2.8 % | 23.0 ± 3.8 % | 26.0 ± 3.4 % |
| 40 | 12.6 ± 1.4 % | 14.3 ± 1.7 % | 16.7 ± 1.5 % |
| 60 | 10.0 ± 1.5 % | 11.7 ± 1.1 % | 13.7 ± 1.2 % |
| 100 | 9.0 ± 1.4 % | 9.6 ± 1.4 % | 12.6 ± 0.9 % |

(mean ± 1 standard deviation over 20 random splits; full results in `results/early_prediction_sweep_random.csv`; the paper's fixed split is in `results/early_prediction_sweep.csv`)

Findings:
- Error drops quickly from 20 to 60 cycles (about 21% to 10% for the best model) and improves only slowly after that. About 60 cycles of data already gives most of the accuracy that 100 cycles gives, which would cut early-screening test time by about 40%.
- At every N, adding a few more discharge-curve features beats the single variance feature, and gradient boosting is slightly better than the linear model on random splits.
- Error rises slightly at N = 70 and N = 90 for all models. This is not explained yet; a next step is to check whether something in the test protocol (for example a rest or a diagnostic step) changes the discharge curve at those cycles.
- With very few cycles, ΔQ(V) is tiny and noisy, and one linear-model prediction on the paper's fixed split blew up (MAPE over 4,000% at N = 20), which is why the median error is reported.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q tests        # checks the pipeline on synthetic data (about 30 s)
python scripts/run_all.py        # converts the real data, trains models, saves results and figures
python scripts/early_prediction_sweep.py   # Week 2: error vs. number of cycles used
```

Outputs: `results/metrics.csv`, `results/early_prediction_sweep*.csv`, `results/predictions.csv`, `results/features.csv`, and the figures in `figures/`.

## Repository layout

```
src/batterylife/convert.py    read the .mat files, keep summary data and first 101 cycles
src/batterylife/dataset.py    authors' cleaning steps and train/test splits
src/batterylife/features.py   early-cycle features (dQ statistics, fade slope, IR, temperature)
src/batterylife/models.py     elastic net, random forest, gradient boosting; metrics
src/batterylife/plots.py      figures
scripts/run_all.py            runs everything
tests/                        end-to-end test on synthetic data (never report these numbers)
```

## Credits

Data and method: K. A. Severson, P. M. Attia, et al., *Nature Energy* 4, 383–391 (2019), <https://doi.org/10.1038/s41560-019-0356-8>. Data hosted at <https://data.matr.io/1/>; check its license before redistributing. Data-loading steps follow the authors' public code: <https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation>.
