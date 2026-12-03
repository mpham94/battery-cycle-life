# Early Prediction of Lithium-Ion Battery Cycle Life

Can we tell how long a battery will last from its first 100 charge/discharge cycles, before its capacity has visibly faded?

This project reproduces and extends the data-driven approach of Severson et al., "Data-driven prediction of battery cycle life before capacity degradation," *Nature Energy* 4, 383–391 (2019), using their public dataset of 124 commercial lithium-iron-phosphate/graphite cells.

**Author:** Minh Le (Tommy) Pham · **Status:** complete (December 2026)

## Results at a glance

- **Reproduced the paper.** One feature, the variance of ΔQ(V), predicts cycle life within about 11–15% before any capacity fade is visible; the best model here reaches 10.8% on the primary test set ([Results](#results)).
- **How early?** About 60 cycles of data give nearly the accuracy of 100 cycles (about 10% vs. 9% median error over 20 random splits), which would shorten early screening tests by about 40% ([Extension](#extension-how-early-can-cycle-life-be-predicted)).
- **Why do cells fail early?** The early drop in discharge voltage is not caused by resistance (only about 6% is), and what remains predicts when capacity suddenly collapses (Spearman ρ = 0.90), consistent with loss of negative-electrode active material ([Extension 2](#extension-2-why-do-some-cells-fail-early)).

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

## Extension 2: why do some cells fail early?

The prediction models say *which* cells will fail early. This step asks *why*, using the physics the data can show.

Severson et al. proposed a mechanism for these LFP/graphite cells: early on, the negative electrode loses active material, which lowers the discharge voltage **without** reducing capacity; later, the negative electrode runs out of room for the lithium, lithium plates on it, and capacity suddenly drops (the "knee"). `scripts/degradation_analysis.py` tests the parts of that story the public data can test. The dataset measures internal resistance every cycle, so the part of any voltage drop caused by resistance can be subtracted (I × ΔR, with I = 4.4 A at 4C).

![early voltage drop vs lifetime](figures/degradation_voltage_drop.png)

Findings (124 cells; full numbers in `results/degradation_summary.txt`, per-cell values in `results/degradation_per_cell.csv`):
- **Voltage moves before capacity does.** From cycle 10 to 100, the median cell lost only 6 mAh (0.6%) of capacity, but its mid-discharge voltage dropped by 6.5 mV.
- **The drop is not resistance.** The measured resistance rise explains only about 6% of the voltage drop (median), and resistance change does not track lifetime at all (Spearman ρ = −0.07).
- **The non-resistive drop tracks lifetime and the knee.** The voltage drop left after removing resistance ranks cells by lifetime (ρ = 0.89) and by when the knee arrives (ρ = 0.90). The knee comes at a median 77% of each cell's life.
- **End-of-life capacity is truly lost.** By end of life the median cell had lost 275 mAh since cycle 10; correcting for the resistance rise gives back only about 0.1% of that. The loss is in the materials, not hidden by resistance.

These results are consistent with the mechanism above: an early, non-resistive voltage shift (an open-circuit, materials effect) that predicts an earlier knee.

![dQ/dV through life](figures/degradation_dqdv.png)

The dQ/dV curves show the same story directly. In the shortest-lived cell (148 cycles), the main peak shrinks and moves to lower voltage early, and a low-voltage shoulder grows; in the longest-lived cell (1,935 cycles) the peak barely moves until late in life.

Limits: every cycle in this dataset is discharged at 4C, which blurs the electrode features that slow diagnostic cycles use to separate lithium-inventory loss from active-material loss (Severson et al. note this smearing). So this analysis cleanly separates resistance (kinetic) effects from capacity (materials) effects, but cannot split the materials effects further. Confirming the mechanism would need slow-rate diagnostic cycles or post-mortem analysis of the cells. Spearman ρ measures rank correlation only; it does not prove cause.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q tests        # checks every step on synthetic data (about 1 minute)
# put the three .mat files in data/raw/ first (see Dataset above)
python scripts/run_all.py        # converts the real data, trains models, saves results and figures
python scripts/early_prediction_sweep.py   # Week 2: error vs. number of cycles used
python scripts/extract_late_curves.py      # reads late-life curves from the raw files
python scripts/degradation_analysis.py     # Week 3: why cells fail early
```

Outputs: `results/metrics.csv`, `results/predictions.csv`, `results/features.csv`, `results/early_prediction_sweep*.csv`, `results/degradation_*`, and the figures in `figures/`. Tested with Python 3.10 on Linux.

## Repository layout

```
src/batterylife/convert.py    read the .mat files, keep summary data and first 101 cycles
src/batterylife/dataset.py    authors' cleaning steps and train/test splits
src/batterylife/features.py   early-cycle features (dQ statistics, fade slope, IR, temperature)
src/batterylife/models.py     elastic net, random forest, gradient boosting; metrics
src/batterylife/plots.py      figures
scripts/run_all.py                  baseline: convert, train, evaluate, plot
scripts/early_prediction_sweep.py   extension 1: error vs. number of cycles used
scripts/extract_late_curves.py      discharge curves across each cell's whole life
scripts/degradation_analysis.py     extension 2: resistance vs. materials, voltage drop vs. knee
tests/                              end-to-end tests on synthetic data (never report these numbers)
```

## Credits

Data and method: K. A. Severson, P. M. Attia, et al., *Nature Energy* 4, 383–391 (2019), <https://doi.org/10.1038/s41560-019-0356-8>. Data hosted at <https://data.matr.io/1/>; check its license before redistributing. Data-loading steps follow the authors' public code: <https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation>.
