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

*To be filled in after running on the real data. Do not copy numbers from the paper into this table.*

| Model | Features | Primary test error (%) | Secondary test error (%) |
| --- | --- | --- | --- |
| Elastic net | Variance | | |
| Elastic net | Discharge | | |
| Elastic net | Full | | |
| Best tree model | | | |

For reference, the paper's best model reached 9.1% test error using the first 100 cycles.

Figures (generated in `figures/`): capacity fade of all cells, ΔQ(V) curves colored by cycle life, the variance feature against cycle life, and predicted vs. observed cycle life.

## Extension

*Describe your own contribution here (see PLAN.md, Week 2).*

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q tests        # checks the pipeline on synthetic data (about 30 s)
python scripts/run_all.py        # converts the real data, trains models, saves results and figures
```

Outputs: `results/metrics.csv`, `results/predictions.csv`, `results/features.csv`, and the figures in `figures/`.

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
