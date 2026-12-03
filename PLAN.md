# 3-Week Plan (Dec 2 – Dec 23, 2026)

## Status (updated Dec 3, 2026): all three weeks done

| Week | Goal | Result |
| --- | --- | --- |
| 1 | Reproduce the baseline | Done. 124 cells, 41/43/40 split; variance model 14.8% / 11.4% test error |
| 2 | One contribution of our own | Done (option A). ~60 cycles ≈ 100 cycles in accuracy (scripts/early_prediction_sweep.py) |
| 3 | Write up, explain physically, check it runs | Done. README results + "why cells fail early" analysis (scripts/degradation_analysis.py); tests cover every script; fresh-clone run checked |

Still for Tommy (reading, not code): Severson et al. (2019) Figures 1–3 and Methods; Attia et al. (2021), arXiv 2101.01885, sections 1–3.

Possible next steps: option C (prediction intervals) or D (5-cycle classification) below; slow-rate diagnostic data or hands-on cell testing to confirm the degradation mechanism.

---

The original plan follows.

Goal: a finished public GitHub project before the Texas A&M deadline (Jan 15), with one honest result you can explain in an interview. Budget about 1–2 hours a day.

## Week 1 — Understand the problem and reproduce the baseline

- [ ] **Day 1.** Read the Severson et al. (2019) abstract, Figure 1–3 and Methods. Write 5 lines in your own words: what ΔQ(V) is and why its variance predicts life.
- [ ] **Day 1.** Create a GitHub account (if needed) and a public repo named `battery-cycle-life`. Upload this folder.
- [ ] **Day 2.** Install Python 3.11+, create the virtual environment, `pip install -r requirements.txt`, run `python -m pytest -q tests`. It should pass.
- [ ] **Day 2.** Download the three `.mat` files from data.matr.io/1 into `data/raw/`.
- [ ] **Day 3.** Run `python scripts/run_all.py`. Check the split counts print as 41 / 43 / 40.
- [ ] **Day 4.** Open `figures/`. Make sure the capacity-fade and ΔQ plots look like the paper's Figure 1–2. If not, check the cycle indices in `features.py` (cycle 10 = index 9, cycle 100 = index 99) and the voltage range in `plots.py`.
- [ ] **Day 5.** Compare your elastic net numbers with the paper's Table 1. Close but not identical is normal (different tuning). Write down the gap and one reason for it.
- [ ] **Weekend.** Read Attia et al. (2021), "Statistical learning for accurate and interpretable battery lifetime prediction" (arXiv 2101.01885), sections 1–3. It explains why simple models work so well here.

## Week 2 — Add one contribution of your own

Pick ONE. Option A is recommended: it is simple, and the result is a clear sentence for your statement.

- **A. How early can we predict?** Change `CYC_LATE` in `features.py` to 20, 40, 60, 80, 100 and re-run. Plot test error vs. number of cycles used. Finding: "Error rises from X% at 100 cycles to Y% at 40 cycles."
- **B. Which features matter?** Use random-forest feature importance or permutation importance on the full set. Explain the top three in materials terms.
- **C. How sure is the prediction?** Bootstrap the training set 200 times and give each test cell a prediction interval. Report how many true lives fall inside the 90% interval.
- **D. Early classification.** Classify cells as short-life vs. long-life (split at 550 cycles) using only the first 5 cycles. Report accuracy.

Daily steps:
- [ ] Day 1: write the question and what result you expect.
- [ ] Days 2–4: code it in a new file (for example `scripts/early_prediction_sweep.py`), commit each working step.
- [ ] Day 5: make one clean figure for it and save it to `figures/`.

## Week 3 — Write it up and use it

- [ ] Fill in the Results and Extension sections of `README.md` with your real numbers and figures.
- [ ] Add a short "What this means physically" paragraph. For LFP/graphite cells, changes in Q(V) before capacity fade point to early degradation such as loss of lithium inventory and loss of active material. Read about these two degradation modes and explain them in 3–4 sentences.
- [ ] Final check: a stranger can clone the repo and run it from the README alone.
- [ ] Send the GitHub link to me to review, then add it to the résumé and statement of purpose.

## After it's done: résumé and statement lines (fill in your real numbers)

Résumé, under Research Experience:

> **Independent Project: Early Prediction of Li-Ion Battery Cycle Life** · Dec 2026
> - Reproduced Severson et al. (*Nature Energy*, 2019) on 124 LFP/graphite cells; predicted cycle life from the first 100 cycles with __% test error.
> - [Your Week 2 result in one line, with its number.] github.com/[username]/battery-cycle-life

Statement of purpose, one sentence in the battery-research paragraph:

> "To test this direction, I reproduced a published lifetime-prediction study on 124 commercial cells and found that [your Week 2 finding]."

Only add these once the numbers come from your own runs.
