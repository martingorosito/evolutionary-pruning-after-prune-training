# Evolutionary pruning of neural networks: comparing three after-prune training methods

[![tests](https://github.com/martingorosito/evolutionary-pruning-after-prune-training/actions/workflows/tests.yml/badge.svg)](https://github.com/martingorosito/evolutionary-pruning-after-prune-training/actions/workflows/tests.yml)

Applied Research Project (M.Sc. Bionics, Hochschule Rhein-Waal, 2021). An evolutionary algorithm searches
for pruning masks for small feed-forward networks. It compares three ways of handling the network after pruning:

| Method | What happens to a pruned network before its fitness is measured |
|:--|:--|
| **No Training (NT)** | Weights are masked and the network is evaluated as is |
| **Train after Prune (TAP)** | Weights are masked, then the network is trained for a few more epochs |
| **Train from Scratch (TFS)** | A new network with the same mask is initialised and trained from the start |

📄 **Report:** [`report/Gorosito_2021_ARP_Report.pdf`](report/Gorosito_2021_ARP_Report.pdf)

## Key findings

* **No Training never helps.** Across 6 datasets × 10 seeds, not one pruned network beat the fully connected one
  on test data (PBI = 0%). The expected change in accuracy ranged from −10 to −19 percentage points.
* **TAP and TFS can find better networks, but only for the larger networks.** For Ionosphere (34-10-2) and Sonar
  (60-10-2), the expected change was +0.6 to +2.1 percentage points. On the four small networks (≤ 13 inputs, 5 hidden
  units) it was about zero or negative.
* **Neither TAP nor TFS clearly wins**, and results vary a lot between seeds.

![Expected output per dataset](figures/expected_output_by_dataset.png)

| Expected output, pp (mean ± SD, 10 seeds) | Iris | Diabetes | Breast | Wine | Ionosphere | Sonar |
|:--|--:|--:|--:|--:|--:|--:|
| No Training | −19.45 ± 12.24 | −9.94 ± 6.97 | −11.47 ± 3.33 | −16.15 ± 9.57 | −15.68 ± 14.42 | −12.45 ± 7.53 |
| Train after Prune | −1.91 ± 2.11 | −0.60 ± 1.05 | 0.27 ± 0.37 | −1.99 ± 1.59 | 0.62 ± 1.87 | **1.99 ± 1.46** |
| Train from Scratch | −0.22 ± 0.69 | 0.33 ± 0.94 | −0.03 ± 0.19 | −1.95 ± 1.21 | **2.05 ± 2.04** | 1.73 ± 1.64 |

All measures (NIF, PAN, PBI, AI, AD, EO) for every method, dataset and seed are in
[`results/seed_summary.csv`](results/seed_summary.csv). The ten-seed means are in
[`results/method_summary.csv`](results/method_summary.csv).

## Method

* **Networks.** One tanh hidden layer and a softmax output, with direct input→output connections. They are trained
  with backpropagation (learning rate 0.15, momentum 0.9, batch size 1). Sizes and epochs follow Maclin & Opitz
  (1999); see the table below.
* **Individuals.** A binary string with one bit per connection (input→hidden, hidden→output and input→output).
  The string is reshaped into masks that zero out weights.
* **Evolutionary algorithm.** Population of 20 for 50 generations. Parents are chosen by tournament (3 drawn, best 2
  become parents). Uniform crossover, bit-flip mutation at rate 1/L, and generational replacement.
* **Data.** Half of each dataset is held out. The other half is split into a sub-training set (used for training)
  and a validation set (fitness = validation accuracy).
* **Evaluation.** Every distinct mask that reached the best validation fitness of a run is kept. Each is compared
  with the fully connected network using Alpaydin's (1999) combined 5×2 cv F test.
* **Summary measures.** **PAN**: share of masks with F < 4.74. **PBI**: share of those that beat the benchmark.
  **AI / AD**: mean improvement and deterioration in percentage points. **EO** = PAN · (PBI · AI + (1 − PBI) · AD).

| Dataset | Examples | Classes | Network | Epochs | Retrain epochs (TAP) | Genome length |
|:--|--:|--:|:--:|--:|--:|--:|
| Iris | 150 | 3 | 4-5-3 | 80 | 20 | 47 |
| Pima Diabetes | 768 | 2 | 8-5-2 | 30 | 15 | 66 |
| Breast Cancer Wisconsin | 699 | 2 | 9-5-2 | 20 | 10 | 73 |
| Wine | 178 | 3 | 13-5-3 | 15 | 10 | 119 |
| Ionosphere | 351 | 2 | 34-10-2 | 40 | 20 | 428 |
| Sonar | 208 | 2 | 60-10-2 | 60 | 30 | 740 |

## Repository structure

```
├── report/Gorosito_2021_ARP_Report.pdf   submitted report
├── src/
│   ├── Network2.py                       NumPy feed-forward network with weight masks
│   ├── PEA_NoTraining.py                 EA + 5x2 cv F test, No Training fitness
│   ├── PEA_TrainAfterPrune.py            EA + 5x2 cv F test, Train after Prune fitness
│   └── PEA_TrainFromScratch.py           EA + 5x2 cv F test, Train from Scratch fitness
├── data/                                 the six datasets (sources and licences in data/README.md)
├── results/
│   ├── raw/{NT,TAP,TFS}_<DATASET>.csv    original outputs used in the report (10 seeds each)
│   ├── seed_summary.csv                  measures per method, dataset and seed
│   └── method_summary.csv                ten-seed mean and SD (report Tables 6-8)
├── analysis/
│   ├── ea_results.py                     parsing and summary functions
│   └── results_summary.ipynb             rebuilds the report tables and figures
└── figures/                              figures produced by the notebook
```

## How to run

```bash
pip install -r requirements.txt

# Rebuild the tables and figures from the original results
cd analysis && jupyter nbconvert --to notebook --execute --inplace results_summary.ipynb

# Run a new search (one dataset, one seed); writes e.g. runs/TAP_SONAR.csv
python src/PEA_TrainAfterPrune.py --dataset SONAR --seed 10 --out-dir runs
```

The seeds used in the report are 10, 175, 247, 300, 465, 574, 663, 750, 891 and 928. A single run takes from minutes
(Iris) to hours (Sonar), because every fitness evaluation trains a network and the F test trains 20 more per mask.

**About the code.** The scripts are the 2021 originals. The only changes, made in 2026 so they run on a current
Python stack, are:

* command-line arguments instead of editing the `DATASET` and `SEED` constants;
* data and output paths;
* removal of unused imports (Keras, mlxtend);
* `KFold(..., shuffle=...)` passed as a keyword;
* `get_dummies(..., dtype='uint8')`, which keeps the pre-pandas-2 behaviour.

The search itself is unchanged. Re-running a seed gives results that are statistically comparable but not
identical, because the published CSVs were produced by an earlier batch version of the same scripts. The files in
`results/raw/` are the record behind the report.

## Notes and limitations

Written in hindsight; these points are not in the original report.

* **"Better" is not "significantly better".** F < 4.74 means the error rates are *not* significantly different. PBI
  counts accepted masks with a higher mean test accuracy, so the improvements are within the test's noise.
* **The test data overlaps with the data used for selection.** The 5×2 cv F test runs on the full dataset, which
  includes the validation half used to choose the masks. This makes the comparison slightly optimistic for the
  pruned networks.
* **The TFS F test reuses one split.** `PEA_TrainFromScratch.py` calls `KFold(2, shuffle=False)`, so its five
  "repetitions" use the same 2-fold split and differ only in weight initialisation. NT and TAP shuffle on every
  repetition.
* **Masks remove about half the weights.** The initial population is uniform random, and the masks found keep
  49–56% of the connections on average (see the notebook). Light pruning was never explored.
* **Scaling.** The code min-max scales features to [0, 1], not [−1, 1] as the report says.

## References

* Alpaydin, E. (1999). [Combined 5×2 cv F test for comparing supervised classification learning algorithms](https://doi.org/10.1162/089976699300016007). *Neural Computation*, 11(8), 1885–1892.
* Cantú-Paz, E. & Kamath, C. (2005). [An empirical comparison of combinations of evolutionary algorithms and neural networks for classification problems](https://ieeexplore.ieee.org/document/1510768). *IEEE Transactions on Systems, Man, and Cybernetics, Part B*, 35(5), 915–927.
* Maclin, R. & Opitz, D. (1999). Popular ensemble methods: an empirical study. *Journal of Artificial Intelligence Research*, 11, 169–198.

## Citation

```
Gorosito, M. A. (2021). Evolutionary algorithms and pruning: comparison of three after-prune training methods.
Applied Research Project, M.Sc. Bionics, Hochschule Rhein-Waal.
```

## License

Code: [MIT](LICENSE). Datasets: see [`data/README.md`](data/README.md).
