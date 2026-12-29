# Temporal-Graph-ML-Project

Advanced Machine Learning term project: when does simple memory beat temporal graph networks?

**Author:** Rabia Habib
**Supervisor:** Sidra Zafar
Department of Computer Science, Kinnaird College for Women, Lahore, Pakistan

**Benchmark:** Temporal Graph Benchmark (TGB; Huang et al., NeurIPS 2023 Datasets and Benchmarks), with its official splits, negative samples and MRR evaluator. Learned models are run on tgbl-wiki and tgbl-review. Memory methods are also run on tgbl-coin, tgbl-comment and tgbl-flight.

## What this repository contains
- Reruns of EdgeBank, TGN, DyRep and GraphMixer over several seeds.
- An evaluation of Local Recency, which ranks candidates by how recently the pair was last seen. Pairs never seen are ranked last. It has no trainable parameters and no hyperparameters.
- A split of the results into recurring and novel test queries.
- A test of how the timing of memory updates changes the scores.

Local Recency is not a new method. It is the heuristic of Cornell, Smirnov, Zarzar Gandler and Cao (2025), "On the Power of Heuristics in Temporal Graphs" (arXiv:2502.04910). Older files and scripts here call it "R-EdgeBank".

## Results
Test MRR, mean ± sample standard deviation over seeds. Memory is updated after every 200 test edges, unless stated otherwise.

### tgbl-wiki
| Model | Test MRR | Seeds | Published |
|---|---|---|---|
| EdgeBank (unlimited) | 0.4947 | deterministic | 0.495 |
| EdgeBank (window) | 0.5710 | deterministic | 0.571 |
| Local Recency | 0.7248 | deterministic | see update timing below |
| TGN | 0.3328 ± 0.0124 | 1, 2, 3 | 0.396 ± 0.060 |
| TGN, per-query reruns | 0.3297 ± 0.0201 | 1, 2, 3 | 0.396 ± 0.060 |
| DyRep | 0.0399 ± 0.0143 | 1, 2, 3 | 0.050 ± 0.017 |
| GraphMixer (5 epochs) | 0.1577 ± 0.0325 | 1, 3, 4 (seed 2 failed) | 0.118 ± 0.002 |

Ablation: EdgeBank (window 0.15) 0.5710, recency inside the same window 0.6733, recency without a window 0.7248.

### tgbl-review
| Model | Test MRR | Seeds | Published |
|---|---|---|---|
| EdgeBank (unlimited) | 0.0229 | deterministic | 0.0229 |
| EdgeBank (window) | 0.0253 | deterministic | 0.0253 |
| Local Recency | 0.0284 | deterministic | |
| TGN (at most 5 epochs) | 0.3844 ± 0.0100 | 1, 3, 4 | 0.349 ± 0.020 |
| DyRep (at most 5 epochs) | 0.1733 ± 0.0372 | 1, 3, 4 | 0.220 ± 0.030 |

GraphMixer was not run on tgbl-review because of the compute budget.

### Recurring and novel queries
A query is recurring if its pair is already in memory at query time.

| Model | Wiki recurring (83.8%) | Wiki novel (16.2%) | Review recurring (1.1%) | Review novel (98.9%) |
|---|---|---|---|---|
| EdgeBank (window) | 0.6809 | 0.0020 | 0.6131 | 0.0190 |
| Local Recency | 0.8643 | 0.0020 | 0.9725 | 0.0183 |
| TGN (3 seeds) | 0.3888 ± 0.0237 | 0.0235 ± 0.0011 | 0.5810 ± 0.0642 | 0.3823 ± 0.0106 |

### Timing of memory updates (Local Recency)
| Dataset | After every 200 edges | By timestamp | Same-time share at 200 |
|---|---|---|---|
| tgbl-wiki | 0.7248 | 0.8172 | 0.00 |
| tgbl-review | 0.0284 | 0.0197 | 0.92 |
| tgbl-coin | 0.7795 | 0.7823 | 0.06 |
| tgbl-comment | 0.2219 | 0.2238 | 0.00 |
| tgbl-flight | 0.8745 | 0.8324 | 1.00 |

"By timestamp" means that memory holds only edges strictly earlier than the query. "Same-time share" is the share of queries for which memory already held edges with the query's own timestamp. Where it is high, as on tgbl-review and tgbl-flight, the timestamp column is the safer estimate. Full results, including updates after every edge and after 50 and 1,000 edges, are in `results/update_frequency/`.

## Reproduce the tables and figures
```bash
bash reproduce_main_table.sh
```
This rebuilds the comparison tables (`notes/`) and Figures 2 to 6 (`figures/`) from the stored results. It does not retrain any model. Each checked value should print `OK`.

Update-timing test (CPU only, downloads the dataset):
```bash
python scripts/update_frequency.py --selftest
python scripts/update_frequency.py --data tgbl-wiki
```

## Train the models
Run from `third_party/TGB` with `PYTHONPATH=.`, replacing `S` with the seed:
```bash
python examples/linkproppred/tgbl-wiki/edgebank.py --data tgbl-wiki --seed S [--mem_mode fixed_time_window]
python examples/linkproppred/tgbl-wiki/tgn.py --data tgbl-wiki --seed S
python examples/linkproppred/tgbl-review/tgn.py --data tgbl-review --seed S --num_epoch 5 --num_run 1
python examples/linkproppred/tgbl-review/dyrep.py --data tgbl-review --seed S --num_epoch 5 --num_run 1
```
GraphMixer uses fpour/TGB_Baselines at commit `d2022fae4a3311185f611bab733e267938251f42`:
```bash
python train_tgb_lpp_original.py --dataset_name tgbl-wiki --model_name GraphMixer --num_epochs 5 --num_runs 1 --seed S --gpu G
```

## Repository layout
| Path | Contents |
|---|---|
| `notebooks/main_experiments.ipynb` | Main notebook: sweeps, tests and the update-timing runs |
| `notebooks/tgn_review_seed3.ipynb` | Rerun of TGN seed 3 on tgbl-review |
| `notebooks/graphmixer_seeds3-4.ipynb` | GraphMixer seeds 3 and 4 |
| `notebooks/archive/` | Older notebook versions |
| `scripts/redgebank.py`, `scripts/redgebank_fast.py` | Memory methods, and a fast version for large datasets |
| `scripts/update_frequency.py` | Update-timing test |
| `scripts/tgn_wiki_perquery.py`, `scripts/tgn_review_perquery.py` | TGB's `tgn.py` plus a hook that saves per-query reciprocal ranks |
| `scripts/paired_tests.py` | Paired bootstrap and Wilcoxon tests |
| `results/`, `logs/`, `notes/`, `figures/` | Stored results, raw logs, tables and figures |

## Environment and compute
Kaggle, Tesla T4 GPUs, Python 3.13, torch 2.11.0, torch_geometric 2.8.1, py-tgb 2.3.0, torch_scatter 2.1.2. Details are in `requirements.txt`, `logs/environment*.txt` and `logs/versions.txt`.

| Run | Trainable parameters | Time per run | Peak GPU memory |
|---|---|---|---|
| TGN, tgbl-wiki | 260,301 | 0.46 to 0.79 h | 551 MiB |
| DyRep, tgbl-wiki | 145,501 | 0.15 to 0.17 h (train and validation) | 519 MiB |
| GraphMixer, tgbl-wiki, 5 epochs | 523,157 | about 6.3 to 6.5 h | not measured |
| TGN, tgbl-review, 5 epochs | 191,901 | 5.06 to 5.46 h | 6,079 MiB |
| DyRep, tgbl-review, 5 epochs | 111,301 | 4.51 to 4.71 h | 4,597 MiB |
| Local Recency, tgbl-wiki | 0 | about 8 s (CPU) | none |

## Limitations
- GraphMixer was trained for 5 epochs (repository default: 25) and is probably under-trained. Seed 2 did not train in two attempts (train ROC AUC 0.50).
- TGN and DyRep on tgbl-review were trained for at most 5 epochs. The published setup does not state the number of epochs.
- The first TGN seed 3 run on tgbl-review scored 0.3702, but its log and per-query file were lost. It was rerun and scored 0.3898, which is the value used here. The same seed can give different results on a GPU.
- The raw logs of DyRep seeds 3 and 4 on tgbl-review were lost when a session ended. Their values come from the console output (`notes/review_runs_provenance.md`).
- Learned models were evaluated only with updates after every 200 edges, so they are not directly comparable with the timestamp column.

## Data and licences
The datasets are downloaded with the py-tgb package under their own licences and are not redistributed here. `third_party/TGB` keeps its own licence file.
