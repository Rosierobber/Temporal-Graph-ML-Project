# When Does Simple Memory Beat Temporal Graph Networks?

Term project, Advanced Machine Learning
**Author:** Rabia Habib | **Supervisor:** Sidra Zafar
Department of Computer Science, Kinnaird College for Women, Lahore, Pakistan

## What is this project about?
Temporal graphs record who interacts with whom, and when. The task is to predict the next interaction.

I compare two kinds of methods on the Temporal Graph Benchmark (TGB):
- **Trained models:** TGN and DyRep. They need a GPU and hours of training.
- **Memory methods:** EdgeBank and Local Recency. They only remember past pairs and need no training.

Local Recency ranks pairs by how recently they were last seen. It is not my method. It comes from Cornell et al. (2025), arXiv:2502.04910. Some older files here call it "R-EdgeBank".

## Main finding
- When most interactions repeat (tgbl-wiki, 83.8% repeated), memory beats TGN and DyRep.
- When most interactions are new (tgbl-review, 1.1% repeated), TGN and DyRep win.

## Results
Scores are test MRR (higher is better). Trained models show the mean ± standard deviation over three seeds.

| Method | tgbl-wiki | tgbl-review |
|---|---|---|
| EdgeBank (unlimited) | 0.4947 | 0.0229 |
| EdgeBank (window) | 0.5710 | 0.0253 |
| Local Recency | **0.7248** | 0.0284 |
| TGN | 0.3328 ± 0.0124 | **0.3844 ± 0.0100** |
| DyRep | 0.0399 ± 0.0143 | 0.1733 ± 0.0372 |

Memory methods on three larger datasets:

| Dataset | EdgeBank (window) | Local Recency |
|---|---|---|
| tgbl-coin | 0.5796 | 0.7795 |
| tgbl-comment | 0.1494 | 0.2219 |
| tgbl-flight | 0.3862 | 0.8324 |

Memory is updated after every 200 test edges. tgbl-flight is the exception: there it is updated after every timestamp, because batches of 200 would let memory see edges from the query's own time. All update timings are in `results/update_frequency/`.

## Reproduce the tables and figures
No GPU and no training needed:
```bash
pip install numpy scipy matplotlib
bash reproduce_main_table.sh
```
This rebuilds the tables in `notes/` and Figures 2 to 6 in `figures/` from the saved results. Every check should print `OK`.

## Train the models
Needs a GPU (I used a Kaggle Tesla T4):
```bash
pip install -r requirements.txt
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.11.0+cu128.html
cd third_party/TGB
export PYTHONPATH=.
python examples/linkproppred/tgbl-wiki/tgn.py --data tgbl-wiki --seed 1
python examples/linkproppred/tgbl-review/tgn.py --data tgbl-review --seed 1 --num_epoch 5 --num_run 1
python examples/linkproppred/tgbl-review/dyrep.py --data tgbl-review --seed 1 --num_epoch 5 --num_run 1
```
Change `cu128` to match your CUDA version.

## Folders
| Folder | Contents |
|---|---|
| `scripts/` | Memory methods, tests, tables and figures |
| `results/` | Saved scores |
| `logs/` | Training logs |
| `figures/` | Figures 2 to 6 |
| [`mltermproject2-ipynb (1).ipynb`](notebooks/mltermproject2-ipynb%20%281%29.ipynb) | Main notebook: experiments, tests and update-timing runs |
| [`mltermtgn3seed-ipynb.ipynb`](notebooks/mltermtgn3seed-ipynb.ipynb) | Rerun of TGN seed 3 on tgbl-review |
| `notebooks/` | All Kaggle notebooks, with older versions in `archive/` |
| `notes/` | Generated tables and notes on the runs |

## Limitations
- On tgbl-review, TGN and DyRep were trained for at most 5 epochs.
- Two raw DyRep logs (seeds 3 and 4, tgbl-review) were lost. Their scores come from the console output.
- TGN seed 3 on tgbl-review was run again because its first log was lost (first run 0.3702, rerun 0.3898). The rerun is used.
- GraphMixer was also tried on tgbl-wiki for 5 of its 25 default epochs. One of four seeds failed, so it is not part of the results. Its logs are kept in `logs/`.

## Data
The datasets are downloaded through the `py-tgb` package under their own licences. They are not stored here.
