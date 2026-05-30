# FedSNC

FedSNC is a PyTorch research implementation for noisy-label federated learning. The method is designed for federated settings where clients may contain different levels and types of label noise, including symmetric noise, pairwise flipping noise, and real-world noisy labels under IID and non-IID data distributions.

This repository implements the main experimental pipeline from the paper **"FedSNC: Federated noise label learning with client similarity network and label correction"**. The code trains local client models, builds a client similarity network from proxy-set predictions, separates clean and noisy clients, estimates client noise levels, and optionally applies robust fine-tuning with dynamic label correction.

## Paper

- Title: **FedSNC: Federated noise label learning with client similarity network and label correction**
- Journal: **Neurocomputing**, Volume 686, 14 July 2026, Article 133647
- Authors: Thanh-Trung Giap, Thi-Lan Le, Trung-Kien Tran, Thanh-Hai Tran
- Link: https://www.sciencedirect.com/science/article/abs/pii/S0925231226010441
- DOI: https://doi.org/10.1016/j.neucom.2026.133647

FedSNC is a multi-stage framework for handling label noise in federated learning. In the first stage, clients are compared through proxy features and clustered using a Client Similarity Network. Clean and noisy groups are then identified with scaled Local Intrinsic Dimensionality. In the second stage, FedSNC alternates training between clean and noisy clients and uses dynamic confidence-based label correction to reduce the effect of noisy samples during training.

## Project Structure

- `main_logging.py`: main experiment entry point.
- `model/`: LeNet, CIFAR-style ResNet, and ResNet-50 model builders.
- `util/options.py`: command-line experiment configuration.
- `util/dataset.py`: dataset loading, client splitting, and proxy dataset creation.
- `util/local_training.py`: local client training and global evaluation.
- `util/util.py`: noise injection, output collection, divergence metrics, and LID utilities.
- `util/sampling.py`: IID and non-IID Dirichlet client sampling.
- `util/visualize.py`: non-IID and confusion-matrix visualizations.
- `main_FedMM.ipynb`: notebook workspace for experiments.

## Setup

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

If you use CUDA, install the PyTorch and torchvision versions that match your CUDA runtime. The current `requirements.txt` pins `torch==2.1.1+cu118`.

## Datasets

The code downloads CIFAR-10 and CIFAR-100 automatically into `./data/` through `torchvision`.

For Clothing1M, place the dataset under:

```text
./data/clothing1M/

```

The Clothing1M loader expects these metadata files in that directory:

- `noisy_label_kv.txt`
- `clean_label_kv.txt`
- `noisy_train_key_list.txt`
- `clean_test_key_list.txt`

## Run

Basic CIFAR-10 non-IID run:

```bash
python main_logging.py \
  --dataset cifar10 \
  --proxy_dataset cifar10 \
  --num_users 100 \
  --noise_type symmetric \
  --level_n_system 0.6 \
  --level_n_lowerb 0.5 \
  --level_n_upperb 0.9 \
  --fine_tuning \
  --correction \
  --dynamic_confidence
```

IID run:

```bash
python main_logging.py --dataset cifar10 --iid --fine_tuning --correction --dynamic_confidence
```

Mixed-noise run:

```bash
python main_logging.py --noise_type mix --level_system_mix 0.5 --fine_tuning --correction
```

## Important Options

- `--dataset`: training dataset, one of `cifar10`, `cifar100`, or `clothing1m`.
- `--proxy_dataset`: proxy dataset used for client similarity estimation.
- `--size_p`: proxy dataset size. Use `0` to disable proxy data.
- `--num_users`: number of federated clients.
- `--iid`: use IID client sampling. Without this flag, non-IID Dirichlet sampling is used.
- `--noise_type`: label-noise mode, one of `none`, `symmetric`, `pairflip`, or `mix`.
- `--level_n_system`: fraction of noisy clients.
- `--level_n_lowerb`: lower bound for each noisy client's label-noise rate.
- `--level_n_upperb`: upper bound for each noisy client's label-noise rate.
- `--iteration1`: preprocessing-stage iterations.
- `--rounds1`: fine-tuning-stage rounds.
- `--local_ep`: local epochs per client update.
- `--frac1`: client fraction in preprocessing.
- `--frac2`: client fraction in fine-tuning.
- `--fine_tuning`: enable fine-tuning stage.
- `--correction`: enable noisy-label correction.
- `--dynamic_confidence`: adapt the confidence threshold during fine-tuning.

## Outputs

Experiment artifacts are written under `./results/`.

Typical outputs include:

- `noise_level_whole.csv`: overall label-noise statistics.
- `is_noise.csv`: synthetic noisy-client indicator.
- `noisy_level.csv`: estimated noisy-client levels per iteration.
- `sim_per_client_iteration_*.csv`: client similarity matrices.
- `UMAP/`: client-cluster visualizations.
- `data_features/`: saved local and proxy outputs for selected clients.
- `*_acc.txt`: training and evaluation log.

## Development Checks

Run static checks and syntax validation before committing:

```bash
ruff check --no-cache .
python -m compileall .
```

## Notes

- Generated folders such as `data/`, `results/`, `__pycache__/`, and `.ruff_cache/` should not be committed.
- The script seeds NumPy, Python `random`, and PyTorch for reproducibility.
- Matplotlib uses the `Agg` backend so plots can be generated on headless servers.
