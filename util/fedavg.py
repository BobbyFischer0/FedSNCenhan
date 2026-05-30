import copy
import torch


def FedAvg(w, dict_len):
    """Return the sample-count weighted average of client model weights."""
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        w_avg[k] = w_avg[k] * dict_len[0]
        for i in range(1, len(w)):
            w_avg[k] += w[i][k] *(dict_len[i])
        w_avg[k] = w_avg[k] / sum(dict_len)
    return w_avg


def noise_aware_aggregation(w_locals, dict_len, rho_scores):
    """Aggregate client weights using Noise-Aware weighting (NaAgg).

    Each client's contribution is weighted by (|D_k| * rho_k) instead of
    just |D_k|, so that noisy clients have diminished influence on the
    global model.

    Args:
        w_locals: List of client state_dicts.
        dict_len: List of sample counts |D_k| per client.
        rho_scores: List of clean ratios rho_k per client (1.0 = clean).

    Returns:
        Aggregated global state_dict.
    """
    # Initialise global weights to zero using the first client as template
    w_global = copy.deepcopy(w_locals[0])
    for key in w_global.keys():
        w_global[key] = torch.zeros_like(w_global[key])

    # Denominator: sum of (|D_k| * rho_k)
    total_weighted_samples = sum(
        size * rho for size, rho in zip(dict_len, rho_scores)
    )

    # Fallback: if every selected client has rho_k == 0 (extremely rare)
    if total_weighted_samples == 0:
        print("Warning: All selected clients have 0 data quality! "
              "Falling back to standard FedAvg.")
        total_weighted_samples = sum(dict_len)
        rho_scores = [1.0] * len(dict_len)

    # Weighted aggregation
    for w_local, size, rho in zip(w_locals, dict_len, rho_scores):
        contribution_weight = (size * rho) / total_weighted_samples
        for key in w_global.keys():
            # Cast to float to avoid "can't be cast to Long" for integer
            # parameters like BatchNorm's num_batches_tracked.
            w_global[key] = w_global[key].float() + w_local[key].float() * contribution_weight

    # Restore original dtypes (e.g. Long for num_batches_tracked)
    template = w_locals[0]
    for key in w_global.keys():
        w_global[key] = w_global[key].to(template[key].dtype)

    return w_global

