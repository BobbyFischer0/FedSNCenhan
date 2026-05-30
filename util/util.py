import contextlib
import copy
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from tqdm import tqdm


def add_noise(args, y_train, dict_users):
    """Inject configured label noise into client-owned training samples."""
    np.random.seed(args.seed)

    gamma_s = np.random.binomial(1, args.level_n_system, args.num_users)
    gamma_c_initial = np.random.rand(args.num_users)
    gamma_c_initial = (args.level_n_upperb - args.level_n_lowerb) * gamma_c_initial + args.level_n_lowerb
    gamma_c = gamma_s * gamma_c_initial
    gamma_c_mix = np.zeros_like(gamma_c,dtype=int)
    gamma_c_mix[gamma_c > 0] = np.random.binomial(1, args.level_system_mix, np.sum(gamma_c > 0))+1
    y_train_noisy = copy.deepcopy(y_train)
    real_noise_ratio = np.zeros(args.num_users)
    noise_types = ['none','symmetric', 'pairflip']
    if args.noise_type == 'none':
        return y_train_noisy, np.zeros(args.num_users), real_noise_ratio
    for i in np.where(gamma_c > 0)[0]:
        sample_idx = np.array(list(dict_users[i]))
        prob = np.random.rand(len(sample_idx))
        noisy_idx = np.where(prob <= gamma_c[i])[0]
        if args.noise_type == 'symmetric':
            y_train_noisy[sample_idx[noisy_idx]] = np.random.randint(0, args.num_classes, len(noisy_idx))
        elif args.noise_type == 'pairflip':
            y_train_noisy[sample_idx[noisy_idx]] = (y_train[sample_idx[noisy_idx]] - 1) % args.num_classes
        elif args.noise_type == "mix":
            if gamma_c_mix[i] == 1:
                y_train_noisy[sample_idx[noisy_idx]] = np.random.randint(0, args.num_classes, len(noisy_idx))
            elif gamma_c_mix[i] == 2:
                y_train_noisy[sample_idx[noisy_idx]] = (y_train[sample_idx[noisy_idx]] - 1) % args.num_classes
        real_noise_ratio[i] = np.mean(y_train[sample_idx] != y_train_noisy[sample_idx])
        if args.noise_type == 'mix':
            print("Client %d, init noise level: %.4f ,real noise ratio: %.4f, noise type: %s" % (i, gamma_c[i], real_noise_ratio[i], noise_types[gamma_c_mix[i]]))
        else:
            print("Client %d, init noise level: %.4f ,real noise ratio: %.4f" % (i, gamma_c[i], real_noise_ratio[i]))
    return y_train_noisy, gamma_s, real_noise_ratio

def kl_divergence_matrix(p, q):
    """Return row-wise KL divergence between two probability matrices."""
    eps = 1e-10
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    return np.sum(p * np.log2(p / q), axis=1)

def kl_divergence(p, q):
    """Return KL divergence between two probability vectors."""
    return np.sum(np.where(p != 0, p * np.log(p / q), 0))

def js_divergence(p, q):
    """Return row-wise Jensen-Shannon divergence between probability matrices."""
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence_matrix(p, m) + 0.5 * kl_divergence_matrix(q, m)

def js_divergence_array(p, q):
    """Return Jensen-Shannon divergence between two probability vectors."""
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)

def get_output(loader, net, args, latent=False, criterion=None, smooth = False):
    """Collect model outputs and optional per-sample losses for a data loader."""
    net.eval()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            images = images.to(args.device)
            labels = labels.to(args.device)
            labels = labels.long()

            # Normalize logits before downstream similarity and loss calculations.
            if latent is False:
                outputs = net(images)
                if smooth is True:
                    outputs = torch.div(outputs, args.T)
                    outputs = F.softmax(outputs, dim=1)
                else:
                    outputs = F.softmax(outputs, dim=1)
            else:
                outputs = net(images, True)

            loss = criterion(outputs, labels) if criterion is not None else None
            if i == 0:
                output_whole = np.array(outputs.cpu())
                if loss is not None:
                    loss_whole = np.array(loss.cpu())
            else:
                output_whole = np.concatenate((output_whole, outputs.cpu()), axis=0)
                if loss is not None:
                    loss_whole = np.concatenate((loss_whole, loss.cpu()), axis=0)
    if criterion is not None:
        return output_whole, loss_whole
    return output_whole
     
def dynamic_thresh(acc_per_class,delta):
    """Compute a dynamic confidence threshold from per-class accuracy."""
    return 2 - 2 / 1-np.exp(acc_per_class*delta)

def lid_term(X, batch, k=20):
    """Estimate local intrinsic dimensionality for each sample in X."""
    eps = 1e-6
    X = np.asarray(X, dtype=np.float32)

    batch = np.asarray(batch, dtype=np.float32)
    def estimate_lid(values):
        """Estimate LID from sorted neighbor distances."""
        return - k / (np.sum(np.log(values / (values[-1]+eps)))+eps)

    distances = cdist(X, batch)

    sort_indices = np.apply_along_axis(np.argsort, axis=1, arr=distances)[:, 1:k + 1]
    m, n = sort_indices.shape
    idx = list(np.ogrid[:m, :n])
    idx[1] = sort_indices
    distances_ = distances[tuple(idx)]
    lids = np.apply_along_axis(estimate_lid, axis=1, arr=distances_)
    return lids

class DummyFile(object):
  """Redirect print output through tqdm without breaking progress bars."""

  file = None

  def __init__(self, file):
    """Store the original output stream."""
    self.file = file

  def write(self, x):
    """Write non-empty messages through tqdm."""
    if len(x.rstrip()) > 0:
        tqdm.write(x, file=self.file)

@contextlib.contextmanager
def nostdout():
    """Route stdout through tqdm while inside the context manager."""
    save_stdout = sys.stdout
    sys.stdout = DummyFile(sys.stdout)
    try:
        yield
    finally:
        sys.stdout = save_stdout
