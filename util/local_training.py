import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def mixup_data(x, y, alpha=1.0, use_cuda=True):
    """Return mixed inputs, paired labels, and interpolation weight for mixup."""

    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute a mixup-weighted loss for two target label batches."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class DatasetSplit(Dataset):
    """Dataset wrapper that exposes only selected sample indices."""

    def __init__(self, dataset, idxs):
        """Store the source dataset and selected indices."""
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        """Return the number of selected samples."""
        return len(self.idxs)

    def __getitem__(self, item):
        """Return one selected sample by local index."""
        image, label = self.dataset[self.idxs[item]]
        return image, label


class LocalUpdate:
    """Run local client training for one federated learning participant."""

    def __init__(self, args, dataset, idxs):
        """Initialize data loaders and local loss function."""
        self.args = args
        self.loss_func = nn.CrossEntropyLoss()
        self.ldr_train, self.ldr_test = self.train_test(dataset, list(idxs))

    def train_test(self, dataset, idxs):
        """Build local train and evaluation data loaders."""
        train = DataLoader(DatasetSplit(dataset, idxs), batch_size=self.args.local_bs, shuffle=True) #dùng local_bs
        test = DataLoader(dataset, batch_size=128)
        return train, test

    def update_weights(self, net, seed, w_g, epoch, mu=1, lr=None, conf=1, Q=None, conf_threshold=None, rho_k=None):
        """Train a local model and return weights plus base and total losses."""
        net_glob = w_g

        net.train()
        if lr is None:
            optimizer = torch.optim.SGD(net.parameters(), lr=self.args.lr, momentum=self.args.momentum, weight_decay=5e-4)
        else:
            optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=self.args.momentum, weight_decay=5e-4)

        epoch_loss = []
        epoch_loss_t1 = []
        for _ in range(epoch):

            batch_loss = []
            batch_loss_t1 = []

            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)

                # Build the base supervised loss before adding proximal penalties.
                if self.args.mixup:
                    inputs, targets_a, targets_b, lam = mixup_data(images, labels, self.args.alpha, images.is_cuda)
                    net.zero_grad()
                    log_probs = net(inputs)
                    loss = mixup_criterion(self.loss_func, log_probs, targets_a, targets_b, lam)
                else:
                    labels = labels.long()
                    net.zero_grad()
                    logits = net(images)
                    probs = F.softmax(logits, dim=1)

                    if conf_threshold is not None:
                        max_probs, preds = torch.max(probs, dim=1)
                        # Step 2: Batch Split — use stricter threshold for pseudo-labels
                        # to avoid confirmation bias when model is still weak
                        hard_threshold = max(conf_threshold, 0.85)
                        hard_idx = (max_probs >= hard_threshold).nonzero(as_tuple=True)[0]
                        soft_idx = (max_probs < hard_threshold).nonzero(as_tuple=True)[0]

                        loss = torch.tensor(0.0).to(self.args.device)

                        # Step 3: Hard Set Loss (Hard Label Correction)
                        if len(hard_idx) > 0:
                            hard_logits = logits[hard_idx]
                            hard_labels = preds[hard_idx]
                            loss_hard = F.cross_entropy(hard_logits, hard_labels)
                            loss += loss_hard * len(hard_idx)

                        # Step 3: Soft Set Loss (Enhanced Forward Correction)
                        if len(soft_idx) > 0:
                            soft_probs = probs[soft_idx]
                            soft_labels = labels[soft_idx]
                            if Q is not None:
                                # Apply Noise Transition Matrix Q
                                probs_noisy = torch.matmul(soft_probs, Q.t())
                                loss_soft = -torch.log(probs_noisy[range(len(soft_idx)), soft_labels] + 1e-8).mean()
                            else:
                                loss_soft = F.cross_entropy(logits[soft_idx], soft_labels)
                            loss += loss_soft * len(soft_idx)

                        loss = loss / len(labels)
                    else:
                        loss = self.loss_func(logits, labels)
                batch_loss_t1.append(loss.item())

                # Add FedProx-style regularization against the global model.
                if self.args.no_term_1 is False:
                    if self.args.beta > 0:
                        if batch_idx > 0:
                            w_diff = torch.tensor(0.).to(self.args.device)
                            for w, w_t in zip(net_glob.parameters(), net.parameters()):
                                w_diff += torch.pow(torch.norm(w - w_t), 2)
                            w_diff = torch.sqrt(w_diff)
                            loss += self.args.beta * mu * w_diff

                # Add confidence-weighted regularization for suspected noisy clients.
                if self.args.no_term_2 is False:
                    if batch_idx > 0:
                        w_diff = torch.tensor(0.).to(self.args.device)
                        for w, w_t in zip(net_glob.parameters(), net.parameters()):
                            w_diff += torch.pow(torch.norm(w - w_t), 2)
                        w_diff = torch.sqrt(w_diff)
                        loss += self.args.T * conf * (1 - mu) * w_diff

                loss.backward()

                optimizer.step()

                batch_loss.append(loss.item())
                
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
            epoch_loss_t1.append(sum(batch_loss_t1)/len(batch_loss_t1))
        return net.state_dict(), sum(epoch_loss_t1) / len(epoch_loss_t1), sum(epoch_loss) / len(epoch_loss)


def globaltest(net, test_dataset, args):
    """Evaluate a model on a test dataset and return accuracy."""
    net.eval()
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=100, shuffle=False)
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            images = images.to(args.device)
            labels = labels.to(args.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = correct / total
    return acc
