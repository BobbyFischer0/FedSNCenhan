from PIL import Image
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset

from util.sampling import iid_sampling, non_iid_dirichlet_sampling


def get_dataset(args):
    """Load the configured dataset and split samples across clients."""
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    if args.dataset == 'cifar10':
        data_path = './data/cifar10'
        args.num_classes = 10
        args.model = 'resnet18'
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])],
        )
        trans_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])],
        )
        dataset_train = datasets.CIFAR10(data_path, train=True, download=True, transform=trans_train)
        dataset_test = datasets.CIFAR10(data_path, train=False, download=True, transform=trans_val)
        n_train = len(dataset_train)
        y_train = np.array(dataset_train.targets)
    elif args.dataset == 'cifar100':
        data_path = './data/cifar100'
        args.num_classes = 100
        args.model = 'resnet34'
        
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                 std=[0.267, 0.256, 0.276])],
        )
        trans_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((32, 32)),
            transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                 std=[0.267, 0.256, 0.276])],
        )
        dataset_train = datasets.CIFAR100(data_path, train=True, download=True, transform=trans_train)
        dataset_test = datasets.CIFAR100(data_path, train=False, download=True, transform=trans_val)
        n_train = len(dataset_train)
        y_train = np.array(dataset_train.targets)
    elif args.dataset == 'clothing1m':
        data_path = './data/clothing1M/'
        args.num_classes = 14
        args.model = 'resnet50'
        trans_train = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.RandomCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                 ])
        trans_val = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                 ])
        dataset_train = Clothing(data_path, trans_train, "train")
        dataset_test = Clothing(data_path, trans_val, "test")
        n_train = len(dataset_train)
        y_train = np.array(dataset_train.targets)

    else:
        raise ValueError(f'Unrecognized dataset: {args.dataset}')

    if args.iid:
        dict_users = iid_sampling(n_train, args.num_users, args.seed)
        return dataset_train, dataset_test, dict_users
        
    else:
        dict_users, mat = non_iid_dirichlet_sampling(y_train, args.num_classes, args.non_iid_prob_class, args.num_users, args.seed, args.alpha_dirichlet)
        return dataset_train, dataset_test, dict_users, mat

class Clothing(Dataset):
    """Clothing1M dataset wrapper backed by image path and label lists."""

    def __init__(self, root, transform, mode):
        """Load image paths and labels for the requested Clothing1M split."""
        self.root = root
        self.noisy_labels = {}
        self.clean_labels = {}
        self.data = []
        self.targets = []
        self.transform = transform
        self.mode = mode

        with open(self.root + 'noisy_label_kv.txt', 'r') as f:
            lines = f.read().splitlines()
        for line in lines:
            entry = line.split()
            img_path = self.root + entry[0]
            self.noisy_labels[img_path] = int(entry[1])

        with open(self.root + 'clean_label_kv.txt', 'r') as f:
            lines = f.read().splitlines()
        for line in lines:
            entry = line.split()
            img_path = self.root + entry[0]
            self.clean_labels[img_path] = int(entry[1])

        if self.mode == 'train':
            with open(self.root + 'noisy_train_key_list.txt', 'r') as f:
                lines = f.read().splitlines()
            for line in lines:
                img_path = self.root + line
                self.data.append(img_path)
                target = self.noisy_labels[img_path]
                self.targets.append(target)
        elif self.mode == 'minitrain':
            with open(self.root + 'noisy_train_key_list.txt', 'r') as f:
                lines = f.read().splitlines()
            n = len(lines)
            np.random.seed(13)
            subset_idx = np.random.choice(n, int(n/10), replace=False)
            for i in subset_idx:
                line = lines[i]
                img_path = self.root + line
                self.data.append(img_path)
                target = self.noisy_labels[img_path]
                self.targets.append(target)
        elif self.mode == 'test':
            with open(self.root + 'clean_test_key_list.txt', 'r') as f:
                lines = f.read().splitlines()
            for line in lines:
                img_path = self.root + line
                self.data.append(img_path)
                target = self.clean_labels[img_path]
                self.targets.append(target)

    def __getitem__(self, index):
        """Return one transformed image and target label."""
        img_path = self.data[index]
        target = self.targets[index]
        image = Image.open(img_path).convert('RGB')
        img = self.transform(image)
        return img, target

    def __len__(self):
        """Return the number of samples in the split."""
        return len(self.data)

class ProxyDataset(Dataset):
    """Balanced proxy subset sampled from an existing dataset."""

    def __init__(self, dataset, size = 1000, args=None):
        """Sample a balanced set of proxy indices across all classes."""
        self.dataset = dataset
        self.size = size
        self.args = args

        # Build class buckets before balanced proxy sampling.
        class_indices = {}
        for i, (_, label) in enumerate(dataset):
            if label not in class_indices:
                class_indices[label] = []
            class_indices[label].append(i)
        num_samples = int(self.size / len(class_indices))
        self.idxs = []
        for indices in class_indices.values():
            sampled_indices = np.random.choice(indices, num_samples, replace=False)
            self.idxs.extend(sampled_indices)

        self.targets = np.array(dataset.targets)[self.idxs]

    def __len__(self):
        """Return the proxy subset size."""
        return len(self.idxs)

    def __getitem__(self, item):
        """Return one proxy sample by local index."""
        image, label = self.dataset[self.idxs[item]]
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        return image, label

def get_proxy_datset(dataset_test_original,args):
    """Build a balanced proxy dataset from the selected proxy source."""
    if args.proxy_dataset == args.dataset:
        return ProxyDataset(dataset_test_original, args.size_p, args)
    else:
        if args.proxy_dataset == 'cifar10':
            data_path = './data/cifar10'
            trans_val = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])],
            )
            dataset = datasets.CIFAR10(data_path, train=False, download=True, transform=trans_val)
            return ProxyDataset(dataset, args.size_p, args)
        elif args.proxy_dataset == 'cifar100':
            data_path = './data/cifar100'
            trans_val = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                    std=[0.267, 0.256, 0.276])],
            )
            dataset = datasets.CIFAR100(data_path, train=False, download=True, transform=trans_val)
            return ProxyDataset(dataset, args.size_p, args)
        elif args.proxy_dataset == 'clothing1m':
            data_path = './data/clothing1M/'
            trans_val = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                    std=[0.267, 0.256, 0.276])],
            )
            dataset = Clothing(data_path, trans_val, "test")
            return ProxyDataset(dataset, args.size_p, args)

        elif args.proxy_dataset == 'fmnist':
            data_path = './data/fmnist'
            trans_val = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))]
            )
            dataset = datasets.FashionMNIST(data_path, download=True, train=False, transform=trans_val)
            return ProxyDataset(dataset, args.size_p, args)

    raise ValueError(f'Unrecognized proxy dataset: {args.proxy_dataset}')
