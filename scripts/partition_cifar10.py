import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Subset, random_split
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import load_config


def split_dataset(dataset, num_clients: int, seed: int) -> List[torch.utils.data.Subset]:
    base_size = len(dataset) // num_clients
    lengths = [base_size] * num_clients
    lengths[-1] += len(dataset) - sum(lengths)
    generator = torch.Generator().manual_seed(seed)
    return list(random_split(dataset, lengths, generator=generator))


def split_dataset_dirichlet(
    dataset,
    num_clients: int,
    alpha: float,
    seed: int,
) -> List[torch.utils.data.Subset]:
    if alpha <= 0:
        raise ValueError(f"Dirichlet alpha must be > 0, got {alpha}")

    rng = np.random.default_rng(seed)
    labels = np.array([int(dataset[index][1]) for index in range(len(dataset))])
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for class_id in sorted(np.unique(labels)):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
        class_splits = np.split(class_indices, split_points)
        for client_id, indices in enumerate(class_splits):
            client_indices[client_id].extend(indices.tolist())

    for indices in client_indices:
        rng.shuffle(indices)

    return [Subset(dataset, indices) for indices in client_indices]


def fraction_subset(dataset, fraction: float, seed: int) -> Subset:
    if not 0 < fraction <= 1:
        raise ValueError(f"Dataset fraction must be in (0, 1], got {fraction}")
    subset_size = max(1, int(len(dataset) * fraction))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
    return Subset(dataset, indices)


def partition_dataset(dataset, num_clients: int, seed: int, partition_config: Dict) -> List[Subset]:
    partition_type = str(partition_config.get("type", "iid")).lower().replace("-", "_")
    if partition_type == "iid":
        return split_dataset(dataset, num_clients, seed)
    if partition_type in {"non_iid", "noniid"}:
        alpha = float(partition_config.get("dirichlet_alpha", 0.5))
        return split_dataset_dirichlet(dataset, num_clients, alpha, seed)
    raise ValueError("dataset.partition.type must be 'iid' or 'non_iid'")


def label_distribution(subset: Subset) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for index in subset.indices:
        _, label = subset.dataset[index]
        label = int(label)
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def save_subset(dataset, subset, output_file: Path, description: str) -> None:
    samples = []
    for index in tqdm(subset.indices, desc=description, unit="sample", ascii=True, dynamic_ncols=False):
        image, target = subset.dataset[index]
        samples.append((image, int(target)))
    torch.save(samples, output_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and IID-partition CIFAR-10.")
    parser.add_argument("--config", default=os.getenv("CONFIG_PATH", "/app/config.yaml"))
    parser.add_argument("--output-dir", default=None, help="Directory mounted by clients")
    parser.add_argument("--num-clients", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_config = config["dataset"]
    federated_config = config["federated"]
    partition_config = dataset_config.get("partition", {"type": "iid"})

    num_clients = args.num_clients or int(federated_config["num_clients"])
    seed = args.seed or int(dataset_config["seed"])
    output_dir = Path(args.output_dir or dataset_config["data_dir"])
    raw_dir = output_dir / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    trainset = datasets.CIFAR10(root=raw_dir, train=True, download=True, transform=transform)
    testset = datasets.CIFAR10(root=raw_dir, train=False, download=True, transform=transform)
    trainset = fraction_subset(trainset, float(dataset_config["train_fraction"]), seed)
    testset = fraction_subset(testset, float(dataset_config["test_fraction"]), seed + 1)

    train_splits = partition_dataset(trainset, num_clients, seed, partition_config)
    test_splits = partition_dataset(testset, num_clients, seed + 1, partition_config)

    for client_id, (train_subset, test_subset) in enumerate(zip(train_splits, test_splits)):
        client_dir = output_dir / f"client_{client_id}"
        client_dir.mkdir(parents=True, exist_ok=True)
        save_subset(trainset, train_subset, client_dir / "train.pt", f"client_{client_id} train")
        save_subset(testset, test_subset, client_dir / "test.pt", f"client_{client_id} test")
        print(
            f"client_{client_id}: train={len(train_subset)} samples, "
            f"test={len(test_subset)} samples, "
            f"train_labels={label_distribution(train_subset)}, "
            f"test_labels={label_distribution(test_subset)}"
        )


if __name__ == "__main__":
    main()
