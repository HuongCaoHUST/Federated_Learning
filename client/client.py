import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import flwr as fl
import torch
from flwr.common import NDArrays, Scalar
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from common import load_config
from model import create_model, get_parameters, set_parameters


class TensorListDataset(Dataset):
    def __init__(self, path: Path) -> None:
        self.samples = torch.load(path, map_location="cpu")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


def get_device(use_cuda: bool) -> torch.device:
    if torch.cuda.is_available() and use_cuda:
        return torch.device("cuda")
    return torch.device("cpu")


def load_data(
    client_id: int, data_dir: str, batch_size: int, num_workers: int
) -> Tuple[DataLoader, DataLoader]:
    client_dir = Path(data_dir) / f"client_{client_id}"
    train_file = client_dir / "train.pt"
    test_file = client_dir / "test.pt"
    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"Missing partition files for client_{client_id}. "
            "Run scripts/partition_cifar10.py or start docker compose with data-init."
        )
    trainloader = DataLoader(
        TensorListDataset(train_file),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    testloader = DataLoader(
        TensorListDataset(test_file),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return trainloader, testloader


def train(
    model: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    device: torch.device,
    max_batches: Optional[int],
    optimizer_config: Dict[str, float],
) -> None:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(optimizer_config["lr"]),
        momentum=float(optimizer_config["momentum"]),
        weight_decay=float(optimizer_config["weight_decay"]),
    )
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        num_batches = 0
        total_batches = min(len(trainloader), max_batches) if max_batches is not None else len(trainloader)
        progress = tqdm(
            enumerate(trainloader, start=1),
            total=total_batches,
            desc=f"train epoch {epoch + 1}/{epochs}",
            unit="batch",
            ascii=True,
            dynamic_ncols=False,
            leave=True,
        )
        for batch_idx, (images, labels) in progress:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            num_batches += 1
            progress.set_postfix(loss=f"{running_loss / num_batches:.4f}")
            if max_batches is not None and batch_idx >= max_batches:
                break
        print(
            f"epoch={epoch + 1}/{epochs} done batches={num_batches} "
            f"loss={running_loss / max(num_batches, 1):.4f}",
            flush=True,
        )


def test(
    model: nn.Module,
    testloader: DataLoader,
    device: torch.device,
    max_batches: Optional[int],
) -> Tuple[float, float]:
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0
    loss_total = 0.0
    model.eval()
    with torch.no_grad():
        total_batches = min(len(testloader), max_batches) if max_batches is not None else len(testloader)
        progress = tqdm(
            enumerate(testloader, start=1),
            total=total_batches,
            desc="evaluate",
            unit="batch",
            ascii=True,
            dynamic_ncols=False,
            leave=True,
        )
        for batch_idx, (images, labels) in progress:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss_total += criterion(outputs, labels).item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            progress.set_postfix(loss=f"{loss_total / total:.4f}", acc=f"{correct / total:.4f}")
            if max_batches is not None and batch_idx >= max_batches:
                break
    return loss_total / total, correct / total


class FlowerClient(fl.client.NumPyClient):
    def __init__(
        self,
        model: nn.Module,
        trainloader: DataLoader,
        testloader: DataLoader,
        device: torch.device,
        local_epochs: int,
        max_train_batches: Optional[int],
        max_eval_batches: Optional[int],
        optimizer_config: Dict[str, float],
    ) -> None:
        self.model = model
        self.trainloader = trainloader
        self.testloader = testloader
        self.device = device
        self.local_epochs = local_epochs
        self.max_train_batches = max_train_batches
        self.max_eval_batches = max_eval_batches
        self.optimizer_config = optimizer_config

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return get_parameters(self.model)

    def fit(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        epochs = int(config.get("local_epochs", self.local_epochs))
        train(
            self.model,
            self.trainloader,
            epochs,
            self.device,
            self.max_train_batches,
            self.optimizer_config,
        )
        return get_parameters(self.model), len(self.trainloader.dataset), {"local_epochs": epochs}

    def evaluate(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        loss, accuracy = test(self.model, self.testloader, self.device, self.max_eval_batches)
        return float(loss), len(self.testloader.dataset), {"accuracy": float(accuracy)}


def main() -> None:
    config = load_config(os.getenv("CONFIG_PATH", "/app/config.yaml"))
    client_config = config["client"]
    dataset_config = config["dataset"]
    federated_config = config["federated"]
    model_config = config["model"]
    optimizer_config = config["optimizer"]

    client_id = int(os.environ["CLIENT_ID"])
    server_address = str(client_config["server_address"])
    data_dir = str(dataset_config["data_dir"])
    batch_size = int(client_config["batch_size"])
    num_workers = int(client_config["num_workers"])
    local_epochs = int(federated_config["local_epochs"])
    max_train_batches = client_config.get("max_train_batches")
    max_eval_batches = client_config.get("max_eval_batches")
    max_train_batches = int(max_train_batches) if max_train_batches is not None else None
    max_eval_batches = int(max_eval_batches) if max_eval_batches is not None else None

    device = get_device(bool(client_config["use_cuda"]))
    model = create_model(model_config).to(device)
    trainloader, testloader = load_data(client_id, data_dir, batch_size, num_workers)

    print(
        f"Starting client_{client_id} on {device}, server={server_address}, "
        f"max_train_batches={max_train_batches}, max_eval_batches={max_eval_batches}",
        flush=True,
    )
    fl.client.start_client(
        server_address=server_address,
        client=FlowerClient(
            model,
            trainloader,
            testloader,
            device,
            local_epochs,
            max_train_batches,
            max_eval_batches,
            optimizer_config,
        ).to_client(),
        grpc_max_message_length=1024 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
