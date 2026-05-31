import os
from typing import Dict, List, Tuple

import flwr as fl
from flwr.common import Metrics, Scalar

from common import load_config
from model import create_model, get_parameters


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    total_examples = sum(num_examples for num_examples, _ in metrics)
    if total_examples == 0:
        return {}
    accuracy = sum(num_examples * float(m["accuracy"]) for num_examples, m in metrics) / total_examples
    return {"accuracy": accuracy}


def make_fit_config(local_epochs: int):
    def fit_config(server_round: int) -> Dict[str, Scalar]:
        return {"local_epochs": local_epochs, "server_round": server_round}

    return fit_config


def main() -> None:
    config = load_config(os.getenv("CONFIG_PATH", "/app/config.yaml"))
    federated_config = config["federated"]
    model_config = config["model"]
    server_config = config["server"]

    model = create_model(model_config)
    initial_parameters = fl.common.ndarrays_to_parameters(get_parameters(model))

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=float(federated_config["fraction_fit"]),
        fraction_evaluate=float(federated_config["fraction_evaluate"]),
        min_fit_clients=int(federated_config["min_fit_clients"]),
        min_evaluate_clients=int(federated_config["min_evaluate_clients"]),
        min_available_clients=int(federated_config["min_available_clients"]),
        initial_parameters=initial_parameters,
        on_fit_config_fn=make_fit_config(int(federated_config["local_epochs"])),
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    fl.server.start_server(
        server_address=str(server_config["bind_address"]),
        config=fl.server.ServerConfig(num_rounds=int(federated_config["num_rounds"])),
        strategy=strategy,
        grpc_max_message_length=1024 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
