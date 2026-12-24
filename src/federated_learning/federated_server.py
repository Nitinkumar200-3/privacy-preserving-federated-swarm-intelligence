from src.clients.edge_client import EdgeClient
from src.data.non_iid_data import create_non_iid_data
from src.federated_learning.fedavg import federated_average


def run_federated_learning():

    client_data = create_non_iid_data()

    client_updates = []

    print("Starting Federated Learning...")

    for client_id, data in client_data.items():

        client = EdgeClient(
            client_id,
            data["X"],
            data["y"]
        )

        update = client.train_local()

        client_updates.append(update)

        print(
            f"{client_id} trained successfully. "
            f"Samples: {update['samples']}"
        )

    global_model = federated_average(client_updates)

    print("\nFederated Aggregation Completed!")
    print("Total samples:", global_model["total_samples"])
    print("Global weights:", global_model["weights"])
    print("Global bias:", global_model["bias"])

    return global_model


if __name__ == "__main__":
    run_federated_learning()