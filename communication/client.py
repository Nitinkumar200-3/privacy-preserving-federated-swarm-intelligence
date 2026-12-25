import socket
import json
import os

from src.clients.edge_client import EdgeClient
from src.data.non_iid_data import create_non_iid_data


SERVER_HOST = os.getenv("SERVER_HOST", "localhost")
SERVER_PORT = 5000


def send_update(client_id, update):

    payload = {
        "client_id": update["client_id"],
        "weights": update["weights"].tolist(),
        "bias": update["bias"].tolist(),
        "samples": update["samples"]
    }

    with socket.create_connection(
        (SERVER_HOST, SERVER_PORT),
        timeout=30
    ) as sock:

        sock.sendall(
            (json.dumps(payload) + "\n").encode("utf-8")
        )

        response = sock.makefile("r").readline()

        print(f"{client_id}: Server response: {response}")


def run_client():

    client_id = os.getenv("CLIENT_ID", "client_1")

    client_data = create_non_iid_data()

    data = client_data[client_id]

    client = EdgeClient(
        client_id,
        data["X"],
        data["y"]
    )

    update = client.train_local()

    print(f"{client_id} trained successfully.")

    send_update(client_id, update)


if __name__ == "__main__":
    run_client()