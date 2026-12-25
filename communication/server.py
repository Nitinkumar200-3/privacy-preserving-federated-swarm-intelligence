import socket
import json
import numpy as np

from src.federated_learning.fedavg import federated_average


HOST = "0.0.0.0"
PORT = 5000
NUM_CLIENTS = 3


def start_server():

    client_updates = []

    server = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    )

    server.setsockopt(
        socket.SOL_SOCKET,
        socket.SO_REUSEADDR,
        1
    )

    server.bind((HOST, PORT))
    server.listen(NUM_CLIENTS)

    print("Federated Server Started!")
    print(f"Listening on port {PORT}")

    try:
        while len(client_updates) < NUM_CLIENTS:

            conn, address = server.accept()

            with conn:
                file = conn.makefile("r", encoding="utf-8")
                line = file.readline()

                if not line:
                    continue

                update = json.loads(line)

                update["weights"] = np.array(
                    update["weights"]
                )
                update["bias"] = np.array(
                    update["bias"]
                )

                client_updates.append(update)

                print(
                    f"Received update from "
                    f"{update['client_id']}"
                )

                print(
                    f"Samples: {update['samples']}"
                )

                conn.sendall(
                    b'{"status":"received"}\n'
                )

        global_model = federated_average(client_updates)

        print("\nFederated Aggregation Completed!")
        print("Total samples:", global_model["total_samples"])
        print("Global weights:", global_model["weights"])
        print("Global bias:", global_model["bias"])

    finally:
        server.close()


if __name__ == "__main__":
    start_server()