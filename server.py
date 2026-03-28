import socket
import pickle
from config import NUM_CLIENTS_PER_ROUND, MODE

from segmented_ckks import deserialize_segments, serialize_segments, create_context

HOST = '127.0.0.1'
PORT = 5000

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen()

print(f"Server started in MODE: {MODE}")

context = create_context()

client_updates = []
client_conns = []

while True:
    conn, addr = server.accept()

    # 🔥 Receive length
    data_len_bytes = conn.recv(8)
    if not data_len_bytes:
        continue

    data_len = int.from_bytes(data_len_bytes, 'big')

    # 🔥 Receive full data
    data = b''
    while len(data) < data_len:
        packet = conn.recv(4096)
        if not packet:
            break
        data += packet

    update = pickle.loads(data)

    client_updates.append(update)
    client_conns.append(conn)

    print(f"Received update: {len(client_updates)} clients")

    if len(client_updates) >= NUM_CLIENTS_PER_ROUND:

        print("Aggregating...")

        # 🔹 NORMAL
        if MODE == "normal":
            agg = client_updates[0]

            for i in range(1, len(client_updates)):
                for j in range(len(agg)):
                    agg[j] += client_updates[i][j]

            agg = [x / len(client_updates) for x in agg]

        # 🔹 CKKS / SEGMENTED
        else:
            deserialized = [
                deserialize_segments(context, upd) for upd in client_updates
            ]

            agg = deserialized[0]

            for i in range(1, len(deserialized)):
                for j in range(len(agg)):
                    agg[j] += deserialized[i][j]

            for j in range(len(agg)):
                agg[j] *= (1 / len(deserialized))

            agg = serialize_segments(agg)

        print("Aggregation done")

        response = pickle.dumps(agg)

        for c in client_conns:
            # 🔥 Send length + data
            c.sendall(len(response).to_bytes(8, 'big'))
            c.sendall(response)
            c.close()

        client_updates = []
        client_conns = []