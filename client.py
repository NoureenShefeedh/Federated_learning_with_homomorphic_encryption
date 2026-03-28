import socket
import pickle
import time
import torch
import sys

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import MediumCNN
from utils import flatten_weights, rebuild_weights
from segmented_ckks import (
    create_context, segment_vector,
    encrypt_segments, decrypt_segments,
    serialize_segments, deserialize_segments
)
from config import MODE, SEGMENT_SIZE, ROUNDS

HOST = '127.0.0.1'
PORT = 5000

client_id = int(sys.argv[1])

# 🔹 Accuracy over full subset
def calculate_accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            outputs = model(x)
            _, predicted = torch.max(outputs, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()

    model.train()
    return 100 * correct / total

# 🔹 Dataset split
transform = transforms.Compose([transforms.ToTensor()])
dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)

# Each client gets 1000 samples (adjust if needed)
subset = torch.utils.data.Subset(dataset, range(client_id*1000, (client_id+1)*1000))
loader = DataLoader(subset, batch_size=32, shuffle=True)

# 🔹 Display labels per client
labels = set([dataset[i][1] for i in subset.indices])
print(f"Client {client_id} unique labels: {labels}")

# 🔹 Model, optimizer, loss
model = MediumCNN()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

# 🔹 CKKS context
context = create_context() if MODE != "normal" else None

# 🔹 Training rounds
for r in range(ROUNDS):
    print(f"\n--- Round {r+1} ({MODE}) | Client {client_id} ---")
    start_time = time.time()

    # 🔹 Before training accuracy
    before_acc = calculate_accuracy(model, loader)
    print("Before Training Accuracy:", before_acc)

    # 🔹 Local training (train on full subset)
    for i, (x, y) in enumerate(loader):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

    # 🔹 After local training accuracy
    after_local_acc = calculate_accuracy(model, loader)
    print("After Local Training Accuracy:", after_local_acc)

    # 🔹 Flatten model weights
    weights = model.state_dict()
    flat = flatten_weights(weights)

    # 🔹 Mode switch
    if MODE == "normal":
        send_data = flat
    elif MODE == "ckks":
        enc = encrypt_segments(context, [flat])
        send_data = serialize_segments(enc)
    elif MODE == "segmented":
        segments = segment_vector(flat, SEGMENT_SIZE)
        enc = encrypt_segments(context, segments)
        send_data = serialize_segments(enc)

    # 🔹 Connect to server
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect((HOST, PORT))

    data_bytes = pickle.dumps(send_data)

    # 🔹 Send length + data
    client.sendall(len(data_bytes).to_bytes(8, 'big'))
    client.sendall(data_bytes)

    # 🔹 Receive length
    data_len_bytes = client.recv(8)
    data_len = int.from_bytes(data_len_bytes, 'big')

    # 🔹 Receive full data
    data = b''
    while len(data) < data_len:
        packet = client.recv(4096)
        data += packet

    received = pickle.loads(data)

    # 🔹 Decrypt if needed
    if MODE == "normal":
        global_weights = received
    else:
        enc_received = deserialize_segments(context, received)
        global_weights = decrypt_segments(enc_received)

    # 🔹 Update local model
    new_state = rebuild_weights(global_weights, model)
    model.load_state_dict(new_state)

    # 🔹 After federated update accuracy
    after_global_acc = calculate_accuracy(model, loader)
    print("After Federated Update Accuracy:", after_global_acc)

    end_time = time.time()
    print("Round Time:", end_time - start_time)
    print("Data size:", len(data_bytes))

    client.close()