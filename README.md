# Federated Learning with Homomorphic Encryption

A minimal federated learning simulation that trains a CNN on MNIST across multiple clients, with **CKKS homomorphic encryption** applied to client model updates so the server can aggregate weights without ever seeing them in plaintext.

## Why

In standard federated learning, clients send raw model weight updates to a central server for averaging. That server sees every update in the clear — a real privacy leak if updates can be reverse-engineered to leak training data. This project explores closing that gap using the **CKKS scheme** (via [TenSEAL](https://github.com/OpenMined/TenSEAL)), which supports approximate arithmetic on encrypted real numbers, making it possible to average encrypted weight vectors directly.

## How it works

- **`server.py`** — a TCP socket server that collects weight updates from `NUM_CLIENTS_PER_ROUND` clients per round, aggregates (sums and averages) them, and broadcasts the aggregated result back to every connected client.
- **`client.py`** — each client loads a disjoint 1,000-sample slice of MNIST, trains a local CNN (`MediumCNN` from `model.py`) for one local epoch, flattens its weights, and sends them to the server. It then receives the aggregated global weights back and loads them into its local model. Accuracy is logged before local training, after local training, and after the federated update, alongside round time and payload size — useful for comparing plaintext vs. encrypted overhead.
- **`segmented_ckks.py`** — wraps TenSEAL to create a CKKS encryption context (poly modulus degree 8192, with Galois and relinearization keys generated for encrypted operations), and handles encrypting, decrypting, and serializing weight vectors for transport over the socket.
- **`model.py`** — a small CNN (`MediumCNN`): two conv layers + max-pooling, feeding into three fully connected layers, sized for 28x28 MNIST digits.
- **`utils.py`** — helpers to flatten a PyTorch `state_dict` into a flat vector (for encryption) and rebuild it back into a `state_dict` after aggregation.
- **`config.py`** — central switch for experiment mode and hyperparameters.

### Modes

Set in `config.py` via `MODE`:

| Mode | Behavior |
|---|---|
| `normal` | Plaintext federated averaging (baseline, no encryption) |
| `ckks` | Encrypts each client's full flattened weight vector as a single CKKS ciphertext |
| `segmented` | Splits the weight vector into fixed-size chunks (`SEGMENT_SIZE`) before encrypting each chunk separately — reduces per-ciphertext size and works around CKKS vector-length limits |

Other config values: `NUM_CLIENTS_PER_ROUND` (clients the server waits for before aggregating), `ROUNDS` (federated rounds per client run).

## Getting started

### Requirements
```
torch
torchvision
tenseal
```
Install with:
```bash
pip install torch torchvision tenseal
```

### Run it

1. Set the desired `MODE` in `config.py`.
2. Start the server:
   ```bash
   python server.py
   ```
3. In separate terminals, start each client with a unique client ID (used to slice the MNIST dataset and tag logs):
   ```bash
   python client.py 0
   python client.py 1
   ```
   Start as many clients as `NUM_CLIENTS_PER_ROUND` requires — the server aggregates once that many updates arrive, then sends the result back to all connected clients.

MNIST is downloaded automatically into `./data` on first run.

## What each client logs per round

- Accuracy before local training
- Accuracy after local training (pre-aggregation)
- Accuracy after the federated update (post-aggregation)
- Round time and serialized payload size — handy for comparing the cost of `normal` vs `ckks` vs `segmented` modes

## Notes / limitations

- This is a research/learning prototype, not a production FL system: sockets are unauthenticated, there's no client dropout handling, and the server currently blocks synchronously waiting for exactly `NUM_CLIENTS_PER_ROUND` connections.
- CKKS is approximate arithmetic — decrypted values will have small numerical error compared to plaintext aggregation, which is expected behavior of the scheme, not a bug.
- `segmented` mode exists specifically to handle weight vectors larger than what a single CKKS ciphertext can efficiently hold.

## Tech stack

Python · PyTorch · TenSEAL (CKKS homomorphic encryption) · raw TCP sockets
