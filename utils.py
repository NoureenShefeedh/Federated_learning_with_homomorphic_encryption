import torch

def flatten_weights(state_dict):
    flat = []
    for key in state_dict:
        flat.extend(state_dict[key].cpu().numpy().flatten())
    return flat


def rebuild_weights(flat_weights, model):
    new_state = {}
    idx = 0

    for key in model.state_dict():
        shape = model.state_dict()[key].shape
        num_params = torch.prod(torch.tensor(shape)).item()

        values = flat_weights[idx:idx+num_params]
        new_state[key] = torch.tensor(values).view(shape)

        idx += num_params

    return new_state