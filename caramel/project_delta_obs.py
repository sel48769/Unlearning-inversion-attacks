import torch


DELTA_PATH = "caramel_outputs/delta_obs.pt"
SUBSPACE_PATH = "caramel_outputs/retain_subspace.pt"
OUTPUT_PATH = "caramel_outputs/refined_forget_signal.pt"


SKIP_KEYWORDS = [
    "running_mean",
    "running_var",
    "num_batches_tracked",
]


def should_skip_key(key):
    return any(word in key for word in SKIP_KEYWORDS)


def flatten_state_dict(state_dict):
    keys = []
    shapes = []
    flats = []

    for key, tensor in state_dict.items():
        if should_skip_key(key):
            print(f"Skipping buffer: {key} {tuple(tensor.shape)}")
            continue

        keys.append(key)
        shapes.append(tensor.shape)
        flats.append(tensor.flatten())

    flat_vector = torch.cat(flats)

    return flat_vector, keys, shapes


def unflatten_vector(vector, keys, shapes):
    output = {}
    offset = 0

    for key, shape in zip(keys, shapes):
        numel = torch.tensor(shape).prod().item()
        chunk = vector[offset:offset + numel]
        output[key] = chunk.reshape(shape)
        offset += numel

    return output


print("Loading delta_obs...")
delta_obs = torch.load(DELTA_PATH, map_location="cpu")

print("Flattening delta_obs...")
delta_vec, keys, shapes = flatten_state_dict(delta_obs)

print("delta_obs vector shape:", delta_vec.shape)

print("Loading retain subspace...")
subspace = torch.load(SUBSPACE_PATH, map_location="cpu")
retain_basis = subspace["retain_basis"]

print("Retain basis shape:", retain_basis.shape)

if delta_vec.numel() != retain_basis.shape[1]:
    raise ValueError(
        f"Shape mismatch after filtering:\n"
        f"delta_vec has {delta_vec.numel()} parameters\n"
        f"retain_basis expects {retain_basis.shape[1]} parameters\n"
        f"Difference: {delta_vec.numel() - retain_basis.shape[1]}"
    )

print("Projecting delta_obs onto retain subspace...")

# retain_basis shape: [rank, num_params]
# delta_vec shape: [num_params]
coeffs = retain_basis @ delta_vec

retain_projection = coeffs @ retain_basis

print("Computing refined forget signal...")
forget_vec = delta_vec - retain_projection

print("delta norm:", delta_vec.norm().item())
print("retain projection norm:", retain_projection.norm().item())
print("forget signal norm:", forget_vec.norm().item())

forget_signal = unflatten_vector(forget_vec, keys, shapes)

save_dict = {
    "refined_forget_signal": forget_signal,
    "forget_vector": forget_vec,
    "retain_projection": retain_projection,
    "coeffs": coeffs,
    "keys": keys,
    "shapes": shapes,
}

torch.save(save_dict, OUTPUT_PATH)

print("Done.")
print(f"Saved refined forget signal to: {OUTPUT_PATH}")
