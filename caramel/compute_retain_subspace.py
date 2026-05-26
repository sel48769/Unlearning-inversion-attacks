import os
import torch


GRAD_DIR = "caramel_outputs/retain_grads"
OUTPUT_PATH = "caramel_outputs/retain_subspace.pt"

RANK = 20


grad_files = sorted([
    os.path.join(GRAD_DIR, f)
    for f in os.listdir(GRAD_DIR)
    if f.endswith(".pt")
])

print(f"Loading {len(grad_files)} gradient vectors...")

grads = []

for path in grad_files:
    g = torch.load(path, map_location="cpu")
    grads.append(g)

B = torch.stack(grads, dim=0)

print("B shape:", B.shape)

print("Running SVD...")
U, S, Vh = torch.linalg.svd(B, full_matrices=False)

rank = min(RANK, Vh.shape[0])

retain_basis = Vh[:rank]

save_dict = {
    "rank": rank,
    "singular_values": S,
    "retain_basis": retain_basis,
    "grad_files": grad_files,
}

torch.save(save_dict, OUTPUT_PATH)

print("Done.")
print(f"Saved retain subspace to: {OUTPUT_PATH}")
print("Retain basis shape:", retain_basis.shape)
print("Top singular values:", S[:rank])
