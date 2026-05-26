import os
import torch


GRAD_DIR = "caramel_outputs/retain_grads"
NUM_TEST_GRADS = 5


grad_files = sorted([
    os.path.join(GRAD_DIR, f)
    for f in os.listdir(GRAD_DIR)
    if f.endswith(".pt")
])

grad_files = grad_files[:NUM_TEST_GRADS]

print(f"Loading {len(grad_files)} gradient vectors...")

grads = []

for path in grad_files:
    g = torch.load(path, map_location="cpu")
    print(path, g.shape, g.norm().item())
    grads.append(g)

B = torch.stack(grads, dim=0)

print("B shape:", B.shape)

print("Running small SVD test...")

U, S, Vh = torch.linalg.svd(B, full_matrices=False)

print("U shape:", U.shape)
print("S shape:", S.shape)
print("Vh shape:", Vh.shape)
print("Singular values:", S)
