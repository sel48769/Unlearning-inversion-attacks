import os
from checkpoint_utils import load_checkpoint, compute_delta_obs, save_delta_obs


FT_CKPT = "results/models/resnet18_stl10_ex1000_/final.pth"
UNLEARN_CKPT = "results/models/resnet18_stl10_ex1000_s0/final.pth"

OUTPUT_DIR = "caramel_outputs"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "delta_obs.pt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading fine-tuned checkpoint...")
theta_ft = load_checkpoint(FT_CKPT, device="cpu")

print("Loading unlearned checkpoint...")
theta_unlearn = load_checkpoint(UNLEARN_CKPT, device="cpu")

print("Computing delta_obs...")
delta_obs = compute_delta_obs(theta_ft, theta_unlearn)

print(f"Number of matched parameter tensors: {len(delta_obs)}")

for name, tensor in list(delta_obs.items())[:5]:
    print(name, tensor.shape, tensor.norm().item())

save_delta_obs(delta_obs, OUTPUT_PATH)
