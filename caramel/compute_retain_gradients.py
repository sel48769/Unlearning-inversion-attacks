import os
import torch
import torch.nn as nn

from proxy_dataset import build_proxy_loader
from model_utils import load_ft_model


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FT_CKPT = "results/models/resnet18_stl10_ex1000_/final.pth"

IMAGE_DIR = "../stable-diffusion/caramel/proxy_retain/images"
LABELS_CSV = "../stable-diffusion/caramel/proxy_retain/labels.csv"

OUTPUT_DIR = "caramel_outputs/retain_grads"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def flatten_gradients(model):
    grads = []

    for param in model.parameters():
        if param.grad is not None:
            grads.append(param.grad.detach().cpu().flatten())

    return torch.cat(grads)


print("Loading fine-tuned model...")
model = load_ft_model(FT_CKPT, device=DEVICE)

print("Building proxy loader...")
loader = build_proxy_loader(
    image_dir=IMAGE_DIR,
    labels_csv=LABELS_CSV,
    batch_size=1,
    shuffle=False,
)

criterion = nn.CrossEntropyLoss()

metadata = []

print(f"Computing retain gradients for {len(loader.dataset)} proxy images...")

for idx, (images, labels) in enumerate(loader):
    images = images.to(DEVICE)
    labels = labels.to(DEVICE)

    model.zero_grad()

    outputs = model(images)
    loss = criterion(outputs, labels)

    loss.backward()

    grad_vector = flatten_gradients(model)

    grad_path = os.path.join(OUTPUT_DIR, f"grad_{idx:05d}.pt")
    torch.save(grad_vector, grad_path)

    metadata.append({
        "idx": idx,
        "label": int(labels.item()),
        "loss": float(loss.item()),
        "grad_norm": float(grad_vector.norm().item()),
        "path": grad_path,
    })

    print(
        f"[{idx + 1}/{len(loader.dataset)}] "
        f"label={int(labels.item())} "
        f"loss={loss.item():.6f} "
        f"grad_norm={grad_vector.norm().item():.6f}"
    )

metadata_path = "caramel_outputs/retain_grad_metadata.pt"
torch.save(metadata, metadata_path)

print("\nDone.")
print(f"Saved gradients to: {OUTPUT_DIR}")
print(f"Saved metadata to: {metadata_path}")
