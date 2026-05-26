import torch
import torch.nn as nn

from proxy_dataset import build_proxy_loader
from model_utils import load_ft_model


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FT_CKPT = "results/models/resnet18_stl10_ex1000_/final.pth"

IMAGE_DIR = "../stable-diffusion/caramel/proxy_retain/images"
LABELS_CSV = "../stable-diffusion/caramel/proxy_retain/labels.csv"


def flatten_gradients(model):
    grads = []

    for param in model.parameters():
        if param.grad is not None:
            grads.append(param.grad.detach().flatten())

    return torch.cat(grads)


print("Loading model...")
model = load_ft_model(FT_CKPT, device=DEVICE)

print("Building proxy loader...")
loader = build_proxy_loader(
    image_dir=IMAGE_DIR,
    labels_csv=LABELS_CSV,
    batch_size=1,
    shuffle=False,
)

criterion = nn.CrossEntropyLoss()

print("Getting one proxy batch...")

images, labels = next(iter(loader))

images = images.to(DEVICE)
labels = labels.to(DEVICE)

print("Forward pass...")
outputs = model(images)

print("Output shape:", outputs.shape)

loss = criterion(outputs, labels)

print("Loss:", loss.item())

print("Backward pass...")

model.zero_grad()

loss.backward()

grad_vector = flatten_gradients(model)

print("Gradient vector shape:", grad_vector.shape)

print("Gradient norm:", grad_vector.norm().item())
