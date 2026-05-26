from proxy_dataset import build_proxy_loader


IMAGE_DIR = "../stable-diffusion/caramel/proxy_retain/images"
LABELS_CSV = "../stable-diffusion/caramel/proxy_retain/labels.csv"


loader = build_proxy_loader(
    image_dir=IMAGE_DIR,
    labels_csv=LABELS_CSV,
    batch_size=4,
    shuffle=False,
)

print(f"Number of batches: {len(loader)}")

images, labels = next(iter(loader))

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Labels:", labels)
