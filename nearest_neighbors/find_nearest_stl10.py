import os
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from PIL import Image
import matplotlib.pyplot as plt

import recovery as rs

# STL-10 normalization used by the repo
STL10_MEAN = (0.4467, 0.4398, 0.4066)
STL10_STD = (0.2603, 0.2566, 0.2713)

CLASS_NAMES = [
    "airplane", "bird", "car", "cat", "deer",
    "dog", "horse", "monkey", "ship", "truck"
]


def denormalize(img_tensor):
    mean = torch.tensor(STL10_MEAN).view(3, 1, 1)
    std = torch.tensor(STL10_STD).view(3, 1, 1)
    img = img_tensor.cpu() * std + mean
    return torch.clamp(img, 0, 1)


# -----------------------------
# 1. Load model
# -----------------------------
def load_model(ckpt_path, device):
    final_dict = torch.load(ckpt_path, map_location=device)
    state_dict = final_dict["net_sd"]

    model, _ = rs.construct_model("ResNet18", num_classes=10, num_channels=3)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# -----------------------------
# 2. Penultimate-layer features
# -----------------------------
def extract_features(model, x):
    with torch.no_grad():
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)

        for layer in model.layers:
            x = layer(x)

        x = model.pool(x)
        x = torch.flatten(x, 1)

    return x


# -----------------------------
# 3. Classifier prediction
# -----------------------------
def predict_logits(model, x):
    with torch.no_grad():
        return model(x)


# -----------------------------
# 4. Load STL-10
# -----------------------------
def load_stl10():
    feature_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])

    vis_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
    ])

    dataset_feat = datasets.STL10(
        root="datasets/stl10",
        split="train",
        download=False,
        transform=feature_transform,
    )

    dataset_vis = datasets.STL10(
        root="datasets/stl10",
        split="train",
        download=False,
        transform=vis_transform,
    )

    return dataset_feat, dataset_vis


# -----------------------------
# 5. Compute dataset features
# -----------------------------
def compute_dataset_features(model, dataset_feat, dataset_vis, device):
    features = []
    vis_images = []
    labels = []

    for i in range(len(dataset_feat)):
        img_feat, label = dataset_feat[i]
        img_vis, _ = dataset_vis[i]

        img_feat = img_feat.unsqueeze(0).to(device)
        feat = extract_features(model, img_feat)

        features.append(feat.cpu())
        vis_images.append(img_vis)
        labels.append(label)

    features = torch.cat(features, dim=0)
    labels = torch.tensor(labels)
    return features, vis_images, labels


# -----------------------------
# 6. Load generated image
# -----------------------------
def load_generated_image(path):
    vis_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
    ])

    feat_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])

    img = Image.open(path).convert("RGB")
    img_vis = vis_transform(img).unsqueeze(0)
    img_feat = feat_transform(img).unsqueeze(0)
    return img_vis, img_feat


# -----------------------------
# 7. Find nearest neighbors
# -----------------------------
def find_nearest(gen_feat, dataset_feats, k=5, allowed_indices=None):
    gen_feat = F.normalize(gen_feat, dim=1)
    dataset_feats = F.normalize(dataset_feats, dim=1)

    if allowed_indices is not None:
        filtered_feats = dataset_feats[allowed_indices]
        sims = torch.matmul(filtered_feats, gen_feat.T).squeeze(1)
        topk = torch.topk(sims, k=min(k, len(allowed_indices)))
        return allowed_indices[topk.indices], topk.values

    sims = torch.matmul(dataset_feats, gen_feat.T).squeeze(1)
    topk = torch.topk(sims, k=k)
    return topk.indices, topk.values


# -----------------------------
# 8. Plot results
# -----------------------------
def plot_results(gen_img_vis, dataset_imgs, dataset_labels, indices, scores, save_path, title_prefix):
    fig, axes = plt.subplots(1, len(indices) + 1, figsize=(3 * (len(indices) + 1), 3.5))

    axes[0].imshow(gen_img_vis.squeeze().permute(1, 2, 0))
    axes[0].set_title("Generated")
    axes[0].axis("off")

    for i, idx in enumerate(indices.tolist()):
        img = dataset_imgs[idx]
        label = int(dataset_labels[idx].item())
        class_name = CLASS_NAMES[label]
        score = float(scores[i].item())

        axes[i + 1].imshow(img.permute(1, 2, 0))
        axes[i + 1].set_title(f"{class_name}\nidx={idx}\n{score:.3f}")
        axes[i + 1].axis("off")

    plt.suptitle(title_prefix)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = "results/models/resnet18_stl10_ex1000_/final.pth"
    gen_img_path = "../stable-diffusion/outputs/compare_guided/samples/00003.png"
    topk = 5

    print("Loading model...")
    model = load_model(ckpt, device)

    print("Loading STL-10...")
    dataset_feat, dataset_vis = load_stl10()

    print("Computing dataset features...")
    dataset_feats, dataset_imgs, dataset_labels = compute_dataset_features(
        model, dataset_feat, dataset_vis, device
    )

    print("Loading generated image...")
    gen_img_vis, gen_img_feat = load_generated_image(gen_img_path)
    gen_img_feat = gen_img_feat.to(device)

    print("Extracting generated image feature...")
    gen_feat = extract_features(model, gen_img_feat).cpu()

    print("Predicting generated image class...")
    logits = predict_logits(model, gen_img_feat).cpu()
    pred_label = int(torch.argmax(logits, dim=1).item())
    pred_name = CLASS_NAMES[pred_label]
    print(f"Predicted class: {pred_label} ({pred_name})")

    print("Finding global nearest neighbors...")
    global_indices, global_scores = find_nearest(gen_feat, dataset_feats, k=topk)
    print("Global top matches:", global_indices.tolist())
    print("Global scores:", global_scores.tolist())

    dog_like_path = "nearest_neighbors_global.png"
    plot_results(
        gen_img_vis,
        dataset_imgs,
        dataset_labels,
        global_indices,
        global_scores,
        dog_like_path,
        title_prefix=f"Global nearest neighbors | predicted={pred_name}",
    )
    print(f"Saved global neighbor figure to: {dog_like_path}")

    print("Finding class-restricted nearest neighbors...")
    allowed_indices = torch.where(dataset_labels == pred_label)[0]
    class_indices, class_scores = find_nearest(
        gen_feat, dataset_feats, k=topk, allowed_indices=allowed_indices
    )
    print("Class-restricted top matches:", class_indices.tolist())
    print("Class-restricted scores:", class_scores.tolist())

    class_path = "nearest_neighbors_class_restricted.png"
    plot_results(
        gen_img_vis,
        dataset_imgs,
        dataset_labels,
        class_indices,
        class_scores,
        class_path,
        title_prefix=f"Class-restricted nearest neighbors | class={pred_name}",
    )
    print(f"Saved class-restricted neighbor figure to: {class_path}")
