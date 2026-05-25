import os
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from PIL import Image
import matplotlib.pyplot as plt
import clip

CLASS_NAMES = [
    "airplane", "bird", "car", "cat", "deer",
    "dog", "horse", "monkey", "ship", "truck"
]


def load_clip_model(device):
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, preprocess


def load_stl10_for_clip(preprocess):
    dataset_clip = datasets.STL10(
        root="datasets/stl10",
        split="train",
        download=False,
        transform=preprocess,
    )

    dataset_vis = datasets.STL10(
        root="datasets/stl10",
        split="train",
        download=False,
        transform=transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ]),
    )

    return dataset_clip, dataset_vis


def compute_dataset_features(model, dataset_clip, dataset_vis, device):
    features = []
    vis_images = []
    labels = []

    with torch.no_grad():
        for i in range(len(dataset_clip)):
            img_clip, label = dataset_clip[i]
            img_vis, _ = dataset_vis[i]

            img_clip = img_clip.unsqueeze(0).to(device)
            feat = model.encode_image(img_clip).float()
            feat = F.normalize(feat, dim=1)

            features.append(feat.cpu())
            vis_images.append(img_vis)
            labels.append(label)

    features = torch.cat(features, dim=0)
    labels = torch.tensor(labels)
    return features, vis_images, labels


def load_generated_image(path, preprocess):
    img = Image.open(path).convert("RGB")

    img_clip = preprocess(img).unsqueeze(0)
    img_vis = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
    ])(img).unsqueeze(0)

    return img_clip, img_vis


def find_nearest(gen_feat, dataset_feats, k=5, allowed_indices=None):
    gen_feat = gen_feat.float()
    dataset_feats = dataset_feats.float()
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

    gen_img_path = "../stable-diffusion/outputs/compare_guided/samples/00003.png"
    topk = 5

    print("Loading CLIP...")
    model, preprocess = load_clip_model(device)

    print("Loading STL-10...")
    dataset_clip, dataset_vis = load_stl10_for_clip(preprocess)

    print("Computing STL-10 CLIP features...")
    dataset_feats, dataset_imgs, dataset_labels = compute_dataset_features(
        model, dataset_clip, dataset_vis, device
    )

    print("Loading generated image...")
    gen_img_clip, gen_img_vis = load_generated_image(gen_img_path, preprocess)
    gen_img_clip = gen_img_clip.to(device)

    print("Extracting generated image CLIP feature...")
    with torch.no_grad():
        gen_feat = model.encode_image(gen_img_clip).float()
        gen_feat = F.normalize(gen_feat, dim=1).cpu()

    print("Finding global nearest neighbors...")
    global_indices, global_scores = find_nearest(gen_feat, dataset_feats, k=topk)
    print("Global top matches:", global_indices.tolist())
    print("Global scores:", global_scores.tolist())

    global_path = "nearest_neighbors_clip_global.png"
    plot_results(
        gen_img_vis,
        dataset_imgs,
        dataset_labels,
        global_indices,
        global_scores,
        global_path,
        title_prefix="CLIP global nearest neighbors",
    )
    print(f"Saved global CLIP neighbor figure to: {global_path}")

    dog_label = 5
    allowed_indices = torch.where(dataset_labels == dog_label)[0]

    print("Finding dog-only nearest neighbors...")
    class_indices, class_scores = find_nearest(
        gen_feat, dataset_feats, k=topk, allowed_indices=allowed_indices
    )
    print("Dog-only top matches:", class_indices.tolist())
    print("Dog-only scores:", class_scores.tolist())

    class_path = "nearest_neighbors_clip_dog_only.png"
    plot_results(
        gen_img_vis,
        dataset_imgs,
        dataset_labels,
        class_indices,
        class_scores,
        class_path,
        title_prefix="CLIP dog-only nearest neighbors",
    )
    print(f"Saved dog-only CLIP neighbor figure to: {class_path}")
