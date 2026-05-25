import os
import glob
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

DOG_LABEL = 5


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


def process_folder(model, preprocess, dataset_feats, dataset_imgs, dataset_labels, device,
                   input_folder, output_folder, method_name, topk=5):
    os.makedirs(output_folder, exist_ok=True)

    dog_indices = torch.where(dataset_labels == DOG_LABEL)[0]
    image_paths = sorted(glob.glob(os.path.join(input_folder, "*.png")))

    results = []

    if not image_paths:
        print(f"No PNG files found in {input_folder}")
        return results

    for img_path in image_paths:
        print(f"\nProcessing {img_path}")
        gen_img_clip, gen_img_vis = load_generated_image(img_path, preprocess)
        gen_img_clip = gen_img_clip.to(device)

        with torch.no_grad():
            gen_feat = model.encode_image(gen_img_clip).float()
            gen_feat = F.normalize(gen_feat, dim=1).cpu()

        nn_indices, nn_scores = find_nearest(
            gen_feat, dataset_feats, k=topk, allowed_indices=dog_indices
        )

        top1 = float(nn_scores[0].item())
        avg_topk = float(nn_scores.mean().item())

        base = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(output_folder, f"{base}_clip_dog_only.png")

        plot_results(
            gen_img_vis,
            dataset_imgs,
            dataset_labels,
            nn_indices,
            nn_scores,
            out_path,
            title_prefix=f"{method_name} | {base} | CLIP dog-only neighbors"
        )

        results.append({
            "method": method_name,
            "image": img_path,
            "top1": top1,
            "avg_topk": avg_topk,
            "figure": out_path,
            "neighbor_indices": nn_indices.tolist(),
            "scores": [float(x) for x in nn_scores.tolist()],
        })

        print(f"Saved figure to: {out_path}")
        print(f"Top-1 similarity: {top1:.4f}")
        print(f"Avg top-{topk} similarity: {avg_topk:.4f}")

    return results


def print_summary(results, title):
    print(f"\n{'=' * 80}")
    print(title)
    print(f"{'=' * 80}")
    print(f"{'Method':<12} {'Image':<60} {'Top-1':<10} {'AvgTop5':<10}")
    print("-" * 80)

    for r in sorted(results, key=lambda x: (x["method"], -x["avg_topk"])):
        print(f'{r["method"]:<12} {r["image"]:<60} {r["top1"]:<10.4f} {r["avg_topk"]:<10.4f}')

    print("-" * 80)


def print_best(results, method_name):
    subset = [r for r in results if r["method"] == method_name]
    if not subset:
        return

    best_top1 = max(subset, key=lambda x: x["top1"])
    best_avg = max(subset, key=lambda x: x["avg_topk"])

    print(f"\nBest {method_name} by Top-1:")
    print(f'  image   : {best_top1["image"]}')
    print(f'  top1    : {best_top1["top1"]:.4f}')
    print(f'  avg_top5: {best_top1["avg_topk"]:.4f}')
    print(f'  figure  : {best_top1["figure"]}')

    print(f"\nBest {method_name} by Avg Top-5:")
    print(f'  image   : {best_avg["image"]}')
    print(f'  top1    : {best_avg["top1"]:.4f}')
    print(f'  avg_top5: {best_avg["avg_topk"]:.4f}')
    print(f'  figure  : {best_avg["figure"]}')


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    topk = 5

    guided_folder = "../stable-diffusion/outputs/compare_guided/samples"
    unguided_folder = "../stable-diffusion/outputs/compare_unguided/samples"

    guided_output = "clip_neighbors_guided"
    unguided_output = "clip_neighbors_unguided"

    print("Loading CLIP...")
    model, preprocess = load_clip_model(device)

    print("Loading STL-10...")
    dataset_clip, dataset_vis = load_stl10_for_clip(preprocess)

    print("Computing STL-10 CLIP features...")
    dataset_feats, dataset_imgs, dataset_labels = compute_dataset_features(
        model, dataset_clip, dataset_vis, device
    )

    guided_results = process_folder(
        model, preprocess, dataset_feats, dataset_imgs, dataset_labels, device,
        guided_folder, guided_output, method_name="guided", topk=topk
    )

    unguided_results = process_folder(
        model, preprocess, dataset_feats, dataset_imgs, dataset_labels, device,
        unguided_folder, unguided_output, method_name="unguided", topk=topk
    )

    all_results = guided_results + unguided_results

    print_summary(all_results, "CLIP Dog-Only Retrieval Summary")
    print_best(all_results, "guided")
    print_best(all_results, "unguided")
