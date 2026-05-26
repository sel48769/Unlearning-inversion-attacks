import os
import sys
import torch

# Add repo root to Python path
ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import recovery as rs


def load_ft_model(ckpt_path, device="cuda"):
    """
    Load fine-tuned ResNet18 model.
    """

    final_dict = torch.load(ckpt_path, map_location=device)

    state_dict = final_dict["net_sd"]

    model, _ = rs.construct_model(
        "ResNet18",
        num_classes=10,
        num_channels=3
    )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model
