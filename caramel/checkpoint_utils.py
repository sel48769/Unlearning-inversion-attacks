import torch


def load_checkpoint(path, device="cuda"):
    ckpt = torch.load(path, map_location=device)

    if isinstance(ckpt, dict):
        for key in ["state_dict", "model", "net", "model_state_dict"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]

    return ckpt


def unwrap_state_dict(theta):
    """
    Some checkpoints are nested like:
        {"model": {"layer.weight": tensor}}
    or:
        {"net": {"layer.weight": tensor}}

    This tries to find the actual parameter dictionary.
    """
    if not isinstance(theta, dict):
        return theta

    tensor_items = {
        k: v for k, v in theta.items()
        if torch.is_tensor(v)
    }

    if len(tensor_items) > 0:
        return theta

    for key, value in theta.items():
        if isinstance(value, dict):
            inner_tensor_items = {
                k: v for k, v in value.items()
                if torch.is_tensor(v)
            }

            if len(inner_tensor_items) > 0:
                print(f"Using nested state_dict under key: {key}")
                return value

    return theta


def compute_delta_obs(theta_ft, theta_unlearn):
    theta_ft = unwrap_state_dict(theta_ft)
    theta_unlearn = unwrap_state_dict(theta_unlearn)

    delta_obs = {}

    for name, ft_param in theta_ft.items():
        if name not in theta_unlearn:
            continue

        un_param = theta_unlearn[name]

        if not torch.is_tensor(ft_param):
            continue

        if not torch.is_tensor(un_param):
            continue

        if ft_param.shape != un_param.shape:
            continue

        if not torch.is_floating_point(ft_param):
            continue

        delta_obs[name] = ft_param.detach().cpu() - un_param.detach().cpu()

    return delta_obs


def save_delta_obs(delta_obs, output_path):
    torch.save(delta_obs, output_path)
    print(f"Saved delta_obs to {output_path}")
