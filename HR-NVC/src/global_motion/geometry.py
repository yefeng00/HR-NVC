import torch


def params_to_matrix(params, motion_model):
    if motion_model != "affine":
        raise ValueError(f"unknown motion_model: {motion_model}")
    B = params.shape[0]
    dtype, device = params.dtype, params.device
    theta = torch.zeros(B, 2, 3, dtype=dtype, device=device)
    theta[:, 0, 0] = 1.0 + params[:, 0]
    theta[:, 0, 1] = params[:, 1]
    theta[:, 1, 0] = params[:, 2]
    theta[:, 1, 1] = 1.0 + params[:, 3]
    theta[:, 0, 2] = params[:, 4]
    theta[:, 1, 2] = params[:, 5]
    return theta


def pixel_meshgrid(batch, height, width, dtype, device):
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=device),
        torch.arange(width, dtype=dtype, device=device),
        indexing="ij",
    )
    grid = torch.stack((xs, ys), dim=0).unsqueeze(0).expand(batch, -1, -1, -1)
    return grid


def affine_flow_field(theta, height, width):
    B = theta.shape[0]
    dtype, device = theta.dtype, theta.device
    grid = pixel_meshgrid(B, height, width, dtype, device)
    cx = (width - 1.0) / 2.0
    cy = (height - 1.0) / 2.0
    xs, ys = grid[:, 0] - cx, grid[:, 1] - cy
    sx = (
        theta[:, 0, 0].view(B, 1, 1) * xs
        + theta[:, 0, 1].view(B, 1, 1) * ys
        + theta[:, 0, 2].view(B, 1, 1)
        + cx
    )
    sy = (
        theta[:, 1, 0].view(B, 1, 1) * xs
        + theta[:, 1, 1].view(B, 1, 1) * ys
        + theta[:, 1, 2].view(B, 1, 1)
        + cy
    )
    return torch.stack((sx - grid[:, 0], sy - grid[:, 1]), dim=1)


def scale_theta_translation(theta, factor):
    out = theta.clone()
    out[:, :, 2] = out[:, :, 2] * factor
    return out
