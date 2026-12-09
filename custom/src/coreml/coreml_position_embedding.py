import torch


def coreml_position_embedding(w, h, embed_dim=256, temperature=10000.0):
    """Use explicit float casts and broadcast products for Core ML conversion."""
    assert embed_dim % 4 == 0
    grid_w, grid_h = torch.meshgrid(torch.arange(w), torch.arange(h), indexing="ij")
    pos_dim = embed_dim // 4
    omega = 1.0 / (temperature ** (torch.arange(pos_dim, dtype=torch.float32) / pos_dim))
    out_w = grid_w.flatten().float()[:, None] * omega[None]
    out_h = grid_h.flatten().float()[:, None] * omega[None]
    return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], 1)[None]
