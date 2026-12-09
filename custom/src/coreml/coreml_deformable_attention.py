import torch


def coreml_deformable_attention(self, query, refer_bbox, value, value_shapes, value_mask=None):
    """Process feature levels separately to keep all tensors at rank five or less."""
    bs, len_q = query.shape[:2]
    value = self.value_proj(value)
    if value_mask is not None:
        value = value.masked_fill(value_mask[..., None], 0.0)
    channels = self.d_model // self.n_heads
    values = value.split([h * w for h, w in value_shapes], dim=1)
    offsets = self.sampling_offsets(query).view(bs, len_q, self.n_heads, self.n_levels * self.n_points, 2)
    weights = self.attention_weights(query).view(bs, len_q, self.n_heads, self.n_levels * self.n_points)
    weights = weights.softmax(-1).transpose(1, 2).reshape(bs * self.n_heads, 1, len_q, -1)
    samples = []
    for level, (h, w) in enumerate(value_shapes):
        start, end = level * self.n_points, (level + 1) * self.n_points
        offset = offsets[:, :, :, start:end, :]
        ref = refer_bbox[:, :, min(level, refer_bbox.shape[2] - 1), :][:, :, None, None, :]
        if refer_bbox.shape[-1] == 4:
            locations = ref[..., :2] + offset / self.n_points * ref[..., 2:] * 0.5
        else:
            normalizer = query.new_tensor([w, h])
            locations = ref + offset / normalizer
        grid = (2 * locations - 1).transpose(1, 2).reshape(bs * self.n_heads, len_q, self.n_points, 2)
        feature = values[level].view(bs, h * w, self.n_heads, channels)
        feature = feature.flatten(2).transpose(1, 2).reshape(bs * self.n_heads, channels, h, w)
        samples.append(torch.nn.functional.grid_sample(feature, grid, align_corners=False))
    output = (torch.cat(samples, dim=-1) * weights).sum(-1)
    output = output.view(bs, self.d_model, len_q).transpose(1, 2).contiguous()
    return self.output_proj(output)
