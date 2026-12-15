from typing import Union

import torch
import torch.nn.functional as F


def cross_correlation(
    reference: torch.Tensor,
    template: torch.Tensor,
    stride: Union[tuple, int] = 1,
    normalize: bool = True,
    center: bool = True,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute sliding cross-correlation without materializing reference patches.

    Args:
        reference: Tensor with shape (N, C_in, H_ref, W_ref).
        template: Tensor with shape (C_out, C_in, H_t, W_t).
        stride: Sliding-window stride.
        normalize: Divide each input-channel score by both patch standard deviations.
        center: Subtract patch/template means before correlation.
        batch_size: Number of reference matrices processed at once.

    Returns:
        Tensor with shape (N, C_out, H_out, W_out).
    """
    if not (reference.dim() == template.dim() == 4):
        raise ValueError("Reference and template must have 4 dimensions.")
    if reference.shape[1] != template.shape[1]:
        raise ValueError("Reference and template must have the same number of channels.")
    if (
        reference.shape[2] < template.shape[2]
        or reference.shape[3] < template.shape[3]
    ):
        raise ValueError(
            "Reference matrix must be larger than template matrix (H_ref>=H_t & W_ref>=W_t)."
        )
    if batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")

    if isinstance(stride, int):
        stride_h = stride_w = stride
    elif isinstance(stride, tuple) and len(stride) == 2:
        stride_h, stride_w = stride
    else:
        raise ValueError("Stride must be an integer or a 2 dimensional tuple.")
    if stride_h <= 0 or stride_w <= 0:
        raise ValueError("Stride values must be positive.")

    template_h, template_w = template.shape[-2:]
    channels = reference.shape[1]
    kernel_elements = template_h * template_w
    conv_stride = (stride_h, stride_w)
    ones = reference.new_ones((channels, 1, template_h, template_w))
    template_sum = template.sum(dim=(-1, -2))
    template_std = template.std(dim=(-1, -2)) if normalize else None
    outputs = []

    for start in range(0, reference.shape[0], batch_size):
        x = reference[start:start + batch_size]
        if not (normalize or center):
            outputs.append(F.conv2d(x, template, stride=conv_stride))
            continue

        # Local moments avoid materializing every overlapping reference patch.
        local_sum = F.conv2d(x, ones, stride=conv_stride, groups=channels)

        if normalize:
            local_sum_sq = F.conv2d(x.square(), ones, stride=conv_stride, groups=channels)
            local_var = (
                local_sum_sq - local_sum.square() / kernel_elements
            ).clamp_min(0) / (kernel_elements - 1)
            local_std = local_var.sqrt()
            matching = x.new_zeros(
                (x.shape[0], template.shape[0], local_sum.shape[-2], local_sum.shape[-1])
            )

            for channel in range(channels):
                channel_match = F.conv2d(
                    x[:, channel:channel + 1],
                    template[:, channel:channel + 1],
                    stride=conv_stride,
                )
                if center:
                    channel_match = channel_match - (
                        local_sum[:, channel:channel + 1]
                        * template_sum[None, :, channel, None, None]
                        / kernel_elements
                    )
                channel_match = channel_match / (
                    local_std[:, channel:channel + 1]
                    * template_std[None, :, channel, None, None]
                )
                matching = matching + channel_match
        else:
            matching = F.conv2d(x, template, stride=conv_stride)
            if center:
                matching = matching - torch.einsum(
                    "nchw,oc->nohw", local_sum, template_sum
                ) / kernel_elements

        outputs.append(matching)

    return torch.cat(outputs, dim=0)

class PearsonConv2d(torch.nn.Module):
	def __init__(self, weight: torch.Tensor, stride = 1, padding = 0, eps = 1e-8):
		super().__init__()
		self.stride = stride
		self.padding = padding
		self.eps = eps
		k_h, k_w = weight.shape[-2:]
		self.window_elements = k_h * k_w
		w = weight.detach().clone()
		# L2-normalization
		w = w - w.mean((1, 2, 3), True)
		w_norm = w.norm(2, (1, 2, 3), True).clamp_min_(eps)
		self.register_buffer("weight", w / w_norm)
		self.register_buffer("ones_kernel", torch.ones_like(weight))
	def forward(self, x: torch.Tensor):
		dot = F.conv2d(x, self.weight, None, self.stride, self.padding)
		win_sum = F.conv2d(x, self.ones_kernel, None, self.stride, self.padding)
		win_sum_sq = F.conv2d(x ** 2, self.ones_kernel, None, self.stride, self.padding)
		return dot / torch.sqrt((win_sum_sq - (win_sum ** 2) / self.window_elements).clamp_min(0)).clamp_min(self.eps)