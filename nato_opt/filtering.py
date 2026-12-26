"""
nato_opt.filtering
------------------

Generalized N-D FFT gradient filtering utilities.

Implements low-pass gradient filtering per §9 and §12.2 of the FSR paper:
  - Works on any tensor dimensionality >= 2 (skips 1-D biases by default)
  - Uses fftshift/ifftshift so that the centered mask correctly selects
    low frequencies (near-DC), matching the paper's convention (§2.1, §12.2)
  - Ensures FFT runs on the gradient tensor's device (so CUDA path used when available)

References:
  - Theorem 9.1 (Non-expansiveness of frequency-domain gradient filtering)
  - §12.2 (Implementation Notes — centered frequency layout)
"""

from typing import Optional
import torch
import warnings


def _center_slices(shape: torch.Size, tau_ratio: float):
    """
    Build a tuple of slice objects selecting a centered hyperrectangle in ``shape``.

    This is intended to be applied to an fftshift-ed FFT output, where DC
    is at index ``dim // 2`` along each axis. Each slice retains
    ``min(dim, 2 * k + 1)`` elements symmetrically around DC, where
    ``k = int(dim * tau_ratio) // 2``, preserving conjugate (Hermitian)
    symmetry for real-valued tensors.

    Args:
        shape: shape of the (shifted) FFT tensor
        tau_ratio: ratio ρ(τ) of frequencies to keep per dimension (0 < τ_ratio <= 1.0).
                   Corresponds to τ/max_freq in the paper's notation.
    """
    slices = []
    for dim in shape:
        if dim == 0:
            slices.append(slice(0, 0))
            continue
        center = dim // 2
        k = int(dim * tau_ratio) // 2
        start = max(0, center - k)
        end = min(dim, center + k + 1)
        slices.append(slice(start, end))
    return tuple(slices)


def low_pass_filter_gradients(
    model: torch.nn.Module,
    tau_ratio: float = 0.5,
    skip_bias: bool = True,
    in_place: bool = True,
    cutoff_ratio: Optional[float] = None,
) -> None:
    """
    Apply an N-dimensional centered low-pass filter to the gradients of ``model``'s parameters.

    This function:
      - computes an N-D FFT of each parameter gradient tensor (on the tensor's device),
      - applies fftshift so that DC is centered,
      - zeroes out high-frequency components outside a centered hyper-rectangle defined by
        ``tau_ratio`` (the paper's ρ(τ)),
      - applies ifftshift and inverse FFTs back, writing the real part into param.grad.

    Per Theorem 9.1, this operation is non-expansive (||filtered_grad|| <= ||grad||).

    Args:
        model: torch.nn.Module
        tau_ratio: ratio ρ(τ) of frequencies to keep in each dimension (0 < tau_ratio <= 1.0).
                   Lower values = more aggressive filtering. Corresponds to the paper's τ/max_freq.
        skip_bias: whether to skip 1-D parameters (biases)
        in_place: whether to replace param.grad in-place (True recommended)
        cutoff_ratio: **Deprecated.** Use ``tau_ratio`` instead. If provided,
                      overrides ``tau_ratio`` with a deprecation warning.
    """
    if cutoff_ratio is not None:
        warnings.warn(
            "cutoff_ratio is deprecated, use tau_ratio instead. "
            "cutoff_ratio will be removed in a future version.",
            DeprecationWarning,
            stacklevel=2,
        )
        tau_ratio = cutoff_ratio

    if not (0.0 < tau_ratio <= 1.0):
        raise ValueError(f"tau_ratio must be in (0, 1], got {tau_ratio}")

    for name, param in model.named_parameters():
        if param.grad is None:
            continue

        grad = param.grad
        if grad.is_sparse or grad.numel() == 0 or grad.dim() == 0:
            continue
        if skip_bias and grad.dim() < 2:
            continue

        orig_dtype = grad.dtype
        orig_is_complex = grad.is_complex()
        work_grad = grad.float() if orig_dtype in (torch.float16, torch.bfloat16) else grad

        # Compute FFTn on the same device (torch.fft supports CUDA),
        # then shift so DC is at the center of the array (§12.2).
        grad_fft_shifted = torch.fft.fftshift(torch.fft.fftn(work_grad))

        slices = _center_slices(grad_fft_shifted.shape, tau_ratio)

        # Keep only low-frequency components inside the centered hyperrectangle
        filtered_fft = torch.zeros_like(grad_fft_shifted)
        filtered_fft[slices] = grad_fft_shifted[slices]

        # Unshift back to standard FFT layout, then inverse FFT
        grad_filtered = torch.fft.ifftn(torch.fft.ifftshift(filtered_fft))
        if not orig_is_complex:
            grad_filtered = grad_filtered.real
        if grad_filtered.dtype != orig_dtype:
            grad_filtered = grad_filtered.to(dtype=orig_dtype)

        if in_place:
            with torch.no_grad():
                param.grad.copy_(grad_filtered)
        else:
            param.grad = grad_filtered
