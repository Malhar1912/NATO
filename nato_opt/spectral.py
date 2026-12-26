"""
nato_opt.spectral
------------------

Fourier Spectral Penalty utilities.

Implements:
  - Full-spectrum penalty (P_FSP^full, Prop 3.2: equivalent to ℓ₂ weight decay)
  - Selective high-frequency penalty (P_HF, Definition 3.2) with configurable τ cutoff
  - Hypercube (ℓ∞) and radial (ℓ₂) frequency masks (§3.4)
  - Configurable to apply penalty only to conv kernels and/or linear weights
  - GPU-aware (uses torch.fft on the same device as the parameters)
  - Optional whitelist/blacklist of module names

References:
  - Definition 3.2 (Selective High-Frequency Penalty)
  - Proposition 3.2 (Full-spectrum = Frobenius norm)
  - §3.4 (Hypercube vs. Radial Frequency Sets)
  - §12.2 (Implementation Notes — unshifted layout with wraparound)
"""

import math
from typing import Optional, Iterable, Dict, Tuple
import torch
import torch.nn as nn


def _get_module_map(model: nn.Module) -> dict:
    """
    Build a mapping from module name -> module object for lookup.
    """
    return dict(model.named_modules())


def _is_conv_module(module: nn.Module) -> bool:
    """
    Return True if module is a ConvNd (1D/2D/3D)
    """
    # All Conv modules in torch inherit from _ConvNd
    from torch.nn.modules.conv import _ConvNd  # local import for safety
    return isinstance(module, _ConvNd)


def _is_linear_module(module: nn.Module) -> bool:
    return isinstance(module, nn.Linear)


# ---- Mask cache to avoid rebuilding on every forward pass ----
_mask_cache: Dict[Tuple, torch.Tensor] = {}


def _build_hf_mask(
    shape: torch.Size,
    tau: float,
    mask_mode: str,
    device: torch.device,
) -> torch.Tensor:
    """
    Build a boolean high-frequency mask for a tensor of the given shape.

    The mask is built against the *unshifted* FFT layout (as returned by
    torch.fft.fftn), with proper wraparound indexing so that 'low frequency'
    means near-DC — matching the paper's convention (§2.1, §12.2).

    In unshifted layout, for an axis of length d:
      - DC is at index 0
      - Low positive frequencies: indices 1, 2, ..., tau
      - Low negative frequencies (wraparound): indices d-tau, d-tau+1, ..., d-1

    Args:
        shape: shape of the weight tensor (and its FFT output)
        tau: frequency cutoff (non-negative). Frequencies with
             |f_i| <= tau (hypercube) or ||f||₂ <= tau (radial) are low-freq.
        mask_mode: 'hypercube' (ℓ∞ cutoff, Definition 2.2) or 'radial' (ℓ₂ cutoff, §3.4)
        device: device to place the mask on

    Returns:
        Boolean tensor of shape `shape` where True = high-frequency bin.
    """
    if math.isnan(tau) or tau < 0:
        raise ValueError(f"tau must be non-negative, got {tau}")
    if mask_mode not in ("hypercube", "radial"):
        raise ValueError(f"mask_mode must be 'hypercube' or 'radial', got '{mask_mode}'")

    device = torch.device(device)
    cache_key = (tuple(shape), float(tau), mask_mode, device)
    if cache_key in _mask_cache:
        return _mask_cache[cache_key]

    if mask_mode == "hypercube":
        # Build per-axis low-frequency masks and AND them together
        # For each axis dim d: low-freq indices are {0,1,...,floor(tau)} ∪ {d-floor(tau),...,d-1}
        mask_low = torch.ones(shape, dtype=torch.bool, device=device)
        for axis, d in enumerate(shape):
            # Centered frequency for each index: f_centered = i if i <= d//2 else i - d
            # |f_centered| <= tau means: i <= tau  OR  i >= d - tau
            idx = torch.arange(d, device=device)
            f_centered = torch.where(idx <= d // 2, idx, idx - d)
            axis_low = torch.abs(f_centered) <= tau

            # Reshape for broadcasting: (1,...,1, d, 1,...,1)
            view_shape = [1] * len(shape)
            view_shape[axis] = d
            axis_low = axis_low.view(view_shape)

            mask_low = mask_low & axis_low

    elif mask_mode == "radial":
        # Build coordinate grids for each axis, compute ℓ₂ distance from DC
        r_squared = torch.zeros(shape, dtype=torch.float32, device=device)
        for axis, d in enumerate(shape):
            idx = torch.arange(d, device=device, dtype=torch.float32)
            f_centered = torch.where(idx <= d // 2, idx, idx - d).float()
            view_shape = [1] * len(shape)
            view_shape[axis] = d
            r_squared = r_squared + f_centered.view(view_shape) ** 2

        tau_f = float(tau)
        mask_low = r_squared <= (tau_f * tau_f)

    mask_hf = ~mask_low
    _mask_cache[cache_key] = mask_hf
    return mask_hf


def fourier_spectral_penalty(
    model: nn.Module,
    lambda_fsp: float = 1e-6,
    tau: Optional[float] = None,
    mask_mode: str = "hypercube",
    include_conv: bool = True,
    include_linear: bool = True,
    module_whitelist: Optional[Iterable[str]] = None,
    module_blacklist: Optional[Iterable[str]] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Compute a Fourier Spectral Penalty on model weights.

    When ``tau`` is None (default), computes the full-spectrum penalty
    P_FSP^full(W) = ||Ŵ||² = ||W||_F²  (Proposition 3.2), which is equivalent
    to standard ℓ₂ / weight-decay regularization.

    When ``tau`` is set, computes the selective high-frequency penalty
    P_HF(W; τ) = Σ_{f ∉ F_low(τ)} |Ŵ(f)|²  (Definition 3.2), which penalizes
    only high-frequency energy — the core contribution of the FSR framework.

    The penalty stays in the autograd graph so that gradients flow back
    to the model weights (∇P reaches the parameters).

    Args:
        model: torch.nn.Module
        lambda_fsp: scaling factor applied to the penalty (float)
        tau: frequency cutoff. None = full-spectrum (ℓ₂ weight decay).
             Float >= 0 = selective HF penalty with this cutoff.
             See §12.3 for guidance on choosing τ.
        mask_mode: 'hypercube' (ℓ∞ cutoff, Def 2.2) or 'radial' (ℓ₂ cutoff, §3.4).
             Only used when tau is not None.
        include_conv: if True, include convolutional kernels (ConvNd)
        include_linear: if True, include linear weights
        module_whitelist: iterable of module names to restrict to (optional)
        module_blacklist: iterable of module names to exclude (optional)
        device: torch.device to accumulate penalty on (optional). If None, inferred.

    Returns:
        torch.Tensor: scalar penalty ready to be added to the loss (on ``device``).
                      Retains grad_fn so autograd can differentiate through it.
    """
    if tau is not None:
        if math.isnan(tau) or tau < 0:
            raise ValueError(f"tau must be non-negative, got {tau}")
        if mask_mode not in ("hypercube", "radial"):
            raise ValueError(f"mask_mode must be 'hypercube' or 'radial', got '{mask_mode}'")

    if device is None:
        # infer device from first trainable parameter
        for _, p in model.named_parameters():
            if p.requires_grad:
                device = p.device
                break
        if device is None:
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    whitelist = set(module_whitelist) if module_whitelist is not None else None
    blacklist = set(module_blacklist) if module_blacklist is not None else None

    module_map = _get_module_map(model)

    penalty = torch.tensor(0.0, dtype=torch.float32, device=device)

    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # identify parent module for this parameter
        # e.g. pname "features.conv1.weight" -> module_name "features.conv1"
        if "." in pname:
            module_name = pname.rsplit(".", 1)[0]
        else:
            module_name = ""  # top-level parameter with no named module

        module = module_map.get(module_name, None)

        # Module name filters
        if whitelist is not None and module_name not in whitelist:
            continue
        if blacklist is not None and module_name in blacklist:
            continue

        # Select by module type and param name ("weight")
        is_weight = pname.endswith("weight")
        if not is_weight:
            # skip biases by default; you could add an option to include 1D params
            continue

        applies = False
        if module is not None and (_is_conv_module(module) or _is_linear_module(module)):
            if include_conv and _is_conv_module(module):
                applies = True
            if include_linear and _is_linear_module(module):
                applies = True
        elif module is None or module_name == "":
            # Top-level parameter on a non-Conv/non-Linear root module (or missing module).
            # Heuristic: apply if tensor is 2D and include_linear is True.
            if include_linear and p.dim() == 2:
                applies = True

        if not applies or p.numel() == 0:
            continue

        # Use p directly (NOT p.detach()) so the FFT stays in the autograd
        # graph and gradients flow back to the weights.
        w = p if p.device == device else p.to(device)
        if w.dtype in (torch.float16, torch.bfloat16):
            w = w.float()

        # Do N-D FFT on weight using unitary normalization (Definition 2.1)
        # so that Parseval's identity holds: ||Ŵ||² = ||W||_F²
        w_fft = torch.fft.fftn(w, norm="ortho")

        if tau is not None:
            # Selective high-frequency penalty (Definition 3.2)
            mask_hf = _build_hf_mask(w.shape, tau, mask_mode, device)
            penalty = penalty + torch.sum(torch.abs(w_fft[mask_hf]) ** 2)
        else:
            # Full-spectrum penalty (Prop 3.2: equivalent to ||W||_F²)
            penalty = penalty + torch.sum(torch.abs(w_fft) ** 2)

    return (lambda_fsp * penalty).to(device)
