"""
nato_opt.kakeya
---------------

Kakeya Directional Penalty for gradient optimization.

.. note::
    **Not covered by the FSR paper.** This module implements a directional
    consistency penalty inspired by the Kakeya conjecture; it is part of the
    broader DSR (Directional–Spectral Regularization) research hypothesis
    described in ``DSR_Concept_Note.md``. The FSR paper's theorems
    (Sections 3–12) do not apply to this penalty.

This module penalizes rapid changes in gradient direction by computing the
cosine similarity between consecutive gradients. The penalty encourages
smoother optimization trajectories by discouraging erratic gradient direction
changes, which can lead to more stable training.

Mathematical Formulation:
    penalty = λ_k * Σ cos²(grad_t, grad_{t-1})

Where:
    - grad_t is the current gradient
    - grad_{t-1} is the previous gradient
    - λ_k is the penalty coefficient

References:
    - Kakeya conjecture and directional optimization theory
    - DSR_Concept_Note.md
"""

from typing import Dict, Any
import torch
import torch.nn as nn


def _safe_unit(x: torch.Tensor, eps: float = 1e-8):
    if not torch.isfinite(x).all():
        return None
    norm = torch.linalg.vector_norm(x)
    if torch.isfinite(norm):
        if norm <= eps:
            return None
        return x / norm
    # Overflow fallback for large finite tensors (e.g. float32 > 1e19)
    scale = x.abs().max()
    if scale == 0 or not torch.isfinite(scale):
        return None
    scaled = x / scale
    norm_scaled = torch.linalg.vector_norm(scaled)
    if norm_scaled == 0 or not torch.isfinite(norm_scaled):
        return None
    return scaled / norm_scaled


def kakeya_directional_penalty(
    model: nn.Module,
    state: Dict[nn.Parameter, Dict[str, Any]],
    lambda_k: float = 1e-4
) -> torch.Tensor:
    """
    Compute Kakeya directional penalty based on gradient direction consistency.

    This penalty function tracks gradient directions across training steps and
    penalizes parameters whose gradients maintain high cosine similarity with
    their previous gradients. This encourages exploration of diverse gradient
    directions during optimization.

    Args:
        model: PyTorch model whose parameters' gradients will be analyzed.
        state: A dictionary to store previous gradients for each parameter.
               This should be a persistent dict maintained across training steps.
               Structure: {parameter: {'prev_grad': Tensor}}
        lambda_k: Penalty coefficient (default: 1e-4). Higher values increase
                  the penalty strength.

    Returns:
        torch.Tensor: Scalar penalty value to be added to the loss function.
                      Returns 0.0 if no previous gradients are stored.

    Example:
        >>> import torch
        >>> from nato_opt import kakeya_directional_penalty
        >>>
        >>> model = torch.nn.Linear(10, 5)
        >>> optimizer = torch.optim.Adam(model.parameters())
        >>> kakeya_state = {}  # persistent state dict
        >>>
        >>> # Training loop
        >>> for inputs, targets in dataloader:
        ...     optimizer.zero_grad()
        ...     outputs = model(inputs)
        ...     loss = criterion(outputs, targets)
        ...     loss.backward()
        ...
        ...     # Compute Kakeya penalty (requires p.grad from backward)
        ...     k_penalty = kakeya_directional_penalty(model, kakeya_state)
        ...     optimizer.step()

    Note:
        - Gradients must exist on ``param.grad`` (call ``.backward()`` before
          calling this function). When ``param.grad`` is ``None``, the parameter
          is skipped and 0 penalty is returned if no gradients are available.
        - On the first call for each parameter (no previous gradient stored),
          0 penalty is contributed and the current gradient is stored.
        - The state dict is modified in-place to store detached copies of the
          current gradients.
    """
    # Infer device and accumulator dtype from parameters with valid gradients
    device = None
    penalty_dtype = torch.float32
    for p in model.parameters():
        if p.grad is not None and not p.grad.is_sparse and p.grad.numel() > 0:
            if device is None:
                device = p.grad.device
            if p.grad.dtype in (torch.float64, torch.complex128):
                penalty_dtype = torch.float64

    if device is None:
        return torch.tensor(0.0, dtype=torch.float32)

    penalty = torch.tensor(0.0, dtype=penalty_dtype, device=device)

    for p in model.parameters():
        if p.grad is None or p.grad.is_sparse:
            continue

        grad = p.grad.reshape(-1)
        if grad.numel() == 0:
            continue

        # Initialize state for this parameter if not exists
        if p not in state:
            state[p] = {}

        prev_grad = state[p].get('prev_grad')
        if prev_grad is None or prev_grad.shape != grad.shape:
            state[p]['prev_grad'] = grad.detach().clone()
            continue

        if prev_grad.device != grad.device or prev_grad.dtype != grad.dtype:
            prev_grad = prev_grad.to(device=grad.device, dtype=grad.dtype)

        # Upcast reduced precision dtypes to avoid norm/dot overflow & underflow
        if grad.dtype in (torch.float16, torch.bfloat16):
            g_cur = grad.float()
            g_prev = prev_grad.float()
        else:
            g_cur = grad
            g_prev = prev_grad

        # Compute cosine similarity between current and previous gradient.
        # Normalize first to avoid division-by-zero bias when ||g|| * ||prev_g||
        # is small (e.g. <= 1e-8) and overflow/underflow when large.
        unit_cur = _safe_unit(g_cur)
        unit_prev = _safe_unit(g_prev)
        if unit_cur is not None and unit_prev is not None:
            if g_cur.is_complex():
                cos_sq = torch.abs(torch.vdot(unit_prev, unit_cur)) ** 2
            else:
                cos_sim = torch.dot(unit_cur, unit_prev)
                cos_sq = cos_sim ** 2
            penalty = penalty + cos_sq.to(device=device, dtype=penalty_dtype)

        # Update stored gradient for next iteration
        state[p]['prev_grad'] = grad.detach().clone()

    return lambda_k * penalty
