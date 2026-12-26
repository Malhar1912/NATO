import torch
from torch.optim import Optimizer
from typing import Callable, Optional


class NATOOptimizer(Optimizer):
    """
    NATO Optimizer (Noise-Augmented Tethered Optimization)

    .. note::
        This optimizer is experimental and is **not** covered by the FSR paper's
        theoretical guarantees. See ``DSR_Concept_Note.md`` for its conceptual
        motivation. For the paper-backed components, use
        ``fourier_spectral_penalty`` and ``low_pass_filter_gradients``.

    Parameters
    ----------
    params : iterable
        Parameters to optimize.
    lr : float
        Base learning rate.
    beta1, beta2 : float
        Exponential decay rates for moment estimates.
    epsilon : float
        Numerical stability term.
    gamma : float
        Tether coefficient (encourages small changes relative to previous param).
    tether_interval : int
        Number of steps between tether checkpoint updates. The ``prev``
        parameter snapshot is only refreshed every ``tether_interval`` steps,
        so the tether term penalizes drift from a real earlier checkpoint
        rather than just the previous step's update.
    lr_decay : float
        Multiplicative LR decay factor.
    decay_step : int
        Number of epochs between decay steps.
    """

    @staticmethod
    def _validate_group(group: dict) -> None:
        lr = group["lr"]
        if not (lr >= 0.0):
            raise ValueError(f"Invalid learning rate: {lr}. Must be non-negative.")
        beta1 = group.get("beta1", 0.9)
        if not (0.0 <= beta1 < 1.0):
            raise ValueError(f"Invalid beta1 parameter: {beta1}. Must be in [0, 1).")
        beta2 = group.get("beta2", 0.999)
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"Invalid beta2 parameter: {beta2}. Must be in [0, 1).")
        epsilon = group.get("epsilon", 1e-8)
        if not (epsilon >= 0.0):
            raise ValueError(f"Invalid epsilon value: {epsilon}. Must be non-negative.")
        gamma = group.get("gamma", 0.01)
        if not (gamma >= 0.0):
            raise ValueError(f"Invalid gamma value: {gamma}. Must be non-negative.")
        tether_interval = group.get("tether_interval", 100)
        if (
            not isinstance(tether_interval, int)
            or isinstance(tether_interval, bool)
            or tether_interval < 1
        ):
            raise ValueError(
                f"Invalid tether_interval: {tether_interval}. Must be a positive integer."
            )
        lr_decay = group.get("lr_decay", 1.0)
        if not (lr_decay >= 0.0):
            raise ValueError(f"Invalid lr_decay: {lr_decay}. Must be non-negative.")
        decay_step = group.get("decay_step", 0)
        if (
            not isinstance(decay_step, int)
            or isinstance(decay_step, bool)
            or decay_step < 0
        ):
            raise ValueError(
                f"Invalid decay_step: {decay_step}. Must be a non-negative integer."
            )

    def __init__(self, params, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999,
                 epsilon: float = 1e-8, gamma: float = 0.01, tether_interval: int = 100,
                 lr_decay: float = 0.95, decay_step: int = 2):
        defaults = dict(lr=lr, beta1=beta1, beta2=beta2,
                        epsilon=epsilon, gamma=gamma,
                        tether_interval=tether_interval,
                        lr_decay=lr_decay, decay_step=decay_step)
        super().__init__(params, defaults)
        for group in self.param_groups:
            self._validate_group(group)
            group.setdefault("initial_lr", group["lr"])

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        self._validate_group(group)
        group.setdefault("initial_lr", group["lr"])

    def load_state_dict(self, state_dict: dict) -> None:
        # Preserve float32 moment estimates (m, v) for float16 parameters;
        # Optimizer.load_state_dict casts floating state tensors to param.dtype.
        groups = self.param_groups
        saved_groups = state_dict.get("param_groups", [])
        fp32_moments = {}
        if len(groups) == len(saved_groups):
            saved_state = state_dict.get("state", {})
            for group, saved_group in zip(groups, saved_groups):
                if len(group["params"]) != len(saved_group.get("params", [])):
                    continue
                for p, sid in zip(group["params"], saved_group["params"]):
                    if p.dtype == torch.float16 and sid in saved_state:
                        entry = saved_state[sid]
                        if isinstance(entry.get("m"), torch.Tensor) and isinstance(entry.get("v"), torch.Tensor):
                            fp32_moments[p] = (
                                entry["m"].to(device=p.device, dtype=torch.float32).clone(),
                                entry["v"].to(device=p.device, dtype=torch.float32).clone(),
                            )

        super().load_state_dict(state_dict)

        for p, (m, v) in fp32_moments.items():
            if p in self.state:
                self.state[p]["m"] = m
                self.state[p]["v"] = v

    @torch.no_grad()
    def step(self, epoch: Optional[int] = None, closure: Optional[Callable] = None):
        """
        Perform a single optimization step.

        Parameters
        ----------
        epoch : Optional[int]
            If provided, used to compute epoch-wise LR decay. For compatibility
            with the standard PyTorch ``Optimizer.step(closure)`` signature, a
            callable passed as the first positional argument is treated as
            ``closure``.
        closure : Optional[Callable]
            A closure that re-evaluates the model and returns the loss.
        """
        if callable(epoch):
            if closure is not None:
                raise ValueError("Cannot pass both a callable epoch and a closure.")
            closure = epoch
            epoch = None

        if epoch is not None and epoch < 0:
            raise ValueError(f"Invalid epoch: {epoch}. Must be non-negative.")

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            self._validate_group(group)
            decay_step = group.get("decay_step", 0)
            if epoch is not None and decay_step > 0:
                initial_lr = group.get("initial_lr", group["lr"])
                lr = initial_lr * (group.get("lr_decay", 1.0) ** (epoch // decay_step))
            else:
                lr = group["lr"]

            beta1 = group.get("beta1", 0.9)
            beta2 = group.get("beta2", 0.999)
            eps = group.get("epsilon", 1e-8)
            gamma = group.get("gamma", 0.01)
            tether_interval = group.get("tether_interval", 100)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("NATOOptimizer does not support sparse gradients.")
                state = self.state.setdefault(p, {})

                if "m" not in state:
                    if p.dtype == torch.float16:
                        m_dtype = torch.float32
                        v_dtype = torch.float32
                    else:
                        m_dtype = p.dtype
                        v_dtype = p.real.dtype if p.is_complex() else p.dtype
                    state["m"] = torch.zeros(p.shape, dtype=m_dtype, device=p.device)
                    state["v"] = torch.zeros(p.shape, dtype=v_dtype, device=p.device)
                    state["prev"] = p.clone(memory_format=torch.preserve_format)
                    state["step"] = 0

                # Increment step counter (1-indexed for bias correction)
                state["step"] = state.get("step", 0) + 1
                t = state["step"]

                m = state["m"]
                v = state["v"]
                prev = state["prev"]

                if p.dtype == torch.float16:
                    # Guard against fp16 underflow/overflow in moment estimates and update scaling
                    if m.dtype != torch.float32:
                        m = m.float()
                        state["m"] = m
                    if v.dtype != torch.float32:
                        v = v.float()
                        state["v"] = v
                    grad_step = grad.float()
                else:
                    grad_step = grad

                # update biased first and second moment estimates
                m.mul_(beta1).add_(grad_step, alpha=(1 - beta1))
                if p.is_complex():
                    v.mul_(beta2).add_(grad_step.real.square() + grad_step.imag.square(), alpha=(1 - beta2))
                else:
                    v.mul_(beta2).addcmul_(grad_step, grad_step, value=(1 - beta2))

                # Proper bias correction (Adam-style): divide by (1 - beta^t)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)

                update = lr * m_hat / (torch.sqrt(v_hat) + eps)

                # tether term encourages small steps relative to previous params
                if gamma != 0.0:
                    if p.dtype == torch.float16:
                        update = update + gamma * (p.float() - prev.float())
                    else:
                        update = update + gamma * (p - prev)

                if p.dtype == torch.float16:
                    p.sub_(update.to(p.dtype))
                else:
                    p.sub_(update)

                # Only update the tether checkpoint every tether_interval steps
                # so the tether term is actually nonzero and meaningful
                if t % tether_interval == 0:
                    state["prev"].copy_(p)

        return loss
