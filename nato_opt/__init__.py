# Paper-backed components (FSR framework, Sections 3–12)
from .spectral import fourier_spectral_penalty
from .filtering import low_pass_filter_gradients
from .utils import adjust_learning_rate

# Experimental components (not covered by FSR paper — see DSR_Concept_Note.md)
from .optimizer import NATOOptimizer
from .kakeya import kakeya_directional_penalty

__all__ = [
    # FSR paper
    "fourier_spectral_penalty",
    "low_pass_filter_gradients",
    "adjust_learning_rate",
    # Experimental / DSR
    "NATOOptimizer",
    "kakeya_directional_penalty",
]
