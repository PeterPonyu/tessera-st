"""Tessera-ST — boundary-aware, multi-scale spatial-domain detection.

A tissue is a tessellation; domains are tiles, boundaries are first-class. Tessera
learns *where to stop smoothing* instead of smoothing the spatial graph uniformly.
"""

from tessera_st.config import AblationConfig, ModelConfig, TrainConfig

__version__ = "2026.12.5.post2"
__all__ = ["AblationConfig", "ModelConfig", "TrainConfig"]
