"""NOVA-LM: a compact Korean conversational language model."""

import os

# Reduce CUDA memory fragmentation during large-model training without
# affecting numerical precision or model quality.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

__version__ = "0.1.0"
__all__ = ["__version__"]
