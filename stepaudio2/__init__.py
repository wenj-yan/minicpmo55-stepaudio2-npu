try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
#!/usr/bin/env python
# -*- coding: utf-8 -*-

from .token2wav import Token2wav

all = [
    "Token2wav",
]