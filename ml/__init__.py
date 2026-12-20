"""AeroTwin machine learning package.

Windows + conda only: numpy (MKL) and PyTorch each load their own OpenMP library, which can abort a run
with "OMP: Error #15". Setting KMP_DUPLICATE_LIB_OK=TRUE before torch is imported is Intel's documented
workaround. Because every script runs as `python -m ml.<name>`, this file executes first.
It does nothing on Linux or Mac, and it never overrides a value you set yourself.
"""
import os
import sys

if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")