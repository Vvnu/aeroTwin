"""pytest setup, loaded before any test file.

Windows + conda: numpy (Intel MKL) and PyTorch each ship their own OpenMP library (libiomp5md.dll).
When both are loaded, the first threaded numpy call can abort the whole test run with
"OMP: Error #15" or "Fatal Python error: Aborted" (seen in tests/test_compare.py).
Intel's documented workaround is KMP_DUPLICATE_LIB_OK=TRUE, set BEFORE torch is imported.
Only Windows is touched; on Linux and Mac this file does nothing.
"""
import os
import sys

if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")