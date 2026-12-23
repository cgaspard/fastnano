#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the oMLX server with the fastnano overlay armed:  python fastnano/serve.py serve --model-dir ... (same arguments as `omlx serve`)."""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _here]   # our kernels.py must not shadow other top-level modules
sys.path.insert(0, os.path.dirname(_here))
import omlx  # noqa: F401  (sets MLX env defaults)
from fastnano import hook

hook.arm()
from omlx.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "omlx"
    sys.exit(main())
