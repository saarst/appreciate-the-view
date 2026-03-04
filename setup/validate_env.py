#!/usr/bin/env python3
"""Validate the activated environment has all required packages.

Run with the env already activated:
    source .venv-viewmatch/bin/activate
    python setup/validate_env.py
"""
import sys

all_ok = True

def check(label, fn):
    global all_ok
    try:
        result = fn()
        print(f"  OK  {label}" + (f": {result}" if result else ""))
    except Exception as e:
        print(f" FAIL {label}: {e}")
        all_ok = False

import torch
import diffusers
import transformers
import accelerate
import pytorch3d
from pytorch3d import _C
from pytorch3d.renderer import PerspectiveCameras

print("=== Environment validation ===")
check("torch",                     lambda: torch.__version__)
check("torch CUDA build",          lambda: torch.version.cuda)
check("CUDA available",            lambda: True if torch.cuda.is_available() else (_ for _ in ()).throw(RuntimeError("no CUDA")))
check("CUDA device",               lambda: torch.cuda.get_device_name(0))
check("diffusers",                 lambda: diffusers.__version__)
check("transformers",              lambda: transformers.__version__)
check("accelerate",                lambda: accelerate.__version__)
check("pytorch3d",                 lambda: pytorch3d.__version__)
check("pytorch3d _C ext",          lambda: True if _C is not None else (_ for _ in ()).throw(RuntimeError("_C is None")))
check("PerspectiveCameras import", lambda: str(PerspectiveCameras))

print()
if all_ok:
    print("ALL CHECKS PASSED")
    sys.exit(0)
else:
    print("SOME CHECKS FAILED")
    sys.exit(1)
