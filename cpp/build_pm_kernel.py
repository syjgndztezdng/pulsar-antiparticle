"""Build the tiny C++ PM-conversion kernel used by PhotonSimulator.py."""
from __future__ import annotations
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "pm_conversion.cpp"
SYSTEM = platform.system()

if SYSTEM == "Windows":
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise SystemExit(
            "C++ compiler not found. Install MinGW-w64 (g++) or LLVM (clang++), "
            "then run this script again."
        )
    output = ROOT / "pm_conversion.dll"
    command = [compiler, "-O3", "-std=c++17", "-shared", str(SOURCE), "-o", str(output)]
elif SYSTEM == "Darwin":
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        raise SystemExit("C++ compiler not found. Install Xcode Command Line Tools.")
    output = ROOT / "libpm_conversion.dylib"
    command = [compiler, "-O3", "-std=c++17", "-dynamiclib", str(SOURCE), "-o", str(output)]
else:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise SystemExit("C++ compiler not found. Install g++ or clang++.")
    output = ROOT / "libpm_conversion.so"
    command = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC", str(SOURCE), "-o", str(output)]

print("Building:", " ".join(command))
subprocess.run(command, check=True)
print("Built:", output)
