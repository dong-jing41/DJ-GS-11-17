import subprocess
import sys

pyd_path = r"D:\software\anaconda3\envs\seasplat_py310\lib\site-packages\simple_knn\_C.cp310-win_amd64.pyd"

# Use dumpbin to check DLL dependencies (requires Visual Studio)
try:
    result = subprocess.run(
        ['dumpbin', '/dependents', pyd_path],
        capture_output=True,
        text=True
    )
    print("Dependencies:")
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)
except FileNotFoundError:
    print("dumpbin not found, trying with Python ctypes...")

    import ctypes
    import os

    # Add CUDA to DLL search path
    cuda_paths = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin",
        r"D:\software\anaconda3\envs\seasplat_py310\Library\bin",
    ]

    for p in cuda_paths:
        if os.path.exists(p):
            os.add_dll_directory(p)
            print(f"Added DLL directory: {p}")

    # Try to load the DLL directly
    try:
        lib = ctypes.CDLL(pyd_path)
        print("Successfully loaded!")
    except OSError as e:
        print(f"Failed to load: {e}")
