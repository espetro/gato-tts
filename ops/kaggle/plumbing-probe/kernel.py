import importlib.util
import os
import platform
import shutil
import socket
import sys
import urllib.request


def report(label, fn):
    try:
        print(f"{label}: {fn()}")
    except Exception as e:
        print(f"{label}: ERROR {type(e).__name__}: {e}")


print("== platform ==")
print("python:", sys.version.split()[0])
print("platform:", platform.platform())
print("cpu_count:", os.cpu_count())
try:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal"):
                print("mem_total_gb:", round(int(line.split()[1]) / 1024 / 1024, 1))
                break
except Exception as e:
    print("mem_total_gb: ERROR", e)

print("== disk ==")
report("disk_usage /kaggle/working", lambda: {
    "total_gb": round(shutil.disk_usage("/kaggle/working").total / 1e9, 1),
    "free_gb": round(shutil.disk_usage("/kaggle/working").free / 1e9, 1),
})

print("== torch ==")
try:
    import torch

    print("torch_version:", torch.__version__)
    print("torch_cuda_version:", torch.version.cuda)
    print("torch_cuda_available:", torch.cuda.is_available())
except Exception as e:
    print("torch: NOT AVAILABLE", repr(e)[:300])

print("== internet ==")
for host in ["pypi.org", "huggingface.co"]:
    try:
        s = socket.create_connection((host, 443), timeout=10)
        s.close()
        print(f"tcp443 {host}: OK")
    except Exception as e:
        print(f"tcp443 {host}: FAIL {type(e).__name__} {e}")
    try:
        with urllib.request.urlopen(f"https://{host}/", timeout=15) as r:
            print(f"https {host}: status {r.status}")
    except Exception as e:
        print(f"https {host}: FAIL {type(e).__name__} {e}")

print("== flash_attn ==")
print("flash_attn importable:", bool(importlib.util.find_spec("flash_attn")))

print("== done ==")
