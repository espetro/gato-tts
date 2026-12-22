import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time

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
print("env CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))

print("== nvidia-smi ==")
try:
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout)
except Exception as e:
    print("nvidia-smi FAILED:", repr(e))

print("== disk ==")
try:
    du = shutil.disk_usage("/kaggle/working")
    print(f"disk /kaggle/working total={du.total/1e9:.1f}GB free={du.free/1e9:.1f}GB")
except Exception as e:
    print("disk ERROR", e)

print("== torch ==")
try:
    import torch

    print("torch_version:", torch.__version__)
    print("torch_cuda_version:", torch.version.cuda)
    print("cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device_count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"device{i}: {p.name} cc={p.major}.{p.minor} mem={p.total_memory/1e9:.1f}GB")
        print("bf16_supported:", torch.cuda.is_bf16_supported())
except Exception as e:
    print("torch FAILED:", repr(e)[:500])

print("== flash_attn ==")
try:
    spec = importlib.util.find_spec("flash_attn")
    print("flash_attn importable:", bool(spec))
except Exception as e:
    print("flash_attn check ERROR:", repr(e))

print("== matmul microbench fp16 vs bf16 autocast ==")
try:
    import torch

    if not torch.cuda.is_available():
        print("no cuda, skipping bench")
    else:
        torch.manual_seed(0)
        dev = "cuda:0"
        # representative TTS-ish GEMM shapes: [B*S, D] x [D, D]
        shapes = [(512, 1024, 1024), (2048, 1024, 1024), (8192, 1024, 1024)]
        iters = 20
        for B, M, N in shapes:
            a = torch.randn(B, M, device=dev, dtype=torch.float32)
            b = torch.randn(M, N, device=dev, dtype=torch.float32)
            for dt_name, dtype in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
                # warmup
                with torch.autocast(device_type="cuda", dtype=dtype):
                    for _ in range(3):
                        c = a @ b
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=dtype):
                    for _ in range(iters):
                        c = a @ b
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / iters
                flops = 2 * B * M * N
                print(f"bench {dt_name} B={B} M={M} N={N}: {dt*1000:.1f}ms/iter {flops/dt/1e12:.1f}TFLOPS")
                del c
        torch.cuda.empty_cache()
except Exception as e:
    print("bench FAILED:", repr(e)[:500])

print("== done ==")
