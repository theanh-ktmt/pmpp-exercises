# Chapter 2: Heterogeneous data parallel computing

## vecadd

Vector addition on CPU and GPU. The GPU result is checked against the CPU.

```powershell
nvcc -O2 -o vecadd vecadd.cu
.\vecadd          # optional: .\vecadd <N>
```

Result (N = 2^25, second run):

| CPU | Kernel | GPU total (with copies) |
|---|---|---|
| 42 ms | 2.2 ms | 76 ms |

The kernel is fast, but copying the data takes most of the GPU time.

_RTX PRO 3000 Blackwell Laptop, CUDA 13.1, `-O2`. The first run after a build is slower (driver JIT), so I note the second._
