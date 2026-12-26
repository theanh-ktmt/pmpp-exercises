# Chapter 4: Compute architecture and scheduling

## devprop

Prints GPU limits with `cudaGetDeviceProperties`.

```powershell
nvcc -O2 -o devprop devprop.cu
.\devprop
```

```
Max Threads Per Block: 1024
Max Threads Per SM: 1536
```

By the thread limit alone, a 1024-thread block leaves a third of an SM idle (only one fits), while 512 or 256 threads per block fill all 1536.

_RTX PRO 3000 Blackwell Laptop, CUDA 13.1._
