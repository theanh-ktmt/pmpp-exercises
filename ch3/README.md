# Chapter 3: Multidimensional grids and data

All programs run the CPU and GPU versions, then check the results match.

```powershell
nvcc -O2 -o rgb2gray rgb2gray.cu   # .\rgb2gray [width height]
nvcc -O2 -o blur blur.cu           # .\blur [width height]
nvcc -O2 -o matmul matmul.cu       # .\matmul [N]
```

Results (second run, times in ms):

| Program | Size | CPU | Kernel | GPU total (with copies) |
|---|---|---|---|---|
| rgb2gray | 8000 x 6000 | 36 | 2.4 | 39 |
| blur (3x3) | 8000 x 6000 | 260 | 2.1 | 23 |
| matmul | 1000 x 1000 | 220 | 3.2 | 9.9 |

For rgb2gray the GPU is not faster overall, because copying the image costs more than the work.

_RTX PRO 3000 Blackwell Laptop, CUDA 13.1, `-O2`._
