# Chapter 3: Multidimensional grids and data

Each program runs the CPU and GPU versions, then checks the results match.
Results are from the second run, times in ms.

## rgb2gray

Converts an RGB image to grayscale, one thread per pixel on a 2D grid.

```powershell
nvcc -O2 -o rgb2gray rgb2gray.cu
.\rgb2gray          # optional: .\rgb2gray <width> <height>
```

8000 x 6000: CPU 36, kernel 2.4, GPU total (with copies) 39.
The GPU is not faster overall, copying the image costs more than the work.

## blur

3x3 average blur. Neighbors outside the image count as 0, so the edges come out darker.

```powershell
nvcc -O2 -o blur blur.cu
.\blur          # optional: .\blur <width> <height>
```

8000 x 6000: CPU 260, kernel 2.1, GPU total 23.

## matmul

Square matrix multiplication C = A x B with float, one thread per element of C.

```powershell
nvcc -O2 -o matmul matmul.cu
.\matmul          # optional: .\matmul <N>
```

N = 1000: CPU 220, kernel 3.2, GPU total 9.9.

_RTX PRO 3000 Blackwell Laptop, CUDA 13.1, `-O2`._
