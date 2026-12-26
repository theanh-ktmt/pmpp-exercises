<div align="center">

# ⚡ PMPP Exercises

**My CUDA exercises from _Programming Massively Parallel Processors_**

![CUDA](https://img.shields.io/badge/CUDA-13.1-76B900?logo=nvidia&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-CUDA-00599C?logo=cplusplus&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20progress-orange)

[![Course playlist](https://img.youtube.com/vi/4pkbXmE4POc/hqdefault.jpg)](https://www.youtube.com/playlist?list=PLRRuQYjFhpmubuwx-w8X964ofVkW1T8O4)

[🎥 Course playlist](https://www.youtube.com/playlist?list=PLRRuQYjFhpmubuwx-w8X964ofVkW1T8O4) · [📖 Book](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)

</div>

## About

Exercises and notes from the book by Hwu, Kirk and El Hajj (4th ed.), following the lectures by Izzat El Hajj. The book PDF is not included because of copyright.

## Lectures

| Folder | Topic |
|---|---|
| [lecture_02](lecture_02) | Heterogeneous data parallel computing (vector add) |
| [lecture_03](lecture_03) | Multidimensional grids and data (rgb2gray, blur, matmul) |
| [lecture_04](lecture_04) | Compute architecture and scheduling (device properties) |

Each folder has its own README with build commands and results.

## Quick start

```powershell
# Windows: run from an x64 Native Tools prompt for VS
nvcc -O2 -o app file.cu
.\app
```
