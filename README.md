<div align="center">

# ⚡ PMPP Exercises

**My solutions and notes while learning CUDA with _Programming Massively Parallel Processors_**

![CUDA](https://img.shields.io/badge/CUDA-13.1-76B900?logo=nvidia&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-CUDA-00599C?logo=cplusplus&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20progress-orange)

[📖 Book](#-resources) · [🎥 Course](#-resources) · [🛠️ Setup](#%EF%B8%8F-setup)

</div>

---

## 📚 Resources

### 🎥 Course

Lectures by **Izzat El Hajj** (AUB, Spring 2021), following the book.

[![Course playlist](https://img.youtube.com/vi/4pkbXmE4POc/hqdefault.jpg)](https://www.youtube.com/playlist?list=PLRRuQYjFhpmubuwx-w8X964ofVkW1T8O4)

▶️ [Watch the full playlist on YouTube](https://www.youtube.com/playlist?list=PLRRuQYjFhpmubuwx-w8X964ofVkW1T8O4)

### 📖 Book

> **Programming Massively Parallel Processors: A Hands-on Approach** (4th edition)
> Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj · Morgan Kaufmann

[Get the book from Elsevier](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)

> The book PDF is **not** included in this repository because of copyright.

---

## 🛠️ Setup

| Requirement | Notes |
|---|---|
| NVIDIA GPU + driver | Tested on RTX PRO 3000 Blackwell (`sm_120`) |
| CUDA Toolkit | 13.1 (matches the installed driver) |
| C++ host compiler | Windows: MSVC Build Tools 2022 |

**Build and run** (Windows: from an _x64 Native Tools Command Prompt for VS 2022_, or after `vcvars64.bat`):

```bash
nvcc -o app file.cu && ./app
```

If the toolkit is newer than the driver, compile for the native architecture so the kernel can run:

```bash
nvcc -arch=sm_120 -o app file.cu
```

> 💡 Always check the result of kernel launches with `cudaGetLastError()`. A failed launch can silently leave your output unchanged.

---

<div align="center">

_Learning in public. Solutions are my own, feedback welcome._

</div>
