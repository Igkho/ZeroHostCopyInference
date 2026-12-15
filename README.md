# High-Performance Zero-Host-Copy Inference Pipeline (C++/CUDA)

![Status](https://img.shields.io/badge/Status-Stable-green)
![Platform](https://img.shields.io/badge/Platform-Linux_x64_%7C_Jetson_Orin-blue)
![Language](https://img.shields.io/badge/Language-C%2B%2B17_%7C_CUDA-green)
[![Published in Towards AI](https://img.shields.io/badge/Towards_AI-Architectural_Deep_Dive-blue?logo=medium)](https://pub.towardsai.net/zero-host-copy-inference-keeping-the-cpu-out-of-the-hot-path-in-a-c-cuda-pipeline-165-fps-6da07bfdea9d?source=friends_link&sk=da4215313628fd3ab292ccb39cb702f8)
[![AI Evaluation](https://img.shields.io/badge/AI_Code_Analysis-Gemini-purple)](https://app.igkho-systems.dev/)

**Author:** Igor Khozhanov

**Contact:** [khozhanov@gmail.com](mailto:khozhanov@gmail.com) | [LinkedIn](https://www.linkedin.com/in/igor-khozhanov-76964412b/) | Telegram: [@igkho_tg](https://t.me/igkho_tg)

**Status:** Open to Senior C++/CUDA & HPC roles and remote B2B contracts (EU/Global invoicing ready)

---

## 🎬 Real-Time Output
*Processing input with Yolov8m 1024x1024 INT8 @ ~165 FPS on RTX 3060 Ti and @ ~38 FPS on Jetson Orin Nano.*


![Crop & Weed Detection Demo](video/Moving_annotated.gif)

---

## 🏗️ Architecture & Project Status

This project serves as a comprehensive demonstration of a high-performance **Zero-Host-Copy** video inference pipeline, designed to minimize CPU-GPU bandwidth bottlenecks. The architecture ensures that data remains entirely on the VRAM from decoding through inference to post-processing. 

The pipeline supports full end-to-end detection and tracking using TensorRT and ONNX backends, powered by mathematically verified custom CUDA kernels.
> 📖 **Architectural Deep-Dive (Towards AI):** For a complete breakdown of the three-phase memory lifecycle, PCIe vs. Jetson UMA memory abstractions (`Block.h`), EGL-CUDA hardware interop, custom CUDA tracking kernels, and NVIDIA Nsight Systems traces, read the full article: **[Zero-Host-Copy Inference: Keeping the CPU Out of the Hot Path in a C++/CUDA Pipeline (165 FPS)](https://pub.towardsai.net/zero-host-copy-inference-keeping-the-cpu-out-of-the-hot-path-in-a-c-cuda-pipeline-165-fps-6da07bfdea9d?source=friends_link&sk=da4215313628fd3ab292ccb39cb702f8)**.

> 🚀 **Companion Project (LLM Inference):** The same bare-metal C++17/CUDA architecture (`Block<T>` PCIe/UMA memory abstractions, direct `enqueueV3` execution, and Jetson Orin Nano + RTX 3060 Ti parity) is extended to Large Language Models in **[MultiEngineSpeculativeDecoding](https://github.com/Igkho/MultiEngineSpeculativeDecoding)** (TensorRT-LLM + custom warp-primitive verification kernels, ~2x speedup).

* **Hardware-in-the-Loop CI/CD:** Fully automated multi-architecture Docker build and testing pipeline via GitHub Actions. Utilizes self-hosted RTX 3060 Ti (x64) and Jetson Orin Nano (ARM64) runners with persistent host-level TensorRT engine caching to accelerate GPU unit testing.


| Module / Stage | Status | Notes |
| :--- | :--- | :--- |
| **FFMpeg Source** | ✅ **Stable** | Handles stream connection and packet extraction. |
|**Stub Detector** | ✅ **Stable** | Pass-through module, validated for pipeline latency profiling. |
| **Output / NVJpeg** | ✅ **Stable** | Saves frames from GPU memory to disk as separate *.jpg images. |
| **Inference Pipeline** | ✅ **Stable** | Connects all the stages together. |
| **ONNX Detector** | ✅ **Optimized** | FP32 Inference optimized (~38 FPS). |
| **TensorRT Detector** | ✅ **Stable** | Engine builder & `enqueueV3` implemented. |
| **Object Tracker** | ✅ **Stable** | Kernels for position prediction, IOU matching, velocity filtering. |
| **Post-Processing** | ✅ **Stable** | Custom CUDA kernels for YOLOv8 output decoding & NMS. |
| **Jetson Port** | ✅ **Stable** | Native CUDA/TRT pipeline operational. Integrated Jetson Multimedia API (MMAPI) for hardware-accelerated JPEG decoding/encoding. |

---

## 📥 Model Setup (Required)

This repository contains the **Inference Engine** (MIT Licensed). It does **not** include pre-trained model weights.

To reproduce the demo results (Crop & Weed Detection), you must download pre-trained YOLOv8 model separately.

### Download the Model
The model is hosted in the research repository (AGPL-3.0):

* **Download:** [`best_int8.onnx`](https://github.com/Igkho/CropAndWeedDetection/releases) 
* **License:** AGPL-3.0 (Derived from Ultralytics YOLOv8)

## ⚙️ Compatibility & Dependencies

### Supported Platforms
* ✅ Linux x64 (Verified on Ubuntu 24.04 / RTX 3060 Ti)
* ✅ Nvidia Jetson Orin Nano (Verified on Ubuntu 22.04 / JetPack 6.1)

Note: Jetson currently requires passing a directory of images (`-i ./frames/`) instead of an `.mp4` file.

### Dependencies (For Native Compilation)

* CMake 3.19+
* CUDA Toolkit (12.x)
* TensorRT 10.x+
* **cuDNN 8.x/9.x**: Required at runtime if utilizing the ONNX Runtime CUDA Execution Provider. *(Ensure `libcudnn.so` is in your `LD_LIBRARY_PATH` or installed system-wide).*
* **FFmpeg**: Required.  *(Linux x64 Users: Install via 'apt' or build from source with `--enable-shared`).*

## Build & Run (PC Native - Linux x64)

```bash
git clone https://github.com/Igkho/ZeroHostCopyInference.git
cd ZeroHostCopyInference

mkdir build
mv ~/Downloads/best_int8.onnx ./build/

cd build
cmake ..
make -j$(nproc)
```

### Run pipeline 

```bash
./ZeroCopyInference -i ../video/Moving.mp4 --backend trt --model best_int8.onnx -b 16 -o Moving
```

### Run tests

```bash
./ZeroCopyInferenceTests --model best_int8.onnx
```

## Build & Run (Jetson Native)

```bash
git clone https://github.com/Igkho/ZeroHostCopyInference.git
cd ZeroHostCopyInference

mkdir build
mv ~/Downloads/best_int8.onnx ./build/

cd build
cmake ..
make -j$(nproc)
```

### Run pipeline
Note: Jetson requires a directory of frames (fetched automatically by cmake) as input instead of an .mp4

```bash
./ZeroCopyInference -i ../frames/ --backend trt --model best_int8.onnx -b 16 -o Moving
```

### Run tests

```bash
./ZeroCopyInferenceTests --model best_int8.onnx
```


## Quick Start (Docker - Linux x64)
No C++ compilation required. Requires NVIDIA Container Toolkit.

### Run pipeline

```bash

git clone https://github.com/Igkho/ZeroHostCopyInference.git
cd ZeroHostCopyInference

mkdir models
mv ~/Downloads/best_int8.onnx ./models/
bash download_frames_data.sh # optional: needed for the ~215 FPS image-directory benchmark (-i /app/frames/)

docker run --rm --gpus all \
  -v $(pwd)/video:/app/video \
  -v $(pwd)/models:/app/models \
  ghcr.io/igkho/zerohostcopyinference:latest-x64 \
  -i /app/video/Moving.mp4 \
  --backend trt \
  --model /app/models/best_int8.onnx \
  -b 16 \
  -o /app/video/output
```

### Run GPU unit tests

```bash
git clone https://github.com/Igkho/ZeroHostCopyInference.git
cd ZeroHostCopyInference

mkdir models
mv ~/Downloads/best_int8.onnx ./models/

docker run --rm --gpus all \
  -v $(pwd)/video:/app/video \
  -v $(pwd)/models:/app/models \
  --entrypoint /app/build/ZeroCopyInferenceTests \
    ghcr.io/igkho/zerohostcopyinference:latest-x64 \
  --model /app/models/best_int8.onnx
```

## Quick Start (Docker - Jetson Orin Nano)
Requires the --runtime=nvidia flag to access L4T hardware encoders and UMA.

⚠️ Critical Note for Jetson 8GB Users: Compiling the TensorRT .engine from the .onnx model requires significant temporary UMA memory. If this is your first time running the pipeline (and the engine is not yet cached), you must configure an 8GB swap file on your Jetson host OS to prevent Out-Of-Memory (OOM) crashes during the engine profiling phase.

```bash
sudo fallocate -l 8G /mnt/8GB.swap
sudo mkswap /mnt/8GB.swap
sudo swapon /mnt/8GB.swap
```


### Run pipeline

```bash

git clone https://github.com/Igkho/ZeroHostCopyInference.git
cd ZeroHostCopyInference

mkdir models
mv ~/Downloads/best_int8.onnx ./models/
bash download_frames_data.sh

docker run --rm --runtime=nvidia \
  -v $(pwd)/frames:/app/frames \
  -v $(pwd)/models:/app/models \
  ghcr.io/igkho/zerohostcopyinference:latest-jetson \
  -i /app/frames/ \
  --backend trt \
  --model /app/models/best_int8.onnx \
  -b 16 \
  -o /app/frames/output
```

### Run GPU unit tests

```bash
git clone https://github.com/Igkho/ZeroHostCopyInference.git
cd ZeroHostCopyInference

mkdir models
mv ~/Downloads/best_int8.onnx ./models/

docker run --rm --runtime=nvidia \
  -v $(pwd)/frames:/app/frames \
  -v $(pwd)/models:/app/models \
  --entrypoint /app/build/ZeroCopyInferenceTests \
    ghcr.io/igkho/zerohostcopyinference:latest-jetson \
  --model /app/models/best_int8.onnx
```

## 🚀 Performance Benchmarks

Benchmarks performed on **NVIDIA RTX 3060 Ti** and on **NVIDIA Jetson Orin Nano Super 8Gb (25W mode)**

**Input:** 1440p Video Stream or directory of jpeg images.

**Model:** YOLOv8 Medium (YOLOv8m) @ 1024x1024 Resolution.

### 1. Infrastructure Ceiling (Stub Mode) - RTX 3060 Ti
To measure the raw overhead of the pipeline architecture (I/O latency), a pass-through (Stub) detector is used.

| Input Type | Throughput | Decode Latency | Notes |
| :--- | :--- | :--- | :--- |
| **Video Stream (FFMpeg)** | **~300 - 470 FPS** | **~2.1 - 3.3 ms** | Hardware decoding limit. Scales heavily based on the codec used (H.264 vs H.265). |
| **Image Directory (NVJpeg)** | **~430+ FPS** | **~1.38 ms** | Utilizes multi-threaded async decoding & double-buffering. |

### 2. Real-World Inference (TensorRT INT8 Mode) - RTX 3060 Ti
Running **YOLOv8m** (Explicitly Quantized INT8) with full object tracking and NVJpeg output.

#### Scenario A: Video Stream (FFmpeg Source)
| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Throughput (H.264)** | **~165 FPS** | Baseline format (AVC). Wall time (End-to-End). **>2.5x Real-Time**. |
| **Throughput (H.265)** | **~190+ FPS** | High-efficiency format (HEVC). Processing larger CTU blocks removes hardware scheduling penalties at larger batch sizes. **>3x Real-Time**. |
| **Bottleneck** | **Decoding** | Inference is so fast (~3.36ms) that for both video formats, decoding remains the most demanding stage (~46% active work load for H.265 vs ~41% for inference). |

#### Hardware Decoding Benchmarks (H.264 vs H.265)
The pipeline automatically configures the NVDEC hardware decoder based on the input stream format. You can test the throughput differences using the provided sample videos:

**Standard H.264 Benchmark:**
```bash
./ZeroCopyInference -i ../video/Moving.mp4 --backend trt --model best_int8.onnx -b 16 -o Moving
```
**High-Efficiency H.265 (HEVC) Benchmark:**
```bash
./ZeroCopyInference -i ../video/Moving_h265.mp4 --backend trt --model best_int8.onnx -b 16 -o Moving_h265
```

#### Scenario B: Image Directory (NVJpeg Source)
| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Total Throughput** | **~215 FPS** | Wall time (End-to-End). **>3.5x Real-Time**. |
| **Bottleneck Reversal** | **Inference** | Async double-buffering drops decode time to ~2.51ms, shifting the bottleneck back to the AI model. |

**Workload Distribution (Image Directory Active Work):**
* **Decoding (Source):** ~2.51 ms/frame (32.01% load)
* **Inference (Detector):** ~3.78 ms/frame (48.26% load)
* **Storage (Sink):** ~1.55 ms/frame (19.73% load)

### 3. Backend & Precision Comparison - RTX 3060 Ti
Both **TensorRT** (Highly Optimized) and **ONNX Runtime** (Generic Compatibility) are supported.

| Backend / Precision | FPS | Latency (Inference) | Speedup Factor | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **TensorRT (INT8)** | **~164.8** | **~3.36 ms** | **1.4x** | Maximum performance. **Recommended.** |
| **TensorRT (FP16)** | **~118.1** | **~5.58 ms** | **1.0x (Ref)** | Baseline hardware acceleration. |
| **ONNX Runtime** | **~38.4** | **~24.2 ms** | **0.33x** | Generic execution. Useful for testing new models. |
> **Note on INT8 Accuracy:** Explicit INT8 quantization (Q/DQ via NVIDIA ModelOpt) delivers a **1.4x** inference speedup over FP16 while sacrificing only **0.007 mAP@50** (**0.862** in FP32 down to **0.855** in INT8). Full quantization and validation scripts are available in the **[CropAndWeedDetection repository](https://github.com/Igkho/CropAndWeedDetection)**.

### 4. Edge Performance - Jetson Orin Nano Super 8GB

**Scenario:** 1440x1440 Input Resolution (Directory of JPEG frames).

**Model:** YOLOv8 Medium (YOLOv8m) 1024x1024.

**ONNX Runtime** is not supported.

| Metric | Result, FPS | Notes |
| :--- | :--- | :--- |
| **Infrastructure Ceiling (Stub)** | **~160** | Maximum pipeline speed utilizing dedicated MMAPI hardware engine (no model). |
| **TensorRT (FP16) + NVJpeg** | **~22.2** | Baseline hardware acceleration (CUDA NVJPEG). |
| **TensorRT (INT8) + NVJpeg** | **~31.4** | Fast inference, with decode/encode tasks using  CUDA SMs. |
| **TensorRT (INT8) + MMAPI** | **~38.0** | New Peak. I/O offloaded to dedicated ASICs. |
> **Note:** Tested on an **NVIDIA Jetson Orin Nano Super 8GB** using the standard **25W** power profile (`nvpmodel -m 1`).

## 🧠 Automated AI Technical Evaluation

Reviewing candidate repositories is time-consuming. To streamline the evaluation process, I built the **[Technical Profile AI Analyzer](https://app.igkho-systems.dev/)**. 

This self-service tool automatically ingests the raw code from this project (along with my other primary repositories) and analyzes it using Google's Gemini in High-Thinking mode. The underlying prompt architecture forces the LLM to act as a highly critical Lead Systems Engineer, extracting explicitly verified skills, estimating architectural maturity, identifying potential blind spots for interview probes, and offering the final brief as a downloadable PDF report. 

👉 **[Run the AI Code Analysis Here](https://app.igkho-systems.dev/)**
> **Note:** The live demo is hosted on a VPS. If the live VPS demo is unreachable from your network, you can run the analyzer locally. See the instructions in the **[TechProfileAI repository](https://github.com/Igkho/TechProfileAI)**.

## ⚖️ License

The source code of this project is licensed under the **MIT License**. You are free to use, modify, and distribute this infrastructure code for any purpose, including commercial applications.

### 🛑 Asset & Model Licensing Exceptions

While the code is MIT-licensed, the **assets and models** used in this repository are subject to different terms. Please review them carefully before redistributing:

#### 1. Video Assets (Non-Commercial Only)
* **Files:** Content located in the `video/` directory (e.g., `Moving.mp4`, `Moving_annotated.gif`).
* **Source:** Generated using **KlingAI (Free Tier)**.
* **Terms:** These assets are provided for **demonstration and educational purposes only**. They are **strictly non-commercial**. You may not use these specific video files in any commercial product or service.
* **Attribution:** The watermarks on these videos must remain intact as per the platform's Terms of Service.

#### 2. Model Licensing

* **Example:** If you use **YOLOv8** (Ultralytics) with this pipeline, be aware that YOLOv8 is licensed under **AGPL-3.0**.
* **Implication:** Integrating an AGPL-3.0 model may legally require your entire combined application to comply with AGPL-3.0 terms (i.e., open-sourcing your entire project).

**User Responsibility:** This repository provides the *execution engine* only. No models are bundled. You are responsible for verifying and complying with the license of any specific ONNX/TensorRT model you choose to load.

#### 3. Pre-Built Docker Container Images (NVIDIA Software)

* **Scope of MIT License:** The MIT License applies **only** to this repository's source code and compiled application binaries (`ZeroCopyInference`, `ZeroCopyInferenceTests`). It does **not** apply to the underlying OS or NVIDIA runtime layers packaged inside the pre-built container images (`ghcr.io/igkho/zerohostcopyinference:latest-x64` and `latest-jetson`).
* **NVIDIA Components:** The pre-built images are derived from official NVIDIA NGC base containers (`nvcr.io/nvidia/tensorrt` and `nvcr.io/nvidia/l4t-tensorrt`). All bundled NVIDIA CUDA, TensorRT, cuDNN, and Jetson L4T/MMAPI libraries remain subject to the **[NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license)** and applicable NVIDIA Software License Agreements, with original NVIDIA notices retained inside the images. By pulling or running the pre-built images, you agree to those terms.
* **Third-Party Libraries:** Bundled open-source dependencies (FFmpeg, ONNX Runtime, CLI11, yaml-cpp, GoogleTest) remain governed by their respective licenses.