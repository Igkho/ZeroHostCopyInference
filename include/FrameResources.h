#pragma once
#include <memory>
#include "helpers.h"
#include "Block.h"
#include "BatchDetections.h"

namespace cropandweed {

struct FrameResources {
    // Direct fields: Metadata (size, ptr) lives inside FrameResources memory
    Block<float> rawOutput;
    TypedBlock<DetectionRaw> candidates;
    BoundaryBlock<int> candidateCount;
    std::vector<int> candidateCountHost;
    // Explicit Buffer for Zero-Allocation CUB Sorting ---
    Block<uint8_t> sortWorkspace;

    Block<uint8_t> nmsMask;
    
    // CudaEvent must be Move-Only (or wrapped in unique_ptr if it has no default ctor)
    // Assuming you updated CudaEvent to be like Block (Move-Only wrapper):
    std::unique_ptr<CudaEvent> readyEvent; 

    // Default Ctor (Fast, no-op)
    FrameResources() = default;

    // Unified Initialization
    CudaError Init(int width, int height, cudaStream_t stream = 0) {
        // Resize direct blocks. Returns error on OOM.
        CUDA_TRY(rawOutput.resize(width * height, stream));
        CUDA_TRY(candidates.resize(1000, stream));
        CUDA_TRY(candidateCount.resize(1, stream));
        CUDA_TRY(sortWorkspace.resize(30000, stream));

        // Init nested items
        CUDA_TRY(nmsMask.resize(1, stream));

        // Init Event
        CUDA_TRY(CudaEvent::Create(readyEvent, cudaEventDisableTiming));

        return CudaError();
    }

    // Static Factory for the whole bundle
    static CudaError Create(std::shared_ptr<FrameResources>& out, int w, int h, cudaStream_t stream = 0) {
        // 1. Single Allocation (using make_shared for efficiency)
        auto res = std::make_shared<FrameResources>();

        // 2. Error Propagating Init
        CUDA_TRY(res->Init(w, h, stream));

        // 3. Success
        out = std::move(res);
        return CudaError();
    }
};

}
