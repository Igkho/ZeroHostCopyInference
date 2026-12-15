#pragma once
#include <memory>
#include "helpers.h"
#include "Block.h"
#include "DetectionRaw.h"

namespace cropandweed {

struct BatchDetections {
    static constexpr int MAX_DETECTIONS_PER_FRAME = 1000;

    // Direct Block Members
    BoundaryTypedBlock<DetectionRaw> data;
    BoundaryBlock<int> counts;

    // Synchronization
    std::unique_ptr<CudaEvent> readyEvent;

    // --- Unified Initialization ---
    CudaError Init(size_t batchSize, cudaStream_t stream = 0) {
        // Allocate Raw Data buffer
        size_t totalElements = batchSize * MAX_DETECTIONS_PER_FRAME;
        CUDA_TRY(data.resize(totalElements, stream));
        // Allocate Counts buffer
        CUDA_TRY(counts.resize(batchSize, stream));
        // Ensure counts are zeroed out
        CUDA_TRY(counts.fill(0, stream));
        // Init Event
        if (!readyEvent) {
            CUDA_TRY(CudaEvent::Create(readyEvent, cudaEventDisableTiming));
        }
        return CudaError();
    }

    // --- Static Factory ---
    static CudaError Create(std::shared_ptr<BatchDetections>& out, size_t batchSize,
                            cudaStream_t stream = 0) {
        auto res = std::make_shared<BatchDetections>();
        CUDA_TRY(res->Init(batchSize, stream));
        out = std::move(res);
        return CudaError();
    }
};

}
