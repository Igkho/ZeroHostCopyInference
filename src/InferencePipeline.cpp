#include "InferencePipeline.h"

namespace cropandweed {

InferencePipeline::InferencePipeline(std::unique_ptr<ISource> src,
                                     std::unique_ptr<IDetector> det,
                                     std::unique_ptr<ISink> sink,
                                     int batchSize)
    : source_(std::move(src)),
      detector_(std::move(det)),
      sink_(std::move(sink)),
      batchSize_(batchSize),
      preProcessQueue_(5),
      postProcessQueue_(3) {
}

InferencePipeline::~InferencePipeline() {
    // Ensure threads are joined if the object is destroyed before Run() finishes normally
    running_ = false;
    preProcessQueue_.Stop();
    postProcessQueue_.Stop();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void InferencePipeline::PrintStats(long long initTimeMs) {
    stats_.PrintReport(initTimeMs);
}

CudaError InferencePipeline::Run() {
    // Track Wall Clock Time
    PerformanceTimer wallTimer("Pipeline Run");

    running_ = true;

    // Start Inference Worker Thread
    workers_.emplace_back(&InferencePipeline::inferenceWorker, this);

    // Start Output Worker Thread
    workers_.emplace_back(&InferencePipeline::outputWorker, this);

    // Main Loop: Producer (Read Source)
    // Reuse 'batch' memory by popping from the recycle queue
    bool process = true;

    Stopwatch sw; // Reusable timer

    while (process && running_) {
        BatchData batch;

        // Try to recycle an old batch buffer to save allocation
        // If recycle queue is empty, 'batch' is default constructed (empty Block)
        // and GetNextBatch will perform the initial allocation.
        if (recycleQueue_.TryPop(batch, std::chrono::milliseconds(0))) {
            // DEBUG: Confirm recycling is working
//            std::cout << "[Pipeline] Recycling BatchData buffer (Capacity: "
//                      << batch.deviceData.capacity() << " bytes)" << std::endl;
        }

        sw.Start();
        // Capture execution time safely regardless of success/EOF
        CudaError srcErr = source_->GetNextBatch(batch, batchSize_, process);
        stats_.totalDecodingMs = stats_.totalDecodingMs + sw.Stop();
        CUDA_TRY(srcErr);

        if (process) {
            // Accumulate Stats
            stats_.totalBatches++;
            stats_.totalFrames = stats_.totalFrames + (int)batch.batchSize;

            // Increment in-flight counter before pushing to pipeline
            batchesInFlight_++;

            // Push valid batch to processing
            if (!preProcessQueue_.Push(std::move(batch))) {
                --batchesInFlight_;
                break;
            }
        }
    }

    // Shutdown Sequence
    // Wait for queues to drain
    while (running_ && (batchesInFlight_ > 0)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    running_ = false;
    preProcessQueue_.Stop();
    postProcessQueue_.Stop();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }

    // Capture total wall time
    stats_.totalWallTimeMs = wallTimer.Stop();

    return CudaError();
}

void InferencePipeline::inferenceWorker() {
    Stopwatch sw;
    while (running_) {
        BatchData batch;
        BatchDetections results;
        if (resultRecycleQueue_.TryPop(results, std::chrono::milliseconds(0))) {
        }
        // Wait up to 100ms for data
        if (preProcessQueue_.TryPop(batch, std::chrono::milliseconds(100))) {
            try {
                sw.Start();

                // Stop timer before evaluating the error macro
                CudaError detErr = detector_->Detect(batch, results);
                stats_.totalDetectionMs = stats_.totalDetectionMs + sw.Stop();
                CUDA_CALL(detErr);

                // Push successful result
                if (!postProcessQueue_.Push({std::move(batch), std::move(results)})) {
                    --batchesInFlight_;
                    return;
                }
            } catch (const std::exception& e) {
                std::cerr << "Pipeline Detector Error: " << e.what() << std::endl;
                running_ = false; // Stop pipeline on detector failure
                preProcessQueue_.Stop();
                postProcessQueue_.Stop();
                --batchesInFlight_;
                return;
            } catch (...) {
                std::cerr << "Pipeline Detector Error: UNKNOWN PROPRIETARY EXCEPTION THROWN!" << std::endl;
                running_ = false;
                preProcessQueue_.Stop();
                postProcessQueue_.Stop();
                --batchesInFlight_;
                return;
            }
        }
    }
}

void InferencePipeline::outputWorker() {
    Stopwatch sw;
    while (running_) {
        std::pair<BatchData, BatchDetections> item;
        
        // Wait up to 100ms for data
        if (postProcessQueue_.TryPop(item, std::chrono::milliseconds(100))) {
            try {
                sw.Start();
                // Stop timer before evaluating the error macro
                CudaError sinkErr = sink_->Save(item.first, item.second);
                stats_.totalSinkMs = stats_.totalSinkMs + sw.Stop();
                CUDA_CALL(sinkErr);
            } catch (const std::exception& e) {
                // Log but don't necessarily kill the pipeline for one bad frame save
                std::cerr << "Pipeline Sink Error: " << e.what() << std::endl;
            } catch (...) {
                std::cerr << "Pipeline Sink Error: UNKNOWN PROPRIETARY EXCEPTION THROWN!" << std::endl;
            }
            // Recycle Input
            recycleQueue_.Push(std::move(item.first));
            // Recycle the result buffer
            resultRecycleQueue_.Push(std::move(item.second));
            // Decrement in-flight counter: The item has left the pipeline
            --batchesInFlight_;
        }
    }
    // Pipeline is shutting down. Safely flush the final batch and capture its execution time.
    try {
        sw.Start();
        // Ensure the critical blocking Close() time is accurately tracked even if it returns an error
        CudaError closeErr = sink_->Close();
        stats_.totalSinkMs = stats_.totalSinkMs + sw.Stop();
        CUDA_CALL(closeErr);
    } catch (const std::exception& e) {
        std::cerr << "Pipeline Sink Close Error: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "Pipeline Sink Close Error: UNKNOWN PROPRIETARY EXCEPTION THROWN!" << std::endl;
    }
}

} // namespace cropandweed
