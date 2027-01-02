#pragma once

#include <Metal/Metal.hpp>

#include <stdexcept>
#include <string>

namespace mm {

// Owns the Metal device and command queue, and compiles .metal sources at
// runtime (newLibrary from source), so no offline metal compiler is needed.
class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    MTL::Device* device() const { return device_; }
    MTL::CommandQueue* queue() const { return queue_; }

    // Compile a .metal file (path relative to MACHMALLOW_SHADER_DIR, or
    // absolute) and return the library. Caller releases.
    // `prelude`: text put ahead of the source (a `#define` selecting a
    // variant of the kernels, compiled as a library of its own).
    MTL::Library* compileLibrary(const std::string& path,
                                 const std::string& prelude = "") const;

    // Build a compute pipeline for a kernel function of the library.
    // Caller releases.
    MTL::ComputePipelineState* makePipeline(MTL::Library* lib,
                                            const std::string& function) const;

    // Wait for a committed command buffer, and stop if the GPU gave it up:
    // its buffers are then left as they were, and a run that went on would
    // go on with a wrong state, silently. (Seen with more memory reserved
    // than the machine has: kIOGPUCommandBufferCallbackErrorOutOfMemory.)
    // Every command buffer of the solvers is waited for through here.
    static void wait(MTL::CommandBuffer* cmd) {
        cmd->waitUntilCompleted();
        if (cmd->status() != MTL::CommandBufferStatusError) return;
        const NS::Error* e = cmd->error();
        const NS::String* d = e ? e->localizedDescription() : nullptr;
        throw std::runtime_error(
            std::string("GPU: a command buffer failed (") +
            (d ? d->utf8String() : "no description") +
            "). Out of memory is the usual cause: fewer levels, less "
            "refinement (amr.tag_threshold) or a smaller amr.max_patches.");
    }

private:
    MTL::Device* device_ = nullptr;
    MTL::CommandQueue* queue_ = nullptr;
};

} // namespace mm