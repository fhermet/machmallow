// A command buffer the GPU gives up stops the run (MetalContext::wait).
//
// Run by hand, not in CI: it asks the GPU for more memory than the machine
// has, which is the failure a run with too many patches met (pools of 36 GB
// on 16 GB: the GPU gave up its command buffers, nothing read their status
// and the run went on with a wrong state).
//
// Two command buffers, each filling buffers through a blit:
//   1. a small one: completes, wait() returns;
//   2. 1.5 times the working set of the device, in buffers of 1 GB all
//      needed at once: the GPU gives it up, wait() must throw.
// PASS: the first returns, the second throws with the reason of Metal.
#include "backend/metal/MetalContext.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mm;

namespace {

// Fills `n` buffers of `bytes` each in ONE command buffer and waits for it.
void fill(MetalContext& ctx, std::size_t n, std::size_t bytes) {
    std::vector<MTL::Buffer*> bufs;
    for (std::size_t k = 0; k < n; ++k) {
        MTL::Buffer* b =
            ctx.device()->newBuffer(bytes, MTL::ResourceStorageModePrivate);
        if (!b) break; // refused outright: the ones we have will do
        bufs.push_back(b);
    }
    MTL::CommandBuffer* cmd = ctx.queue()->commandBuffer();
    MTL::BlitCommandEncoder* enc = cmd->blitCommandEncoder();
    for (MTL::Buffer* b : bufs) enc->fillBuffer(b, NS::Range(0, bytes), 1);
    enc->endEncoding();
    cmd->commit();
    try {
        MetalContext::wait(cmd);
    } catch (...) {
        for (MTL::Buffer* b : bufs) b->release();
        throw;
    }
    for (MTL::Buffer* b : bufs) b->release();
}

} // namespace

int main() {
    MetalContext ctx;
    const double ws = double(ctx.device()->recommendedMaxWorkingSetSize());
    const std::size_t gb = std::size_t(1) << 30;
    const std::size_t n = std::size_t(1.5 * ws / double(gb)) + 1;

    bool small = true;
    try {
        fill(ctx, 4, std::size_t(1) << 20);
    } catch (const std::exception& e) {
        small = false;
        std::printf("4 buffers of 1 MB: %s\n", e.what());
    }
    bool thrown = false;
    std::string why = "no error";
    try {
        fill(ctx, n, gb);
    } catch (const std::runtime_error& e) {
        thrown = true;
        why = e.what();
    }
    std::printf("working set of the device %.1f GB | 4 buffers of 1 MB: %s "
                "| %zu buffers of 1 GB in one command buffer: %s\n",
                ws / double(gb), small ? "completed" : "FAILED", n,
                thrown ? "stopped" : "NOT stopped");
    std::printf("  reason given: %s\n", why.c_str());
    const bool ok = small && thrown;
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
