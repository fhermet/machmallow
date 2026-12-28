#pragma once

// Binary checkpoint of an AMR hierarchy (coarse state + patch blocks +
// patch data + time + step counter). Restarting a run from a checkpoint
// reproduces the straight-through run bit for bit: the dt sequence and
// the regrid cadence are functions of the saved state.
// Formats: v2 for the 2-level classes (saveCheckpoint / loadCheckpoint), v5
// for those that also save cached wave speeds; v4 for the multi-level ones
// (RunCheckpoint, below).

#include "amr/TreeState.hpp"
#include "core/Grid.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mm {

namespace ckdetail {

inline constexpr std::uint32_t MAGIC = 0x4d4d434b; // "MMCK"
inline constexpr std::uint32_t VERSION = 2; // v2: NG = 3 ghost ring
// v5 = v2 + the cached wave speeds of the class at the end (AmrGpu)
inline constexpr std::uint32_t VERSION_WAVE = 5;

struct Header {
    std::uint32_t magic, version;
    std::int32_t nx, ny, fineCells, npatches, stepCount;
    double t;
};

inline void wr(FILE* f, const void* p, std::size_t n) {
    if (std::fwrite(p, 1, n, f) != n)
        throw std::runtime_error("checkpoint write failed");
}
inline void rd(FILE* f, void* p, std::size_t n) {
    if (std::fread(p, 1, n, f) != n)
        throw std::runtime_error("checkpoint read failed (truncated?)");
}

} // namespace ckdetail

// `open`: memory of the relaxed outflow sides (CaseDef::openSideState),
// written last and only when not empty.
template <class AMR>
void saveCheckpoint(const std::string& path, const AMR& amr, double t,
                    const std::vector<double>& open = {}) {
    using namespace ckdetail;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr)
        throw std::runtime_error("cannot write checkpoint: " + path);

    const GridRef c = amr.coarseRef();
    const bool wave = requires { amr.waveCache(); };
    const Header h{MAGIC,
                   wave ? VERSION_WAVE : VERSION,
                   c.nx,
                   c.ny,
                   amr.fineCells(),
                   std::int32_t(amr.patches.size()),
                   amr.stepCount(),
                   t};
    wr(f, &h, sizeof(h));
    wr(f, c.q, std::size_t(c.totx()) * c.toty() * sizeof(Cons));
    for (const auto& p : amr.patches) {
        const std::int32_t b[2] = {p.bi, p.bj};
        wr(f, b, sizeof(b));
        const GridRef g = amr.patchRef(p);
        wr(f, g.q, std::size_t(g.totx()) * g.toty() * sizeof(Cons));
    }
    if constexpr (requires { amr.waveCache(); }) {
        const auto w = amr.waveCache();
        wr(f, w.data(), sizeof(w));
    }
    if (!open.empty()) {
        const std::uint64_t n = open.size();
        wr(f, &n, sizeof(n));
        wr(f, open.data(), n * sizeof(double));
    }
    std::fclose(f);
}

// Returns the saved time. The AMR must be freshly constructed with the
// same grid, block size and config as the saved run.
template <class AMR>
double loadCheckpoint(const std::string& path, AMR& amr,
                      std::vector<double>* open = nullptr) {
    using namespace ckdetail;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr)
        throw std::runtime_error("cannot open checkpoint: " + path);

    Header h{};
    rd(f, &h, sizeof(h));
    GridRef c = amr.coarseRef();
    if (h.magic != MAGIC ||
        (h.version != VERSION && h.version != VERSION_WAVE))
        throw std::runtime_error(
            "not a 2-level machmallow checkpoint (other class or version): " +
            path);
    if (h.nx != c.nx || h.ny != c.ny || h.fineCells != amr.fineCells())
        throw std::runtime_error(
            "checkpoint grid/block mismatch with the current config");

    rd(f, c.q, std::size_t(c.totx()) * c.toty() * sizeof(Cons));

    std::vector<std::pair<int, int>> blocks(h.npatches);
    std::vector<std::vector<Cons>> data(h.npatches);
    const int pt = h.fineCells + 2 * NG;
    for (int k = 0; k < h.npatches; ++k) {
        std::int32_t b[2];
        rd(f, b, sizeof(b));
        blocks[k] = {b[0], b[1]};
        data[k].resize(std::size_t(pt) * pt);
        rd(f, data[k].data(), data[k].size() * sizeof(Cons));
    }
    std::array<Real, 6> wave{};
    const bool haveWave = h.version == VERSION_WAVE;
    if (haveWave) rd(f, wave.data(), sizeof(wave));
    std::uint64_t no = 0;
    if (open && std::fread(&no, sizeof(no), 1, f) == 1) { // absent: none
        if (no > (std::uint64_t(1) << 24))
            throw std::runtime_error("checkpoint read failed (corrupt size)");
        open->resize(no);
        if (no) rd(f, open->data(), no * sizeof(double));
    }
    std::fclose(f);

    amr.restoreBlocks(blocks, h.stepCount);
    for (int k = 0; k < h.npatches; ++k) {
        GridRef g = amr.patchRef(amr.patches[k]);
        std::copy(data[k].begin(), data[k].end(), g.q);
    }
    if constexpr (requires { amr.setWaveCache(wave); }) {
        if (haveWave) amr.setWaveCache(wave); // else: reduced again
    }
    return h.t;
}

// ---- multi-level classes (AmrML, AmrGpuMLCut) ---------------------------
// The hierarchy (TreeState) and what the runner needs to go on: time, number
// of base steps done, number of frames written, and the state of the free
// bodies (BodyDynamics::state). Written to a temporary file first, so a run
// stopped while it saves leaves the previous checkpoint whole.
struct RunCheckpoint {
    double t = 0;
    std::int32_t steps = 0, frame = 0;
    std::vector<double> bodies;
    TreeState tree;
    // memory of the relaxed outflow sides (CaseDef::openSideState); written
    // last, and only when not empty: older files simply end before it
    std::vector<double> open;
};

namespace ckdetail {

inline constexpr std::uint32_t VERSION_TREE = 4; // v4: two-gas scalars

struct TreeHeader {
    std::uint32_t magic, version;
    std::int32_t baseCells, nlevels, steps, frame, ncounts, nbodies;
    double t, tGeo, horizon;
};

template <class T>
void wrVec(FILE* f, const std::vector<T>& v) {
    const std::uint64_t n = v.size();
    wr(f, &n, sizeof(n));
    if (n) wr(f, v.data(), n * sizeof(T));
}
template <class T>
void rdVec(FILE* f, std::vector<T>& v) {
    std::uint64_t n = 0;
    rd(f, &n, sizeof(n));
    if (n > (std::uint64_t(1) << 32))
        throw std::runtime_error("checkpoint read failed (corrupt size)");
    v.resize(n);
    if (n) rd(f, v.data(), n * sizeof(T));
}

} // namespace ckdetail

inline void writeRunCheckpoint(const std::string& path,
                               const RunCheckpoint& c) {
    using namespace ckdetail;
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr)
        throw std::runtime_error("cannot write checkpoint: " + path);
    const TreeState& s = c.tree;
    const TreeHeader h{MAGIC, VERSION_TREE, std::int32_t(s.base.size()),
                       std::int32_t(s.levels.size()), c.steps, c.frame,
                       std::int32_t(s.stepCounts.size()),
                       std::int32_t(c.bodies.size()), c.t, s.tGeo, s.horizon};
    wr(f, &h, sizeof(h));
    wrVec(f, s.stepCounts);
    wrVec(f, c.bodies);
    wrVec(f, s.base);
    wrVec(f, s.baseS);
    wrVec(f, s.baseGeo);
    for (const auto& L : s.levels) {
        const std::uint64_t n = L.size();
        wr(f, &n, sizeof(n));
        for (const TreeState::Patch& p : L) {
            const std::int32_t b[2] = {p.bi, p.bj};
            wr(f, b, sizeof(b));
            wrVec(f, p.q);
            wrVec(f, p.s);
            wrVec(f, p.geo);
        }
    }
    if (!c.open.empty()) wrVec(f, c.open);
    if (std::fclose(f) != 0 || std::rename(tmp.c_str(), path.c_str()) != 0)
        throw std::runtime_error("checkpoint write failed: " + path);
}

inline RunCheckpoint readRunCheckpoint(const std::string& path) {
    using namespace ckdetail;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr)
        throw std::runtime_error("cannot open checkpoint: " + path);
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } closer{f};
    TreeHeader h{};
    rd(f, &h, sizeof(h));
    if (h.magic != MAGIC)
        throw std::runtime_error("not a machmallow checkpoint: " + path);
    if (h.version != VERSION_TREE)
        throw std::runtime_error(
            "checkpoint " + path + " was written by a 2-level run (or an "
            "older version): it cannot restart this case");
    RunCheckpoint c;
    c.t = h.t;
    c.steps = h.steps;
    c.frame = h.frame;
    TreeState& s = c.tree;
    s.tGeo = h.tGeo;
    s.horizon = h.horizon;
    rdVec(f, s.stepCounts);
    rdVec(f, c.bodies);
    rdVec(f, s.base);
    rdVec(f, s.baseS);
    rdVec(f, s.baseGeo);
    if (h.nlevels < 0 || h.nlevels > 64)
        throw std::runtime_error("checkpoint read failed (corrupt header)");
    s.levels.resize(h.nlevels);
    for (auto& L : s.levels) {
        std::uint64_t n = 0;
        rd(f, &n, sizeof(n));
        if (n > (std::uint64_t(1) << 24))
            throw std::runtime_error("checkpoint read failed (corrupt size)");
        L.resize(n);
        for (TreeState::Patch& p : L) {
            std::int32_t b[2];
            rd(f, b, sizeof(b));
            p.bi = b[0];
            p.bj = b[1];
            rdVec(f, p.q);
            rdVec(f, p.s);
            rdVec(f, p.geo);
        }
    }
    std::uint64_t no = 0;
    if (std::fread(&no, sizeof(no), 1, f) == 1) { // absent: no such side
        if (no > (std::uint64_t(1) << 24))
            throw std::runtime_error("checkpoint read failed (corrupt size)");
        c.open.resize(no);
        if (no) rd(f, c.open.data(), no * sizeof(double));
    }
    return c;
}

} // namespace mm
