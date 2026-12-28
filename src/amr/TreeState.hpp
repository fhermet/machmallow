#pragma once
// Snapshot of a multi-level hierarchy between two base steps: everything a
// freshly constructed AMR object (same grid, same config, same wiring) needs
// to go on exactly as the one it was taken from (io/Checkpoint.hpp).
//
//   - the state of the base grid and of every patch, ghosts included;
//   - the patches of each level, in the order the level holds them;
//   - the regrid counters of the levels;
//   - two gases (and the reaction, which rides on them): the scalar pair
//     (phi, Gamma) of every cell, ghosts included;
//   - moving cut cells only: the geometry of every grid, and the time and
//     look-ahead of the last regrid. Each grid keeps the end geometry of its
//     last step, which the next one takes as its start; between two regrids
//     it cannot be built again from the stored time (gate checkpoint_tree:
//     without it the restart of a spinning body differs).
//     Static geometries are built again from the case.
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"

#include <stdexcept>
#include <vector>

namespace mm {

struct TreeState {
    struct Patch {
        int bi = 0, bj = 0;            // block of its level
        std::vector<Cons> q;           // state, ghosts included
        std::vector<Real> s;           // two gases: (phi, Gamma) per cell
        std::vector<CellMoments> geo;  // moving cut cells only
    };
    std::vector<Cons> base;
    std::vector<Real> baseS;                // two gases only
    std::vector<CellMoments> baseGeo;       // moving cut cells only
    std::vector<std::vector<Patch>> levels; // level l at [l - 1]
    std::vector<int> stepCounts;
    double tGeo = 0, horizon = 0;           // moving cut cells only
};

} // namespace mm
