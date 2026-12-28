#pragma once

// vtkOverlappingAMR (.vthb) writer: an index file referencing one .vti
// per AMR piece, so ParaView renders the composite hierarchy with patch
// outlines. AMR must provide coarseRef(), patches (with ci0/cj0),
// patchRef() and fineCells().

#include "io/VtiWriter.hpp"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace mm {

template <class AMR>
inline void writeVthb(const std::string& base, const AMR& amr) {
    namespace fs = std::filesystem;
    fs::create_directories(base);
    const std::string leaf = fs::path(base).filename().string();

    const GridRef c = amr.coarseRef();
    // two-gas hierarchies: per-grid (phi, Gamma) provider for Y output
    // and the pressure closure (CPU stores two vectors, GPU one packed
    // float2 buffer)
    const bool sp = [&] {
        if constexpr (requires { amr.species(); }) return amr.species();
        return false;
    }();
    const auto baseSc = [&](std::size_t id) -> std::pair<Real, Real> {
        if constexpr (requires { amr.baseS(); }) {
            const auto s = amr.baseS()[id];
            return {s.phi, s.G};
        } else if constexpr (requires { amr.basePhi(); }) {
            return {amr.basePhi()[id], amr.baseGm()[id]};
        } else {
            return {0, 1 / (GAMMA - 1)};
        }
    };
    writeVtiSc(base + "/coarse.vti", c, baseSc, sp);

    FILE* f = std::fopen((base + ".vthb").c_str(), "w");
    if (f == nullptr) throw std::runtime_error("cannot write " + base);
    std::fprintf(f,
                 "<VTKFile type=\"vtkOverlappingAMR\" version=\"1.1\" "
                 "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
                 "<vtkOverlappingAMR origin=\"%g %g 0\" "
                 "grid_description=\"XY\">\n",
                 double(c.x0), double(c.y0));

    std::fprintf(f,
                 "<Block level=\"0\" spacing=\"%g %g 1\">\n"
                 "<DataSet index=\"0\" amr_box=\"0 %d 0 %d 0 0\" "
                 "file=\"%s/coarse.vti\"/>\n</Block>\n",
                 double(c.dx), double(c.dy), c.nx - 1, c.ny - 1,
                 leaf.c_str());

    const int nf = amr.fineCells();
    std::fprintf(f, "<Block level=\"1\" spacing=\"%g %g 1\">\n",
                 double(c.dx) / 2, double(c.dy) / 2);
    for (std::size_t k = 0; k < amr.patches.size(); ++k) {
        const auto& p = amr.patches[k];
        char name[64];
        std::snprintf(name, sizeof(name), "patch_%04zu.vti", k);
        writeVti(base + "/" + name, amr.patchRef(p));
        std::fprintf(f,
                     "<DataSet index=\"%zu\" amr_box=\"%d %d %d %d 0 0\" "
                     "file=\"%s/%s\"/>\n",
                     k, 2 * p.ci0, 2 * p.ci0 + nf - 1, 2 * p.cj0,
                     2 * p.cj0 + nf - 1, leaf.c_str(), name);
    }
    std::fprintf(f, "</Block>\n</vtkOverlappingAMR>\n</VTKFile>\n");
    std::fclose(f);
}

// Multi-level variant (AmrML / AmrGpuML interface: numLevels(),
// level(l).patches, patchRef(l, p)).
template <class AMR>
inline void writeVthbML(const std::string& base, const AMR& amr) {
    namespace fs = std::filesystem;
    fs::create_directories(base);
    const std::string leaf = fs::path(base).filename().string();

    const GridRef c = amr.coarseRef();
    // two-gas hierarchies: per-grid (phi, Gamma) provider for Y output
    // and the pressure closure (CPU stores two vectors, GPU one packed
    // float2 buffer)
    const bool sp = [&] {
        if constexpr (requires { amr.species(); }) return amr.species();
        return false;
    }();
    const auto baseSc = [&](std::size_t id) -> std::pair<Real, Real> {
        if constexpr (requires { amr.baseScalars(); }) { // packed in a Cons
            const Cons s = amr.baseScalars()[id];
            return {s.rho, s.mx};
        } else if constexpr (requires { amr.baseS(); }) {
            const auto s = amr.baseS()[id];
            return {s.phi, s.G};
        } else if constexpr (requires { amr.basePhi(); }) {
            return {amr.basePhi()[id], amr.baseGm()[id]};
        } else {
            return {0, 1 / (GAMMA - 1)};
        }
    };
    writeVtiSc(base + "/coarse.vti", c, baseSc, sp);

    FILE* f = std::fopen((base + ".vthb").c_str(), "w");
    if (f == nullptr) throw std::runtime_error("cannot write " + base);
    std::fprintf(f,
                 "<VTKFile type=\"vtkOverlappingAMR\" version=\"1.1\" "
                 "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
                 "<vtkOverlappingAMR origin=\"%g %g 0\" "
                 "grid_description=\"XY\">\n",
                 double(c.x0), double(c.y0));
    std::fprintf(f,
                 "<Block level=\"0\" spacing=\"%g %g 1\">\n"
                 "<DataSet index=\"0\" amr_box=\"0 %d 0 %d 0 0\" "
                 "file=\"%s/coarse.vti\"/>\n</Block>\n",
                 double(c.dx), double(c.dy), c.nx - 1, c.ny - 1,
                 leaf.c_str());

    const int nf = amr.fineCells();
    for (int l = 1; l < amr.numLevels(); ++l) {
        std::fprintf(f, "<Block level=\"%d\" spacing=\"%g %g 1\">\n", l,
                     double(c.dx) / (1 << l), double(c.dy) / (1 << l));
        const auto& patches = amr.level(l).patches;
        for (std::size_t k = 0; k < patches.size(); ++k) {
            char name[64];
            std::snprintf(name, sizeof(name), "l%d_patch_%04zu.vti", l,
                          k);
            const auto& pk = patches[k];
            const auto patchSc =
                [&](std::size_t id) -> std::pair<Real, Real> {
                if constexpr (requires { amr.patchScalars(l, pk); }) {
                    const Cons s = amr.patchScalars(l, pk)[id];
                    return {s.rho, s.mx};
                } else if constexpr (requires { amr.sOf(pk); }) {
                    const auto s = amr.sOf(pk)[id];
                    return {s.phi, s.G};
                } else if constexpr (requires { pk.phi; }) {
                    return {pk.phi[id], pk.Gmf[id]};
                } else {
                    return {0, 1 / (GAMMA - 1)};
                }
            };
            writeVtiSc(base + "/" + name, amr.patchRef(l, pk), patchSc,
                       sp);
            std::fprintf(f,
                         "<DataSet index=\"%zu\" amr_box=\"%d %d %d %d "
                         "0 0\" file=\"%s/%s\"/>\n",
                         k, 2 * patches[k].ci0,
                         2 * patches[k].ci0 + nf - 1, 2 * patches[k].cj0,
                         2 * patches[k].cj0 + nf - 1, leaf.c_str(), name);
        }
        std::fprintf(f, "</Block>\n");
    }
    std::fprintf(f, "</vtkOverlappingAMR>\n</VTKFile>\n");
    std::fclose(f);
}

} // namespace mm
