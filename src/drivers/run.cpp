// Generic case runner — the solver is fully driven by the case file:
//   ./build/run cases/dmr.ini            run the case
//   ./build/run --check cases/dmr.ini    parse + dump effective config
//   ./build/run --list                   grammar cheat-sheet
// Domain, states, regions (incl. moving shock fronts), perturbations and
// per-side BCs are all declared in the INI (see src/cases/CaseDef.hpp).
// No per-case C++.

#include "amr/Amr2.hpp"
#include "amr/AmrGpu.hpp"
#include "amr/AmrGpuCut.hpp"
#include "amr/AmrGpuML.hpp"
#include "amr/AmrGpuMLCut.hpp"
#include "amr/AmrML.hpp"
#include "backend/metal/MetalContext.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"
#include "geometry/CutCell.hpp"
#include "io/Checkpoint.hpp"
#include "io/Diagnostics.hpp"
#include "io/VtiWriter.hpp"
#include "io/VthbWriter.hpp"
#include "render/LiveView.hpp"
#include "solver/CutCell2D.hpp"

#include <chrono>
#include <memory>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

using namespace mm;
using Clock = std::chrono::steady_clock;

// Bridge over the 2-level and multi-level interfaces.
template <class AMR>
std::size_t patchTotal(const AMR& amr) {
    if constexpr (requires { amr.patches; }) {
        return amr.patches.size();
    } else {
        std::size_t n = 0;
        for (int l = 1; l < amr.numLevels(); ++l) n += amr.patchCount(l);
        return n;
    }
}
template <class AMR>
int amr_levels(const AMR& amr) {
    if constexpr (requires { amr.patches; }) return 2;
    else return amr.numLevels();
}
template <class AMR>
void writeFrame(const std::string& base, const AMR& amr) {
    if constexpr (requires { amr.patches; })
        writeVthb(base, amr);
    else
        writeVthbML(base, amr);
}

// Moving bodies: the cells a body covers keep the last fluid state they held.
// The scheme never reads them again, but the flow tagging, the diagnostics
// and the output do: give them the state `st` after every step, so that all
// three see the body instead of a frozen trail (and so that the run does not
// depend on the output cadence).
template <class AMR>
void paintCovered(AMR& amr, const Cons& st) {
    if constexpr (requires { amr.baseGeo(); amr.numLevels(); }) {
        const auto paint = [&](const GridRef& g, const cutcell::Geometry& geo) {
            if (geo.cell.empty()) return;
            for (int j = NG; j < NG + g.ny; ++j)
                for (int i = NG; i < NG + g.nx; ++i)
                    if (cutcell::isCovered(geo.at(i, j))) g.at(i, j) = st;
        };
        paint(amr.coarseRef(), amr.baseGeo());
        for (int l = 1; l < amr.numLevels(); ++l)
            for (const auto& p : amr.level(l).patches)
                paint(amr.patchRef(l, p), p.geo);
    }
}

template <class AMR>
int runCase(AMR& amr, const CaseDef& cd, const Config& cfg,
            BodyDynamics* dyn = nullptr) {
    const Real cfl = Real(cfg.getReal("cfl", 0.4));
    const double tEnd = cfg.getReal("t_end", 0.2);
    const int frames = cfg.getInt("output.frames", 4);
    const int every = cfg.getInt("output.every", 0); // >0: 1 frame / K pas
    const int maxSteps = cfg.getInt("output.max_steps", 0); // 0 = all
    const std::string prefix =
        cfg.getString("output.prefix", "out/run");
    std::filesystem::create_directories(
        std::filesystem::path(prefix).parent_path());

    const std::string restart = cfg.getString("restart", "");
    double t = 0;
    int step0 = 0, frame0 = 0; // base steps done / frames written before
    const auto ic = [&](Real x, Real y) { return cd.state(x, y, 0); };
    if (restart.empty()) {
        if (cd.species()) {
            if constexpr (requires {
                              amr.init(ic, [](Real, Real) {
                                  return Real(0);
                              });
                          })
                amr.init(ic, [&](Real x, Real y) {
                    return cd.massFraction(x, y, 0);
                });
            else
                throw std::runtime_error(
                    "internal: this AMR class has no two-gas support");
        } else {
            amr.init(ic);
        }
    } else if constexpr (requires { amr.patches; }) {
        amr.init(ic);
        std::vector<double> open;
        t = loadCheckpoint(restart, amr, &open);
        cd.setOpenSideState(open);
        step0 = amr.stepCount(); // base steps done (gentle start: not again)
        std::printf("restarted from %s at t = %.6f (step %d)\n",
                    restart.c_str(), t, step0);
    } else if constexpr (requires { amr.snapshot(); }) {
        // multi-level classes: hierarchy, step and frame counters, bodies.
        // The bodies first: the geometry the patches are rebuilt with reads
        // them.
        const RunCheckpoint ck = readRunCheckpoint(restart);
        if (dyn) dyn->setState(ck.bodies);
        else if (!ck.bodies.empty())
            throw std::runtime_error(
                "checkpoint: it holds free bodies, the case has none");
        cd.setOpenSideState(ck.open); // before the ghosts are filled again
        amr.restore(ck.tree);
        t = ck.t;
        step0 = ck.steps;
        frame0 = ck.frame;
        std::printf("restarted from %s at t = %.6f (step %d, %d frames "
                    "written)\n", restart.c_str(), t, step0, frame0);
    }
    const double m0 = amr.totalMass();
    const bool relaxSides = cd.hasRelaxSides();

    // Run log: integral diagnostics + solver state, every N base steps.
    const int diagEvery = cfg.getInt("diagnostics.every", 0);
    DiagLog log;
    double wall0 = 0; // restart: wall time of the log so far
    if (diagEvery > 0)
        wall0 = log.open(cfg.getString("diagnostics.file",
                                       prefix + "_log.csv"),
                         restart.empty() ? -1.0 : t);

    double nextFrame = frames > 0 ? tEnd / frames : 1e30;
    while (frames > 0 && nextFrame <= t) nextFrame += tEnd / frames;
    int steps = 0, frame = frame0;
    std::size_t cellSteps = 0, maxPatches = 0;
    const auto t0 = Clock::now();
    // Live view (hybrid multi-level class only; headless-safe).
    [[maybe_unused]] const bool wantLive = cfg.getBool("render.live", false);
    const int renderEvery = cfg.getInt("render.every", 2);
    std::unique_ptr<LiveView> view;
    if constexpr (requires { amr.renderPoolQ(); }) {
        if (wantLive) {
            // Explicit [render] rho_min/rho_max, else (0/0) the live
            // view auto-scales the color range to the running density
            // extremes — robust when the IC density is uniform (e.g. a
            // detonation ignited by pressure), where a fixed IC-derived
            // range would be degenerate.
            const Real lo = Real(cfg.getReal("render.rho_min", 0));
            const Real hi = Real(cfg.getReal("render.rho_max", 0));
            view = std::make_unique<LiveView>(
                /*ctx*/ amr.context(), amr,
                cfg.getInt("render.scale", 4), "machmallow — space: pause, q: quit",
                lo, hi, cfg.getBool("render.grid", true));
            if (!view->ok()) {
                std::printf("note: no window server — live view "
                            "disabled\n");
                view.reset();
            }
        }
    } else if (wantLive) {
        std::printf("note: render.live requires backend = hybrid\n");
    }

    // moving bodies (solid velocity.N with solid_method = cutcell)
    const bool movingBodies =
        cfg.getString("solid_method", "staircase") == "cutcell" &&
        cd.hasMovingSolids();
    // free bodies (solid mass.N): their motion is integrated here, step by
    // step, from the force of the fluid; one line per step in <prefix>_body.csv
    std::FILE* bodyLog = nullptr;
    if (dyn) {
        // restart: the log goes on, without the lines of a previous run
        // past the checkpoint, and without a line that run did not finish
        // (stopped in the middle of it: the line has no end, or not its
        // 13 fields; the `1.1` left of `1.163...` reads as an earlier time)
        std::vector<std::string> kept;
        if (!restart.empty()) {
            // the time of the checkpoint as the log writes it (9 digits):
            // compared with the exact one, the line of the step of the
            // checkpoint is lost when its time was rounded up
            char tw[32];
            std::snprintf(tw, sizeof(tw), "%.9g", double(t));
            const double tLog = std::strtod(tw, nullptr);
            std::ifstream in(prefix + "_body.csv");
            std::string line;
            bool head = true;
            while (std::getline(in, line)) {
                if (head) { head = false; continue; }
                const bool whole =
                    !in.eof() &&
                    std::count(line.begin(), line.end(), ',') == 12;
                if (whole &&
                    std::strtod(line.c_str(), nullptr) <= tLog)
                    kept.push_back(line);
            }
        }
        bodyLog = std::fopen((prefix + "_body.csv").c_str(), "w");
        // a line at a time: a run that is stopped leaves whole lines, and
        // the log can be followed while the run goes on
        if (bodyLog) std::setvbuf(bodyLog, nullptr, _IOLBF, 0);
        if (bodyLog) {
            std::fprintf(bodyLog, "t,body,x,y,vx,vy,mass,fx,fy,mdot,theta,"
                                  "omega,torque\n");
            for (const std::string& l : kept)
                std::fprintf(bodyLog, "%s\n", l.c_str());
        }
    }
    const double hWall = cfg.getBool("amr.subcycle", false)
        ? double(cd.lx) / cd.nx
        : double(cd.lx) / cd.nx / double(1 << (amr_levels(amr) - 1));

    Cons bodyFill{};
    if (movingBodies) { // the state of the first domain corner, at rest
        const Prim w0 = toPrim(cd.state(cd.x0, cd.y0, 0));
        bodyFill = toCons({w0.rho, 0, 0, w0.p});
        if (restart.empty()) paintCovered(amr, bodyFill); // else: saved so
    }

    std::vector<Cons> prevBase; // base snapshot for the residuals
    const auto logRow = [&](double dt) {
        const double wall =
            std::chrono::duration<double>(Clock::now() - t0).count();
        double sm = 0;
        if constexpr (requires { amr.totalSpeciesMass(); })
            if (cd.species()) sm = amr.totalSpeciesMass();
        log.row(step0 + steps, t, dt, computeResiduals(amr, prevBase, dt),
                amr.cellCount(), patchTotal(amr),
                computeDiagnostics(amr), sm, wall0 + wall,
                wall > 0 ? cellSteps / wall / 1e6 : 0);
    };
    if (log.active() && restart.empty()) logRow(0); // initial state
    // Checkpoint: at the end of the run, and every `checkpoint_every` base
    // steps (the same file, replaced).
    const std::string ckPath = cfg.getString("output.checkpoint", "");
    const int ckEvery =
        ckPath.empty() ? 0 : cfg.getInt("output.checkpoint_every", 0);
    const auto writeCk = [&](bool last) {
        if (ckPath.empty()) return;
        if constexpr (requires { amr.patches; }) {
            saveCheckpoint(ckPath, amr, t,
                           cd.hasRelaxSides() ? cd.openSideState()
                                              : std::vector<double>{});
        } else if constexpr (requires { amr.snapshot(); }) {
            RunCheckpoint ck;
            ck.t = t;
            ck.steps = step0 + steps;
            ck.frame = frame;
            if (dyn) ck.bodies = dyn->state();
            if (cd.hasRelaxSides()) ck.open = cd.openSideState();
            ck.tree = amr.snapshot();
            writeRunCheckpoint(ckPath, ck);
        }
        if (last)
            std::printf("checkpoint: %s (restart = %s to resume)\n",
                        ckPath.c_str(), ckPath.c_str());
    };
    while (t < tEnd * (1 - 1e-9) && (maxSteps == 0 || steps < maxSteps)) {
        Real dt = std::min(amr.maxStableDtAll(cfl), Real(tEnd - t));
        if (step0 + steps < 10) dt *= Real(0.3); // gentle start
        // moving bodies: a wall crosses at most half a (finest) cell per
        // (finest) step
        if (movingBodies) {
            const double w =
                dyn ? dyn->maxSpeed(t, double(dt)) : cd.maxBodySpeed();
            if (w > 0) dt = std::min(dt, Real(0.5 * hWall / w));
        }
        if (log.active()) snapshotBase(amr, prevBase);
        // ignition ramp: the injected state of the step is the one at its
        // middle (constant over the step and its substeps)
        if constexpr (requires { amr.injectState; }) {
            if (cd.hasInjection())
                amr.injectState = cd.injectStateAt(double(t) + 0.5 * double(dt));
        }
        amr.step(dt, t);
        t += dt;
        ++steps;
        // relaxed outflow sides: their exterior follows the base grid
        if (relaxSides) {
            if constexpr (requires { amr.coarseRef(); })
                cd.relaxOpenSides(amr.coarseRef(), double(dt));
            else if constexpr (requires { amr.base; })
                cd.relaxOpenSides(amr.base, double(dt));
            else
                cd.relaxOpenSides(amr.coarse, double(dt));
        }
        if (dyn) {
            if constexpr (requires { amr.baseGeo(); amr.numLevels(); }) {
                const std::vector<BodyLoad> load = dyn->loads(
                    amr, t, cd.injectEdges(), cd.injectStateAt(t));
                dyn->advance(t, load);
                if (bodyLog)
                    for (std::size_t k = 0; k < dyn->bodies.size(); ++k) {
                        const auto& b = dyn->bodies[k];
                        if (!b.free && !b.spinFree) continue;
                        const auto o = dyn->offset(k, t);
                        const auto v = dyn->velocity(k, t);
                        std::fprintf(bodyLog,
                                     "%.9g,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
                                     "%.9g,%.9g,%.9g,%.9g,%.9g\n",
                                     t, k + 1, o[0], o[1], v[0], v[1], b.mass,
                                     load[k].fx, load[k].fy, load[k].mdot,
                                     dyn->angle(k, t), dyn->spin(k, t),
                                     load[k].tz);
                    }
            }
        }
        if (movingBodies) paintCovered(amr, bodyFill);
        cellSteps += amr.cellCount();
        maxPatches = std::max(maxPatches, patchTotal(amr));
        if (log.active() &&
            ((step0 + steps) % diagEvery == 0 || t >= tEnd * (1 - 1e-9) ||
             (maxSteps > 0 && steps >= maxSteps)))
            logRow(dt);
        if (view && steps % renderEvery == 0) {
            int st = view->frame();
            while (st == 2) { // paused: keep the window alive
                usleep(30000);
                st = view->frame();
            }
            if (st == 0) {
                std::printf("vue live fermee — arret a t = %.4f\n", t);
                break;
            }
        }
        // Frame output: `output.every = K` (1 image tous les K pas de base,
        // pour une cadence par iteration) a priorite ; sinon `output.frames`
        // (N images espacees dans le temps). Le pas final est toujours ecrit.
        const bool atEnd = t >= tEnd * (1 - 1e-9) ||
                           (maxSteps > 0 && steps >= maxSteps);
        const bool wantFrame =
            every > 0 ? ((step0 + steps) % every == 0 || atEnd)
                      : (frames > 0 && (t >= nextFrame - 1e-12 || atEnd));
        if (wantFrame) {
            char name[256];
            std::snprintf(name, sizeof(name), "%s_%04d", prefix.c_str(),
                          ++frame);
            writeFrame(name, amr);
            if (every <= 0) nextFrame += tEnd / frames;
            // what a run in the background is followed by
            std::printf("frame %04d at t = %.6g | step %d | %zu patches | "
                        "%.0f s\n",
                        frame, double(t), step0 + steps, patchTotal(amr),
                        std::chrono::duration<double>(Clock::now() - t0)
                            .count());
        }
        if (ckEvery > 0 && (step0 + steps) % ckEvery == 0 && !atEnd)
            writeCk(false);
    }
    const double wall =
        std::chrono::duration<double>(Clock::now() - t0).count();
    if (bodyLog) std::fclose(bodyLog);

    const GridRef c = amr.coarseRef();
    Real rhoMin = Real(1e30), rhoMax = 0;
    for (int j = NG; j < NG + c.ny; ++j)
        for (int i = NG; i < NG + c.nx; ++i) {
            const Real r = toPrim(c.at(i, j)).rho;
            rhoMin = std::min(rhoMin, r);
            rhoMax = std::max(rhoMax, r);
        }

    std::printf("%d steps in %.2f s -> %.1f Mcell-steps/s, max %zu "
                "patches\n",
                steps, wall, cellSteps / wall / 1e6, maxPatches);
    if constexpr (requires { amr.poolBytes(); }) // pools that grow
        std::printf("GPU pools: %zu slots for a peak of %zu patches, "
                    "%.0f MB\n",
                    amr.slotsHeld(), amr.slotsPeak(),
                    double(amr.poolBytes()) / 1048576.0);
    std::printf("rho in [%.4f, %.4f] | mass drift %.2e%s\n",
                double(rhoMin), double(rhoMax),
                std::fabs(amr.totalMass() - m0) / m0,
                cd.periodicX && cd.periodicY ? " (closed domain)" : "");
    if (frame > 0)
        std::printf("output: %s_0001..%04d (.vthb, ParaView)\n",
                    prefix.c_str(), frame);

    writeCk(true);
    if (rhoMin <= 0 || !std::isfinite(double(rhoMax))) {
        std::fprintf(stderr, "FAIL: unphysical density\n");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

AmrConfig amrConfigFrom(const Config& cfg) {
    AmrConfig a;
    a.blockC = cfg.getInt("amr.block", 8);
    a.maxLevels = cfg.getInt("amr.levels", 2);
    a.tagThreshold = Real(cfg.getReal("amr.tag_threshold", 0.08));
    a.tagVelocity = Real(cfg.getReal("amr.tag_velocity", 0));
    if (cfg.has("amr.refine_box")) {
        std::istringstream is(cfg.requireString("amr.refine_box"));
        double b[4], extra;
        if (!(is >> b[0] >> b[1] >> b[2] >> b[3]) || (is >> extra) ||
            !(b[1] > b[0]) || !(b[3] > b[2]))
            throw std::runtime_error(
                "[amr] refine_box = x0 x1 y0 y1 (x1 > x0, y1 > y0)");
        for (int k = 0; k < 4; ++k) a.tagBox[k] = Real(b[k]);
    }
    a.regridEvery = cfg.getInt("amr.regrid_every", 4);
    a.maxPatches = cfg.getInt("amr.max_patches", 0); // 0 = auto (hybrid)
    a.subcycle = cfg.getBool("amr.subcycle", false);
    a.mu = Real(cfg.getReal("mu", 0));
    if (!cfg.getBool("amr.enabled", true))
        a.tagThreshold = Real(1e30); // never tag -> coarse grid only
    return a;
}

void warnUnusedKeys(const Config& cfg) {
    for (const std::string& k : cfg.unusedKeys())
        std::fprintf(stderr,
                     "warning: config key '%s' was never used (typo?)\n",
                     k.c_str());
}

// Preflight: named states (RH-derived included), numerical sanity
// warnings and a rough cost estimate — printed by --check and before
// every run.
void preflight(const CaseDef& cd, const AmrConfig& acfg, double tEnd,
               double cfl) {
    for (const auto& s : cd.listStates()) {
        std::printf("  state %-10s rho %-9.5g u %-9.5g v %-9.5g p %-9.5g",
                    s.name.c_str(), double(s.w.rho), double(s.w.u),
                    double(s.w.v), double(s.w.p));
        if (s.shockSpeed != 0)
            std::printf("  (RH front, speed %.5g)",
                        double(s.shockSpeed));
        std::printf("\n");
    }

    const double dx = double(cd.lx) / cd.nx, dy = double(cd.ly) / cd.ny;
    if (std::fabs(dx / dy - 1) > 1e-6) {
        const int nxSq = int(std::lround(double(cd.lx) / dy));
        std::fprintf(stderr,
                     "warning: non-square cells (dx/dy = %.3g) — "
                     "accuracy is anisotropic; suggested grid.nx = %d\n",
                     dx / dy, nxSq);
    }

    const int depth = acfg.maxLevels - 1;
    const double dxFine = dx / (1 << depth);
    const double smax = double(cd.maxSignalSpeed());
    const double dt0 = acfg.subcycle ? cfl * dx / smax
                                     : cfl * dxFine / smax;
    const double steps = tEnd / dt0;
    // crude cost: assume ~25% of every level refined; level l holds
    // cells*4^l cells and (subcycled) takes 2^l substeps per base step
    const double cells = double(cd.nx) * cd.ny;
    double work = cells * steps;
    for (int l = 1; l <= depth; ++l)
        work += 0.25 * cells * std::pow(4.0, l) * steps *
                (acfg.subcycle ? double(1 << l) : 1.0);
    std::printf("  finest 1/%g | ~%.0f base steps | ~%.1f Gcell-steps "
                "(if ~25%% refined) | ~%.0f s at 150 Mcell/s\n",
                1.0 / dxFine, steps, work / 1e9, work / 150e6);
}

int usage() {
    std::fprintf(stderr,
                 "usage: run <case.ini>            run the case\n"
                 "       run --check <case.ini>    effective config + "
                 "preflight, no compute\n"
                 "       run --preview <case.ini>  write the IC to .vti "
                 "(geometry check)\n"
                 "       run --list                case-file grammar\n");
    return EXIT_FAILURE;
}

// Evaluate the IC on the base grid and write it for ParaView — geometry
// check in one second, no solver run.
int preview(const CaseDef& cd, const Config& cfg) {
    const std::string prefix = cfg.getString("output.prefix", "out/run");
    std::filesystem::create_directories(
        std::filesystem::path(prefix).parent_path());
    Grid g(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly);
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            g.at(i, j) = cd.state(g.xc(i), g.yc(j), 0);
    const std::string path = prefix + "_ic.vti";
    writeVti(path, g);
    std::printf("IC written to %s\n", path.c_str());
    return EXIT_SUCCESS;
}

int list() {
    std::printf(
        "Case file grammar (all sections INI, see cases/*.ini):\n"
        "  [domain]   x0 x1 y0 y1\n"
        "  [grid]     nx ny (multiples of amr.block)\n"
        "  [state.X]  rho u v p        named primitive state\n"
        "  [ic]       default = X\n"
        "             region.N  = halfplane a b c [speed s] : X\n"
        "                         (a*x + b*y < c, front moves at normal\n"
        "                          speed s) | band x|y lo hi : X\n"
        "                         | rect x0 x1 y0 y1 : X\n"
        "                         | circle cx cy r : X\n"
        "             perturb.N = u|v|rho|p sin periods amp\n"
        "                         | u|v|rho|p erf x0 width amp\n"
        "                         | u|v|rho|p sing per amp yc sigma\n"
        "                         | p hydro yref (hydrostatic)\n"
        "  [solid]    region.N  = rect|circle|halfplane|band|sinex ...\n"
        "             (immersed body: same geometric grammar as [ic],\n"
        "              no state ; reflective wall. backend cpu + muscl\n"
        "              single-gas ; base grid only. scheme = weno5: with\n"
        "              solid_method = cutcell and rect / triangle /\n"
        "              polygon regions, WENO5 away from the bodies)\n"
        "             velocity.N = u v, ramp.N = T (cutcell only): region N\n"
        "             moves at (u, v), from rest over [0, T] if ramp is set\n"
        "             wall.N = T TW | flux Q (mu > 0): the wall of region N\n"
        "             is held at the temperature TW, or lets the heat flux Q\n"
        "             in (default: adiabatic). Single gas; staircase\n"
        "             bodies: scheme muscl\n"
        "             inject.N = EDGE [EDGE ...] STATE -> STATE is blown\n"
        "             through those edges of region N (edge k joins vertex k\n"
        "             to k+1; rect: 1 bottom 2 right 3 top 4 left); single\n"
        "             gas. With velocity.N the edges follow the body and\n"
        "             STATE is given in its frame\n"
        "             mass.N = M [x|y] (cutcell only): region N is a FREE\n"
        "             body, driven by the force of the fluid (wall pressure\n"
        "             + thrust of what it blows); velocity.N = its initial\n"
        "             velocity; body_gravity = gx gy acts on the free bodies;\n"
        "             hold.N = 1 keeps it at rest until the force beats that\n"
        "             gravity; trajectory log in <prefix>_body.csv\n"
        "             spin.N = omega (cutcell only): region N turns about its\n"
        "             centre (center.N = cx cy, default the centroid), with\n"
        "             the ramp of ramp.N; inertia.N = I: FREE rotation, the\n"
        "             torque of the fluid turns the body (spin.N: initial\n"
        "             angular velocity)\n"
        "             inject_ramp.N = T [FROM] -> ignition ramp: the injected\n"
        "             state goes smoothly from FROM (default: the [ic] default\n"
        "             state) to STATE over [0, T]\n"
        "  top level  solid_method = staircase (default) | cutcell\n"
        "             (cutcell: exact embedded boundary, 2nd order + no-slip,\n"
        "              viscous-capable, AMR at any depth on cpu + hybrid,\n"
        "              [solid] = circle|halfplane|rect|triangle|polygon\n"
        "              regions (polygon x1 y1 ... xn yn: vertices in order,\n"
        "              concave allowed, edges must not cross),\n"
        "              touching allowed, no overlap)\n"
        "  [bc]       x|y = periodic\n"
        "             left|right|bottom|top = transmissive | reflective\n"
        "                 | noslip [speed U] [T TW | flux Q] (viscous wall;\n"
        "                   speed: tangential velocity of the wall, T: its\n"
        "                   temperature p/rho, flux: heat flux let in;\n"
        "                   none: at rest, adiabatic)\n"
        "                 | analytic | inflow X\n"
        "                 | inlet X (subsonic inlet: velocity and\n"
        "                   temperature of X imposed, pressure from the\n"
        "                   interior)\n"
        "                 | massflow X (the same with the mass flux\n"
        "                   rho u of X imposed)\n"
        "                 | outflow P [relax T] (non-reflecting side on\n"
        "                   an ambient medium at the pressure P, at rest;\n"
        "                   relax T: it follows a stream that keeps\n"
        "                   leaving, with the time constant T)\n"
        "                 | farfield X (open side on a medium in the\n"
        "                   state X: entering or leaving flow, by the\n"
        "                   waves)\n"
        "                 | reservoir X (stagnation-condition inlet:\n"
        "                   X = stagnation state)\n"
        "                 | backpressure t0 p0 t1 p1 ... (outlet pressure\n"
        "                   held on a piecewise-linear schedule)\n"
        "                 [if x|y < val else <spec>]\n"
        "             ('analytic' evaluates the time-dependent region\n"
        "              stack at the ghosts: exact moving-shock BCs)\n"
        "  top level  t_end cfl mu backend=cpu|hybrid restart=<ck>\n"
        "  [physics]  gravity = gx gy (split source ; reflective walls\n"
        "             become hydrostatic)\n"
        "  [amr]      enabled levels block tag_threshold tag_velocity\n"
        "             refine_box = x0 x1 y0 y1 (no gradient tagging outside:\n"
        "             the rest of the domain is a coarse buffer)\n"
        "             regrid_every subcycle max_patches (GPU pool cap ;\n"
        "             0 = auto from device memory ; cut cells: pools grow\n"
        "             with the patches, 0 = no cap)\n"
        "  [output]   frames prefix checkpoint checkpoint_every max_steps\n"
        "             every (1 frame every K steps ; overrides frames,\n"
        "             e.g. every = 1 = every iteration)\n"
        "  [render]   live scale every grid rho_min rho_max (real-time\n"
        "             Metal view, backend hybrid ; space = pause,\n"
        "             q = quit)\n"
        "  [diagnostics]  every (base steps, 0 = off) file (csv:\n"
        "             step t dt cells patches extrema mass energies\n"
        "             enstrophy perf)\n");
    return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
    // a line at a time even when redirected to a file: else nothing of a
    // long run shows before its end
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) return usage();
    const std::string a1 = argv[1];
    if (a1 == "--list") return list();
    const bool checkOnly = a1 == "--check";
    const bool previewOnly = a1 == "--preview";
    if ((checkOnly || previewOnly) && argc < 3) return usage();
    const std::string path =
        (checkOnly || previewOnly) ? argv[2] : a1;

    try {
        const Config cfg = Config::load(path);
        const CaseDef cd = CaseDef::parse(cfg);
        const std::string backend = cfg.getString("backend", "hybrid");
        AmrConfig acfg = amrConfigFrom(cfg);
        acfg.periodicX = cd.periodicX;
        acfg.periodicY = cd.periodicY;
        acfg.gx = cd.gx;
        acfg.gy = cd.gy;
        if (cd.species()) {
            acfg.species = true;
            acfg.gamma1 = cd.gases().gamma1;
            acfg.gamma2 = cd.gases().gamma2;
            // gases with their own viscosity, Prandtl number and gas
            // constant ([species] mu1, mu2, pr1, pr2, r1, r2): no
            // reaction for now — refused rather than run with the
            // properties of one gas. Bodies: cut cells, as every two-gas
            // case with [solid].
            if (cd.hasGasTransport()) {
                if (cd.reacts())
                    throw std::runtime_error(
                        "[species] mu1, mu2, pr1, pr2, r1, r2: not with "
                        "[reaction]");
                acfg.gasTransport = true;
                acfg.transport = cd.transport();
                acfg.mu = cd.mu;
            }
        }
        if (cd.reacts()) { // single-step reaction (Strang-split source)
            acfg.react = true;
            acfg.reaction = cd.reaction();
        }
        const std::string scheme = cfg.getString("scheme", "muscl");
        if (scheme == "weno5") {
            acfg.weno = true;
        } else if (scheme != "muscl") {
            throw std::runtime_error("unknown scheme: " + scheme +
                                     " (expected muscl | weno5)");
        }

        if (cd.nx % acfg.blockC != 0 || cd.ny % acfg.blockC != 0)
            throw std::runtime_error(
                "grid.nx/ny must be multiples of amr.block");

        // Immersed solids ([solid] regions): the mask is threaded through
        // the solid-aware AMR — base/patch steps, restriction, refluxing,
        // prolongation, boundary tagging — at every level. CPU: Amr2
        // (2 levels) and AmrML (profondeur arbitraire). GPU: AmrGpu
        // (2 levels, lock-step). Bi-gas/WENO and GPU multi-level are not
        // ported yet — guard explicitly. The body boundary auto-refines.
        if (cd.hasSolids()) {
            if (acfg.species &&
                cfg.getString("solid_method", "staircase") != "cutcell")
                throw std::runtime_error(
                    "immersed solids with two gases: solid_method = cutcell");
        }

        // Cut-cell embedded boundary (solid_method = cutcell): exact geometry
        // (aperture-weighted fluxes + FRD) instead of the staircase mask, 2nd
        // order (LSQ + RK2), viscous-capable, threaded through the AMR at any
        // depth on CPU (Amr2/AmrML) and GPU (AmrGpuCut/AmrGpuMLCut). The
        // [solid] regions (circle, half-plane, rect, triangle, polygon; they may touch
        // but not overlap) are combined into one exact geometry.
        const bool cutCell =
            cfg.getString("solid_method", "staircase") == "cutcell";
        if (cutCell) {
            if (!cd.cutCellSupported())
                throw std::runtime_error(
                    "cutcell: needs [solid] regions made of circle, "
                    "halfplane, rect, triangle or polygon only");
            acfg.cutCell = true;
            acfg.cutCellO2 = true;
        }
        // Moving bodies (solid velocity.N): prescribed rigid translation on
        // the multi-level cut-cell classes (AmrML / AmrGpuMLCut).
        const bool moving = cd.hasMovingSolids();
        if (moving) {
            if (!cutCell)
                throw std::runtime_error(
                    "solid velocity.N needs solid_method = cutcell");
            if (!cd.movingSupported())
                throw std::runtime_error(
                    "moving solids: every [solid] region must be a rect, a "
                    "triangle or a polygon");
        }
        // Two gases with cut-cell bodies ([species] + solid_method =
        // cutcell): the two-gas model on the moving cut-cell scheme
        // (solver/CutCellSpecies.hpp), bodies at rest included — they go
        // through the same path (AmrML, or AmrGpuMLCut on backend = hybrid).
        const bool cutSpecies = cutCell && acfg.species;
        if (cutSpecies) {
            if (!cd.movingSupported())
                throw std::runtime_error(
                    "two gases with cut-cell bodies: every [solid] region "
                    "must be a rect, a triangle or a polygon");
            if (acfg.react)
                throw std::runtime_error(
                    "two gases with cut-cell bodies: no [reaction]");
        }
        // WENO5 with bodies: on the moving cut-cell path, where it
        // reconstructs the faces away from the bodies; the cells next to a
        // body keep the 2nd-order scheme. Bodies at rest in one gas go
        // through that path too (as those of two gases do): it needs the
        // bodies as polygons.
        const bool cutWeno = cutCell && cd.hasSolids() && acfg.weno &&
                             !moving && !cutSpecies;
        if (cd.hasSolids() && acfg.weno) {
            if (!cutCell)
                throw std::runtime_error(
                    "immersed solids with scheme = weno5: needs solid_method "
                    "= cutcell; otherwise scheme = muscl");
            if (!cd.movingSupported())
                throw std::runtime_error(
                    "scheme = weno5 with cut-cell bodies: every [solid] "
                    "region must be a rect, a triangle or a polygon (circle "
                    "or halfplane: scheme = muscl)");
        }
        // the moving cut-cell path: bodies given at each time (bodiesAt)
        const bool bodyPath = moving || cutSpecies || cutWeno;
        // Thermal option of the walls of the bodies ([solid] wall.N):
        // refused where it is not done yet, rather than run adiabatic.
        if (cd.hasBodyWalls()) {
            if (!cutCell) { // staircase: the option rides the solid mask
                if (scheme != "muscl")
                    throw std::runtime_error(
                        "solid wall.N on staircase bodies: scheme = muscl");
                const auto& w = cd.bodyWalls();
                if (w.size() > std::size_t(MaxBodyWalls))
                    throw std::runtime_error(
                        "solid wall.N on staircase bodies: at most " +
                        std::to_string(MaxBodyWalls) +
                        " distinct options (this case has " +
                        std::to_string(w.size()) + ")");
                for (std::size_t k = 0; k < w.size(); ++k)
                    acfg.bodyWalls[k] = w[k];
            }
        }
        // free bodies (solid mass.N): driven by the force of the fluid
        BodyDynamics dynamics = cd.bodyDynamics();
        BodyDynamics* dyn = cd.hasFreeBodies() ? &dynamics : nullptr;
        const std::function<std::vector<cutcell::Polygon>(double)> bodiesAt =
            dyn ? std::function<std::vector<cutcell::Polygon>(double)>(
                      [&dynamics](double t) { return dynamics.at(t); })
                : std::function<std::vector<cutcell::Polygon>(double)>(
                      [&cd](double t) { return cd.bodiesAt(t); });
        const auto momentFn = [&cd](double x0, double x1, double y0,
                                    double y1) {
            return cd.cutCellMoments(x0, x1, y0, y1);
        };

        std::printf("case %s | backend %s | scheme %s | grid %dx%d | domain "
                    "[%g,%g]x[%g,%g]%s%s | levels %d | mu %g\n",
                    path.c_str(), backend.c_str(), scheme.c_str(),
                    cd.nx, cd.ny,
                    double(cd.x0), double(cd.x0 + cd.lx), double(cd.y0),
                    double(cd.y0 + cd.ly),
                    cd.periodicX ? " | periodicX" : "",
                    cd.periodicY ? " | periodicY" : "", acfg.maxLevels,
                    double(acfg.mu));

        if (previewOnly) return preview(cd, cfg);

        preflight(cd, acfg, cfg.getReal("t_end", 0.2),
                  cfg.getReal("cfl", 0.4));
        if (checkOnly) {
            std::printf("t_end %g | cfl %g | frames %d | tag %g/%g | "
                        "regrid %d | subcycle %d\n",
                        cfg.getReal("t_end", 0.2), cfg.getReal("cfl", 0.4),
                        cfg.getInt("output.frames", 4),
                        double(acfg.tagThreshold),
                        double(acfg.tagVelocity), acfg.regridEvery,
                        int(acfg.subcycle));
            cfg.getString("solid_method", "");
            cfg.getString("output.prefix", "");
            cfg.getString("output.checkpoint", "");
            cfg.getInt("output.checkpoint_every", 0);
            cfg.getInt("output.max_steps", 0);
            cfg.getInt("output.every", 0);
            cfg.getString("restart", "");
            cfg.getInt("diagnostics.every", 0);
            cfg.getString("diagnostics.file", "");
            warnUnusedKeys(cfg);
            std::printf("config OK\n");
            return EXIT_SUCCESS;
        }

        // Common ghost-fill wiring, applied to any AMR instance.
        // Viscous walls with options (noslip speed / T / flux) are made tight
        // tight: MUSCL and WENO through the mask of the class (`wallAt`,
        // face by face), cut cells side by side (`tightSides`: a side with
        // two conditions of which one only is such a wall stays a ghost-cell
        // wall). The same with two gases.
        const bool tightWalls = cd.hasTightWalls() && !cutCell;
        if (cutCell) acfg.tightSides = cd.tightSides();
        if (cd.hasTightWalls() && cutCell && cd.hasPartTightSide())
            std::printf("note: walls with options (noslip speed / T / flux) "
                        "are not made tight with cut cells on a side that "
                        "has two conditions: a little mass crosses them "
                        "(cf. docs/CASE_FORMAT.md)\n");
        const auto wireWalls = [&cd, tightWalls](auto& amr) {
            if constexpr (requires { amr.wallAt; })
                if (tightWalls)
                    amr.wallAt = [&cd](Real x, Real y) {
                        return cd.wallAt(x, y);
                    };
        };
        const auto wireCpu = [&cd, &wireWalls](auto& amr) {
            amr.fillPhysicalGhosts = [&cd](Grid& g, double t) {
                cd.fillGhosts(g, t);
            };
            amr.fillPatchPhysical = [&cd](Grid& g, double t, unsigned s) {
                cd.fillGhostSides(g, t, s);
            };
            wireWalls(amr);
        };
        const auto wireGpu = [&cd, &wireWalls](auto& amr) {
            amr.fillPhysicalGhosts = [&cd](GridRef& g, double t) {
                cd.fillGhosts(g, t);
            };
            amr.fillPatchPhysical = [&cd](GridRef& g, double t, unsigned s) {
                cd.fillGhostSides(g, t, s);
            };
            wireWalls(amr);
        };
        // Two gases: the sides built from the waves (outflow, farfield,
        // reservoir, backpressure) need the Gamma of the cells, and set
        // the scalars of their ghosts (multi-level classes).
        const auto wireSpecies = [&cd](auto& amr) {
            if (!cd.species() ||
                !(cd.hasWaveSides() || cd.hasNoSlipSides()))
                return;
            amr.fillSpeciesPhysical = [&cd](auto& g, Real* phi, Real* Gm,
                                            int st, double t, unsigned s) {
                cd.fillGhostSidesSpecies(
                    g, t, s,
                    [&](int i, int j) -> Real& {
                        return phi[std::size_t(st) * g.idx(i, j)];
                    },
                    [&](int i, int j) -> Real& {
                        return Gm[std::size_t(st) * g.idx(i, j)];
                    });
            };
        };

        int rc;
        // Injection through body faces ([solid] inject.N): static 2nd-order
        // cut cells, on the multi-level classes.
        const bool inject = cd.hasInjection();
        if (inject) {
            if (!cutCell)
                throw std::runtime_error(
                    "solid inject.N needs solid_method = cutcell");
        }
        const auto wireInject = [&cd, inject](auto& amr) {
            if (!inject) return;
            amr.injectEdges = cd.injectEdges();
            amr.injectState = cd.injectState();
            if constexpr (requires { amr.injectY; })
                amr.injectY = cd.injectY(); // two gases: the gas blown
        };
        const bool twoLevel = acfg.maxLevels == 2 && !acfg.species &&
                              !acfg.weno && !moving && !inject;
        if (backend == "cpu") {
            // the 2-level classes have no species fields: two-gas / deep
            // hierarchies run on the multi-level classes.
            if (twoLevel) {
                Amr2 amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, acfg);
                wireCpu(amr);
                if (cutCell) amr.momentFn = momentFn;
                if (cutCell) amr.lattice = cd.lattice();
                else if (cd.hasSolids())
                    amr.solidAt = [&cd](Real x, Real y) { return cd.solidAt(x, y); };
                rc = runCase(amr, cd, cfg);
            } else {
                AmrML amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, acfg);
                wireCpu(amr);
                wireSpecies(amr);
                wireInject(amr);
                if (bodyPath) {
                    amr.bodiesAt = bodiesAt;
                    amr.bodyWalls = cd.wallOfBodies();
                }
                else if (cutCell) amr.momentFn = momentFn;
                if (cutCell) amr.lattice = cd.lattice();
                else if (cd.hasSolids())
                    amr.solidAt = [&cd](Real x, Real y) { return cd.solidAt(x, y); };
                rc = runCase(amr, cd, cfg, dyn);
            }
        } else if (backend == "hybrid") {
            MetalContext ctx;
            if (cutCell && twoLevel) {
                AmrGpuCut amr(ctx, cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly,
                              acfg);
                wireGpu(amr);
                amr.momentFn = momentFn;
                amr.lattice = cd.lattice();
                rc = runCase(amr, cd, cfg);
            } else if (cutCell) {
                AmrGpuMLCut amr(ctx, cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly,
                                acfg);
                wireGpu(amr);
                wireSpecies(amr);
                amr.ghostsCopyOrData = cd.ghostsCopyOrData();
                wireInject(amr);
                if (bodyPath) {
                    amr.bodiesAt = bodiesAt;
                    amr.bodyWalls = cd.wallOfBodies();
                }
                else amr.momentFn = momentFn;
                amr.lattice = cd.lattice();
                rc = runCase(amr, cd, cfg, dyn);
            } else if (twoLevel) {
                AmrGpu amr(ctx, cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, acfg);
                wireGpu(amr);
                if (cd.hasSolids())
                    amr.solidAt = [&cd](Real x, Real y) { return cd.solidAt(x, y); };
                rc = runCase(amr, cd, cfg);
            } else {
                AmrGpuML amr(ctx, cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly,
                             acfg);
                wireGpu(amr);
                wireSpecies(amr);
                if (cd.hasSolids())
                    amr.solidAt = [&cd](Real x, Real y) { return cd.solidAt(x, y); };
                rc = runCase(amr, cd, cfg);
            }
        } else {
            throw std::runtime_error("unknown backend: " + backend +
                                     " (expected cpu | hybrid)");
        }
        warnUnusedKeys(cfg);
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
