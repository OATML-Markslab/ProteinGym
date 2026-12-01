// CALVADOS-2 Coarse-Grained IDP Langevin Simulator + Zwanzig Boltzmann Reweighting Engine
// Exact force field from Tesei et al. (PNAS 2021) & Tesei & Lindorff-Larsen (Open Res. Europe 2023).
// Units: length = nm, mass = Da (g/mol), energy = kJ/mol, time = ps.
// Default thread cap <= 4 for predictable multi-core CPU usage.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

struct ResParam {
    double mw;
    double lam;
    double sig;
    double q;
};

struct Vec3 {
    double x, y, z;
};

static constexpr double PI = 3.14159265358979323846;
static constexpr double GAS_CONSTANT = 8.3145;          // J/(mol*K)
static constexpr double ELEM_CHARGE = 1.6021766;        // 1e-19 C
static constexpr double VAC_PERM = 8.854188;            // 1e-12 F/m
static constexpr double AVOGADRO = 6.02214076;          // 1e23 /mol
static constexpr double EPS_LJ = 0.2 * 4.184;           // 0.8368 kJ/mol
static constexpr double K_BOND = 8033.0;                // kJ/(mol*nm^2)
static constexpr double R0_BOND = 0.38;                 // nm
static constexpr double RC_AH = 2.0;                    // nm (CALVADOS-2)
static constexpr double RC_AH2 = RC_AH * RC_AH;
static constexpr double RC_YU = 4.0;                    // nm (CALVADOS-2)
static constexpr double RC_YU2 = RC_YU * RC_YU;
static constexpr double TWO_SIXTH = 1.1224620483093729814; // 2^(1/6)

// Exact CALVADOS-2 residue parameters (KULL-Centre/CALVADOS residues.csv)
static std::unordered_map<char, ResParam> make_calvados2_table() {
    return {
        {'R', {156.19, 0.730762476752, 0.656,  1.0}},
        {'D', {115.09, 0.041604048061, 0.558, -1.0}},
        {'N', {114.10, 0.425585900979, 0.568,  0.0}},
        {'E', {129.11, 0.000693546096, 0.592, -1.0}},
        {'K', {128.17, 0.179021173899, 0.636,  1.0}},
        {'H', {137.14, 0.466366729056, 0.608,  0.0}},
        {'Q', {128.13, 0.393431855106, 0.602,  0.0}},
        {'S', { 87.08, 0.462541681161, 0.518,  0.0}},
        {'C', {103.14, 0.561543509914, 0.548,  0.0}},
        {'G', { 57.05, 0.705884373367, 0.450,  0.0}},
        {'T', {101.11, 0.371316297627, 0.562,  0.0}},
        {'A', { 71.07, 0.274329796904, 0.504,  0.0}},
        {'M', {131.20, 0.530848113434, 0.618,  0.0}},
        {'Y', {163.18, 0.977461144934, 0.646,  0.0}},
        {'V', { 99.13, 0.208376960817, 0.586,  0.0}},
        {'W', {186.22, 0.989376474037, 0.678,  0.0}},
        {'L', {113.16, 0.644000500778, 0.618,  0.0}},
        {'I', {113.16, 0.542362361067, 0.618,  0.0}},
        {'P', { 97.12, 0.359312657636, 0.556,  0.0}},
        {'F', {147.18, 0.867235898206, 0.636,  0.0}},
    };
}

struct ChainModel {
    int N = 0;
    double temp = 298.0;
    double pH = 7.4;
    double ionic = 0.15;
    double RT = 0.0;
    double eps_yu = 0.0;
    double kappa = 0.0;
    double yu_shift = 0.0;
    std::string seq;
    std::vector<double> mw, inv_mw, lam, sig, q;
    double total_mw = 0.0;

    // Precomputed pair tables for speed (N x N) + charged residue index list
    std::vector<double> sig_ij, lam_ij, rwca2_ij, ah_shift_ij, qq_eps_ij;
    std::vector<int> charged_idx;

    void init(const std::string& sequence, double T, double ph, double ion,
              const std::unordered_map<char, ResParam>& tbl) {
        seq = sequence;
        N = static_cast<int>(seq.size());
        temp = T;
        pH = ph;
        ionic = ion;
        RT = GAS_CONSTANT * temp * 1e-3;
        double epsw = 5321.0 / temp + 233.76 - 0.9297 * temp
                    + 0.1417e-2 * temp * temp - 0.8292e-6 * temp * temp * temp;
        double lB = (ELEM_CHARGE * ELEM_CHARGE) / (4.0 * PI * VAC_PERM * epsw)
                  * AVOGADRO * 1000.0 / RT;
        eps_yu = lB * RT;
        kappa = std::sqrt(8.0 * PI * lB * ionic * AVOGADRO / 10.0);
        yu_shift = std::exp(-kappa * RC_YU) / RC_YU;

        double q_his = 1.0 / (1.0 + std::pow(10.0, pH - 6.0));
        mw.resize(N); inv_mw.resize(N); lam.resize(N); sig.resize(N); q.resize(N);
        total_mw = 0.0;
        for (int i = 0; i < N; ++i) {
            auto it = tbl.find(seq[i]);
            if (it == tbl.end()) {
                std::cerr << "Unknown AA: " << seq[i] << "\n";
                std::exit(1);
            }
            mw[i] = it->second.mw;
            lam[i] = it->second.lam;
            sig[i] = it->second.sig;
            q[i] = (seq[i] == 'H') ? q_his : it->second.q;
        }
        // Terminal charges and masses per CALVADOS-2
        q[0] += 1.0;
        mw[0] += 2.0;
        q[N - 1] -= 1.0;
        mw[N - 1] += 16.0;
        charged_idx.clear();
        for (int i = 0; i < N; ++i) {
            inv_mw[i] = 1.0 / mw[i];
            total_mw += mw[i];
            if (std::abs(q[i]) > 1e-12) charged_idx.push_back(i);
        }

        sig_ij.resize(N * N);
        lam_ij.resize(N * N);
        rwca2_ij.resize(N * N);
        ah_shift_ij.resize(N * N);
        qq_eps_ij.resize(N * N);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                double s = 0.5 * (sig[i] + sig[j]);
                double l = 0.5 * (lam[i] + lam[j]);
                double sr = s / RC_AH;
                double sr2 = sr * sr;
                double sr6 = sr2 * sr2 * sr2;
                int idx = i * N + j;
                sig_ij[idx] = s;
                lam_ij[idx] = l;
                double rwca = TWO_SIXTH * s;
                rwca2_ij[idx] = rwca * rwca;
                ah_shift_ij[idx] = sr6 * sr6 - sr6;
                qq_eps_ij[idx] = q[i] * q[j] * eps_yu;
            }
        }
    }
};

// Evaluate Ashbaugh-Hatch + Debye-Huckel pair energy for a pair at distance r
static inline double pair_energy_ah(double r2, double s, double l, double rwca2, double shift) {
    if (r2 >= RC_AH2) return 0.0;
    double inv_r2 = 1.0 / r2;
    double sr2 = (s * s) * inv_r2;
    double sr6 = sr2 * sr2 * sr2;
    double sr12 = sr6 * sr6;
    if (r2 <= rwca2) {
        return EPS_LJ * (4.0 * (sr12 - sr6 - l * shift) + (1.0 - l));
    } else {
        return EPS_LJ * (4.0 * l * (sr12 - sr6 - shift));
    }
}

static inline double pair_energy_dh(double r, double r2, double qq_eps, double kappa, double yu_shift) {
    if (qq_eps == 0.0 || r2 >= RC_YU2) return 0.0;
    return qq_eps * (std::exp(-kappa * r) / r - yu_shift);
}

struct NeighborList {
    static constexpr double SKIN = 0.8; // nm
    static constexpr double RL = RC_AH + SKIN;
    static constexpr double RL2 = RL * RL;
    static constexpr double MAX_DISP2 = (0.5 * SKIN) * (0.5 * SKIN);
    std::vector<int> head;
    std::vector<int> pairs_j;
    std::vector<Vec3> ref_pos;
    bool initialized = false;

    void build(int N, const std::vector<Vec3>& pos) {
        head.assign(N + 1, 0);
        pairs_j.clear();
        for (int i = 0; i < N; ++i) {
            head[i] = static_cast<int>(pairs_j.size());
            const double xi = pos[i].x, yi = pos[i].y, zi = pos[i].z;
            for (int j = i + 2; j < N; ++j) {
                double dx = xi - pos[j].x;
                double dy = yi - pos[j].y;
                double dz = zi - pos[j].z;
                if (dx * dx + dy * dy + dz * dz < RL2) {
                    pairs_j.push_back(j);
                }
            }
        }
        head[N] = static_cast<int>(pairs_j.size());
        ref_pos = pos;
        initialized = true;
    }

    void update_if_needed(int N, const std::vector<Vec3>& pos) {
        if (!initialized) { build(N, pos); return; }
        for (int i = 0; i < N; ++i) {
            double dx = pos[i].x - ref_pos[i].x;
            double dy = pos[i].y - ref_pos[i].y;
            double dz = pos[i].z - ref_pos[i].z;
            if (dx * dx + dy * dy + dz * dz >= MAX_DISP2) {
                build(N, pos);
                return;
            }
        }
    }
};

static void compute_forces(const ChainModel& m, const std::vector<Vec3>& pos,
                           std::vector<Vec3>& force, NeighborList* nlist = nullptr) {
    const int N = m.N;
    for (int i = 0; i < N; ++i) {
        force[i] = {0.0, 0.0, 0.0};
    }
    // Harmonic bonds between i and i+1
    for (int i = 0; i < N - 1; ++i) {
        double dx = pos[i + 1].x - pos[i].x;
        double dy = pos[i + 1].y - pos[i].y;
        double dz = pos[i + 1].z - pos[i].z;
        double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        double f_over_r = K_BOND * (r - R0_BOND) / r; // force on i towards i+1
        double fx = f_over_r * dx;
        double fy = f_over_r * dy;
        double fz = f_over_r * dz;
        force[i].x += fx;     force[i].y += fy;     force[i].z += fz;
        force[i + 1].x -= fx; force[i + 1].y -= fy; force[i + 1].z -= fz;
    }
    // Non-bonded Ashbaugh-Hatch pairs (|i - j| >= 2, bond exclusion per CALVADOS-2, rc = 2.0 nm)
    if (nlist && N >= 90) {
        nlist->update_if_needed(N, pos);
        for (int i = 0; i < N - 2; ++i) {
            const double xi = pos[i].x, yi = pos[i].y, zi = pos[i].z;
            double fxi = 0.0, fyi = 0.0, fzi = 0.0;
            const int row = i * N;
            const int end_k = nlist->head[i + 1];
            for (int k = nlist->head[i]; k < end_k; ++k) {
                int j = nlist->pairs_j[k];
                double dx = xi - pos[j].x;
                double dy = yi - pos[j].y;
                double dz = zi - pos[j].z;
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= RC_AH2) continue;
                const int idx = row + j;
                double inv_r2 = 1.0 / r2;
                double s = m.sig_ij[idx];
                double sr2 = (s * s) * inv_r2;
                double sr6 = sr2 * sr2 * sr2;
                double sr12 = sr6 * sr6;
                double scale = (r2 <= m.rwca2_ij[idx]) ? 1.0 : m.lam_ij[idx];
                double f_over_r = 24.0 * EPS_LJ * scale * inv_r2 * (2.0 * sr12 - sr6);
                double fx = f_over_r * dx;
                double fy = f_over_r * dy;
                double fz = f_over_r * dz;
                fxi += fx; fyi += fy; fzi += fz;
                force[j].x -= fx; force[j].y -= fy; force[j].z -= fz;
            }
            force[i].x += fxi; force[i].y += fyi; force[i].z += fzi;
        }
    } else {
        for (int i = 0; i < N - 2; ++i) {
            const double xi = pos[i].x, yi = pos[i].y, zi = pos[i].z;
            double fxi = 0.0, fyi = 0.0, fzi = 0.0;
            const int row = i * N;
            for (int j = i + 2; j < N; ++j) {
                double dx = xi - pos[j].x;
                double dy = yi - pos[j].y;
                double dz = zi - pos[j].z;
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= RC_AH2) continue;
                const int idx = row + j;
                double inv_r2 = 1.0 / r2;
                double s = m.sig_ij[idx];
                double sr2 = (s * s) * inv_r2;
                double sr6 = sr2 * sr2 * sr2;
                double sr12 = sr6 * sr6;
                double scale = (r2 <= m.rwca2_ij[idx]) ? 1.0 : m.lam_ij[idx];
                double f_over_r = 24.0 * EPS_LJ * scale * inv_r2 * (2.0 * sr12 - sr6);
                double fx = f_over_r * dx;
                double fy = f_over_r * dy;
                double fz = f_over_r * dz;
                fxi += fx; fyi += fy; fzi += fz;
                force[j].x -= fx; force[j].y -= fy; force[j].z -= fz;
            }
            force[i].x += fxi; force[i].y += fyi; force[i].z += fzi;
        }
    }
    // Non-bonded Debye-Huckel Yukawa pairs (only over charged residues, |i - j| >= 2, rc = 4.0 nm)
    const double kappa = m.kappa;
    const int nq = static_cast<int>(m.charged_idx.size());
    for (int a = 0; a < nq; ++a) {
        int i = m.charged_idx[a];
        const double xi = pos[i].x, yi = pos[i].y, zi = pos[i].z;
        double fxi = 0.0, fyi = 0.0, fzi = 0.0;
        const int row = i * N;
        for (int b = a + 1; b < nq; ++b) {
            int j = m.charged_idx[b];
            if (j - i <= 1) continue;
            double dx = xi - pos[j].x;
            double dy = yi - pos[j].y;
            double dz = zi - pos[j].z;
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= RC_YU2) continue;
            double r = std::sqrt(r2);
            double inv_r = 1.0 / r;
            double f_over_r = m.qq_eps_ij[row + j] * std::exp(-kappa * r) * (kappa * r + 1.0) * inv_r * inv_r * inv_r;
            double fx = f_over_r * dx;
            double fy = f_over_r * dy;
            double fz = f_over_r * dz;
            fxi += fx; fyi += fy; fzi += fz;
            force[j].x -= fx; force[j].y -= fy; force[j].z -= fz;
        }
        force[i].x += fxi; force[i].y += fyi; force[i].z += fzi;
    }
}

static double calc_rg2(const ChainModel& m, const std::vector<Vec3>& pos) {
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int i = 0; i < m.N; ++i) {
        cx += m.mw[i] * pos[i].x;
        cy += m.mw[i] * pos[i].y;
        cz += m.mw[i] * pos[i].z;
    }
    cx /= m.total_mw; cy /= m.total_mw; cz /= m.total_mw;
    double rg2 = 0.0;
    for (int i = 0; i < m.N; ++i) {
        double dx = pos[i].x - cx;
        double dy = pos[i].y - cy;
        double dz = pos[i].z - cz;
        rg2 += m.mw[i] * (dx * dx + dy * dy + dz * dz);
    }
    return rg2 / m.total_mw;
}

struct SimResult {
    double rg_rms = 0.0;       // sqrt(<Rg^2>) (SAXS observable)
    double rg_mean = 0.0;      // <Rg>
    double rg_se = 0.0;        // block-averaged standard error of rg_rms
    double ree_rms = 0.0;      // sqrt(<Ree^2>)
    double nu_est = 0.0;       // internal scaling exponent
    int n_frames = 0;
};

// Run BAOAB Langevin dynamics. Optionally record sampled frames.
static SimResult run_langevin(
    const ChainModel& m,
    int n_eq_steps,
    int n_prod_steps,
    int save_stride,
    uint64_t seed,
    std::vector<std::vector<Vec3>>* out_frames = nullptr,
    std::vector<double>* out_rg = nullptr
) {
    const int N = m.N;
    std::vector<Vec3> pos(N), vel(N), force(N);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    // Initialize clash-free self-avoiding random walk (r_ij >= 0.65 nm for all |i-j| >= 2)
    // Starts directly in the equilibrium Flory coil regime even for N=441 (eliminates rod collapse lag!)
    bool saw_ok = false;
    for (int attempt = 0; attempt < 20 && !saw_ok; ++attempt) {
        pos[0] = {0.0, 0.0, 0.0};
        saw_ok = true;
        for (int i = 1; i < N; ++i) {
            bool placed = false;
            for (int trial = 0; trial < 80; ++trial) {
                double cos_t = 2.0 * unif(rng) - 1.0;
                double sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
                double phi = 2.0 * PI * unif(rng);
                Vec3 cand = {
                    pos[i - 1].x + R0_BOND * sin_t * std::cos(phi),
                    pos[i - 1].y + R0_BOND * sin_t * std::sin(phi),
                    pos[i - 1].z + R0_BOND * cos_t
                };
                bool clash = false;
                for (int j = 0; j < i - 1; ++j) {
                    double dx = cand.x - pos[j].x;
                    double dy = cand.y - pos[j].y;
                    double dz = cand.z - pos[j].z;
                    if (dx * dx + dy * dy + dz * dz < 0.4225) { // 0.65^2 nm^2
                        clash = true;
                        break;
                    }
                }
                if (!clash) {
                    pos[i] = cand;
                    placed = true;
                    break;
                }
            }
            if (!placed) { saw_ok = false; break; }
        }
    }
    if (!saw_ok) {
        for (int i = 0; i < N; ++i) {
            pos[i] = {0.01 * std::sin(i * 1.1), 0.01 * std::cos(i * 1.1), (i - 0.5 * N) * R0_BOND};
        }
    }
    // Maxwell-Boltzmann initial velocities
    for (int i = 0; i < N; ++i) {
        double s = std::sqrt(m.RT * m.inv_mw[i]);
        vel[i] = {s * norm(rng), s * norm(rng), s * norm(rng)};
    }

    NeighborList nlist;
    auto integrate_phase = [&](int steps, double dt, double gamma, bool record,
                               std::vector<double>& rg2_list, std::vector<double>& rg_list,
                               std::vector<double>& ree2_list) {
        const double half_dt = 0.5 * dt;
        const double c1 = std::exp(-gamma * dt);
        const double c2_pref = std::sqrt((1.0 - c1 * c1) * m.RT);
        std::vector<double> c2(N);
        for (int i = 0; i < N; ++i) c2[i] = c2_pref * std::sqrt(m.inv_mw[i]);

        compute_forces(m, pos, force, &nlist);
        for (int step = 1; step <= steps; ++step) {
            // B: half velocity kick
            for (int i = 0; i < N; ++i) {
                double h = half_dt * m.inv_mw[i];
                vel[i].x += h * force[i].x;
                vel[i].y += h * force[i].y;
                vel[i].z += h * force[i].z;
            }
            // A: half position drift
            for (int i = 0; i < N; ++i) {
                pos[i].x += half_dt * vel[i].x;
                pos[i].y += half_dt * vel[i].y;
                pos[i].z += half_dt * vel[i].z;
            }
            // O: Ornstein-Uhlenbeck thermostat
            for (int i = 0; i < N; ++i) {
                double s = c2[i];
                vel[i].x = c1 * vel[i].x + s * norm(rng);
                vel[i].y = c1 * vel[i].y + s * norm(rng);
                vel[i].z = c1 * vel[i].z + s * norm(rng);
            }
            // A: half position drift
            for (int i = 0; i < N; ++i) {
                pos[i].x += half_dt * vel[i].x;
                pos[i].y += half_dt * vel[i].y;
                pos[i].z += half_dt * vel[i].z;
            }
            // Recompute forces
            compute_forces(m, pos, force, &nlist);
            // B: half velocity kick
            for (int i = 0; i < N; ++i) {
                double h = half_dt * m.inv_mw[i];
                vel[i].x += h * force[i].x;
                vel[i].y += h * force[i].y;
                vel[i].z += h * force[i].z;
            }

            if (record && (step % save_stride == 0)) {
                double rg2 = calc_rg2(m, pos);
                double rg = std::sqrt(rg2);
                rg2_list.push_back(rg2);
                rg_list.push_back(rg);
                double dx = pos[N - 1].x - pos[0].x;
                double dy = pos[N - 1].y - pos[0].y;
                double dz = pos[N - 1].z - pos[0].z;
                ree2_list.push_back(dx * dx + dy * dy + dz * dz);
                if (out_frames) out_frames->push_back(pos);
                if (out_rg) out_rg->push_back(rg);
            }
        }
    };

    std::vector<double> rg2_list, rg_list, ree2_list;
    // Soft equilibration at dt = 0.005 ps with strong damping, then regular equilibration at dt = 0.01 ps
    integrate_phase(std::min(5000, n_eq_steps / 2), 0.005, 0.1, false, rg2_list, rg_list, ree2_list);
    integrate_phase(n_eq_steps, 0.01, 0.01, false, rg2_list, rg_list, ree2_list);
    // Production: dt = 0.01 ps, gamma = 0.01 ps^-1 (exact CALVADOS-2 HOOMD gamma_i = m_i / 100)
    integrate_phase(n_prod_steps, 0.01, 0.01, true, rg2_list, rg_list, ree2_list);

    SimResult res;
    res.n_frames = static_cast<int>(rg2_list.size());
    if (res.n_frames == 0) return res;
    double mean_rg2 = std::accumulate(rg2_list.begin(), rg2_list.end(), 0.0) / res.n_frames;
    double mean_rg = std::accumulate(rg_list.begin(), rg_list.end(), 0.0) / res.n_frames;
    double mean_ree2 = std::accumulate(ree2_list.begin(), ree2_list.end(), 0.0) / res.n_frames;
    res.rg_rms = std::sqrt(mean_rg2);
    res.rg_mean = mean_rg;
    res.ree_rms = std::sqrt(mean_ree2);

    // 5-block standard error
    int n_blocks = 5;
    int bsz = res.n_frames / n_blocks;
    if (bsz > 1) {
        std::vector<double> brg(n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            double s = 0.0;
            for (int k = 0; k < bsz; ++k) s += rg2_list[b * bsz + k];
            brg[b] = std::sqrt(s / bsz);
        }
        double bm = std::accumulate(brg.begin(), brg.end(), 0.0) / n_blocks;
        double var = 0.0;
        for (double v : brg) var += (v - bm) * (v - bm);
        res.rg_se = std::sqrt(var / (n_blocks * (n_blocks - 1)));
    }
    return res;
}

struct ProteinJob {
    std::string name;
    std::string seq;
    double temp;
    double pH;
    double ionic;
    double exp_rg;
    double exp_rg_err;
};

static int cmd_batch_rg(const std::string& in_path, const std::string& out_path,
                        int n_threads, int base_steps, int eq_steps, int save_stride, int n_replicas) {
    auto tbl = make_calvados2_table();
    std::ifstream fin(in_path);
    if (!fin) { std::cerr << "Cannot open " << in_path << "\n"; return 1; }
    std::vector<ProteinJob> jobs;
    std::string line;
    std::getline(fin, line); // header
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        ProteinJob j;
        std::string f;
        std::getline(ss, j.name, '\t');
        std::getline(ss, j.seq, '\t');
        std::getline(ss, f, '\t'); j.temp = std::stod(f);
        std::getline(ss, f, '\t'); j.pH = std::stod(f);
        std::getline(ss, f, '\t'); j.ionic = std::stod(f);
        std::getline(ss, f, '\t'); j.exp_rg = std::stod(f);
        std::getline(ss, f, '\t'); j.exp_rg_err = std::stod(f);
        jobs.push_back(j);
    }

    int threads = std::max(1, std::min(4, n_threads)); // Strict <= 4 CPU cap!
    std::vector<SimResult> results(jobs.size());
    std::atomic<size_t> next_idx{0};
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        while (true) {
            size_t idx = next_idx.fetch_add(1);
            if (idx >= jobs.size()) break;
            const auto& j = jobs[idx];
            ChainModel m;
            m.init(j.seq, j.temp, j.pH, j.ionic, tbl);
            // Give longer chains adequate Rouse relaxation steps
            int prod = base_steps;
            int eq_use = eq_steps;
            if (m.N > 250) {
                prod = std::max(base_steps, 600000);
                eq_use = std::max(eq_steps, 120000);
            }
            double sum_rg2 = 0.0, sum_rg = 0.0, sum_ree2 = 0.0;
            std::vector<double> rep_rgs;
            int total_frames = 0;
            for (int r = 0; r < n_replicas; ++r) {
                uint64_t seed = 1337ULL + idx * 97ULL + r * 100003ULL;
                SimResult sr = run_langevin(m, eq_use, prod, save_stride, seed);
                sum_rg2 += sr.rg_rms * sr.rg_rms * sr.n_frames;
                sum_rg += sr.rg_mean * sr.n_frames;
                sum_ree2 += sr.ree_rms * sr.ree_rms * sr.n_frames;
                total_frames += sr.n_frames;
                rep_rgs.push_back(sr.rg_rms);
            }
            SimResult agg;
            agg.rg_rms = std::sqrt(sum_rg2 / total_frames);
            agg.rg_mean = sum_rg / total_frames;
            agg.ree_rms = std::sqrt(sum_ree2 / total_frames);
            agg.n_frames = total_frames;
            if (n_replicas > 1) {
                double rm = std::accumulate(rep_rgs.begin(), rep_rgs.end(), 0.0) / n_replicas;
                double v = 0.0;
                for (double x : rep_rgs) v += (x - rm) * (x - rm);
                agg.rg_se = std::sqrt(v / (n_replicas * (n_replicas - 1)));
            }
            results[idx] = agg;
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::ofstream fout(out_path);
    fout << "name\tlength\texp_rg_nm\texp_rg_err_nm\tsim_rg_rms_nm\tsim_rg_mean_nm\tsim_rg_se_nm\tsim_ree_rms_nm\tn_frames\n";
    for (size_t i = 0; i < jobs.size(); ++i) {
        fout << jobs[i].name << "\t" << jobs[i].seq.size() << "\t"
             << std::fixed << std::setprecision(4)
             << jobs[i].exp_rg << "\t" << jobs[i].exp_rg_err << "\t"
             << results[i].rg_rms << "\t" << results[i].rg_mean << "\t"
             << results[i].rg_se << "\t" << results[i].ree_rms << "\t"
             << results[i].n_frames << "\n";
    }
    std::cerr << "[batch-rg] Simulated " << jobs.size() << " IDPs (" << n_replicas
              << " replicas each) on " << threads << " threads in "
              << std::fixed << std::setprecision(2) << elapsed << " s\n";
    return 0;
}

// Parse mutant string like "E22G" or "A2E:A21E" (1-indexed within wt_seq)
struct MutSpec {
    std::string label;
    std::vector<std::pair<int, char>> subs; // (0-based pos, new_aa)
};

// Zwanzig Boltzmann reweighting on converged WT CALVADOS-2 ensemble
static int cmd_fep_mutants(const std::string& wt_seq, double temp, double pH, double ionic,
                           const std::string& mut_in_path, const std::string& out_path,
                           int n_threads, int steps_per_rep, int eq_steps, int save_stride, int n_replicas) {
    auto tbl = make_calvados2_table();
    ChainModel wt;
    wt.init(wt_seq, temp, pH, ionic, tbl);
    const int N = wt.N;
    const int threads = std::max(1, std::min(4, n_threads)); // Strict <= 4 CPU cap!

    auto t0 = std::chrono::steady_clock::now();
    // 1. Sample WT ensemble across n_replicas in parallel (<= 4 threads)
    std::vector<std::vector<std::vector<Vec3>>> rep_frames(n_replicas);
    std::vector<std::vector<double>> rep_rgs(n_replicas);
    {
        std::atomic<int> next_r{0};
        auto rep_worker = [&]() {
            while (true) {
                int r = next_r.fetch_add(1);
                if (r >= n_replicas) break;
                uint64_t seed = 424242ULL + r * 7919ULL;
                run_langevin(wt, eq_steps, steps_per_rep, save_stride, seed, &rep_frames[r], &rep_rgs[r]);
            }
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < std::min(threads, n_replicas); ++t) pool.emplace_back(rep_worker);
        for (auto& th : pool) th.join();
    }

    std::vector<std::vector<Vec3>> frames;
    std::vector<double> rgs;
    for (int r = 0; r < n_replicas; ++r) {
        for (auto& f : rep_frames[r]) frames.push_back(std::move(f));
        for (double x : rep_rgs[r]) rgs.push_back(x);
    }
    const int M = static_cast<int>(frames.size());
    double wt_rg_mean = std::accumulate(rgs.begin(), rgs.end(), 0.0) / M;
    double wt_rg2_mean = 0.0;
    for (double x : rgs) wt_rg2_mean += x * x;
    wt_rg2_mean /= M;

    // Precompute per-frame distance matrices (M * N * N float) & residue contact counts (r < 0.8 nm, |i-j| >= 3)
    // For N <= 140 and M <= 4000, M*N*N is manageable OR even faster: compute directly from coordinates per site!
    // Wait: computing per-site single-mutation deltaU across all 20 AAs at every position i takes only N * 20 * M * N ops!
    // Look: N=140 -> 140*20*4000*140 = 1.5e9 ops (~0.3s in C++!), and for double mutants we ONLY add the single-pair cross-term (i,j)!
    // THAT IS EXACT! Because U is pairwise-additive:
    //   dU(i->a, j->b) = dU(i->a) + dU(j->b) + [u(a,b; r_ij) - u(a,wt_j; r_ij) - u(wt_i,b; r_ij) + u(wt_i,wt_j; r_ij)]
    // Wait: that means we can evaluate ALL 14,811 A4 mutants (singles + doubles!) EXACTLY across 4,000 frames in < 1 second!!

    // Map 20 standard AAs to 0..19
    const std::string AA20 = "ACDEFGHIKLMNPQRSTVWY";
    int aa_idx[256];
    std::fill(std::begin(aa_idx), std::end(aa_idx), -1);
    for (int a = 0; a < 20; ++a) aa_idx[(unsigned char)AA20[a]] = a;

    // Precompute per-AA (sigma, lambda, q) for interior; handle N/C terminal charge offsets per position i
    double q_his = 1.0 / (1.0 + std::pow(10.0, pH - 6.0));
    double aa_sig[20], aa_lam[20], aa_q[20];
    for (int a = 0; a < 20; ++a) {
        const auto& p = tbl.at(AA20[a]);
        aa_sig[a] = p.sig;
        aa_lam[a] = p.lam;
        aa_q[a] = (AA20[a] == 'H') ? q_his : p.q;
    }

    auto pair_u_ah = [&](double r2, double si, double li, double sj, double lj) -> double {
        if (r2 >= RC_AH2) return 0.0;
        double s = 0.5 * (si + sj);
        double l = 0.5 * (li + lj);
        double sr = s / RC_AH;
        double sr2 = sr * sr;
        double sr6 = sr2 * sr2 * sr2;
        double shift = sr6 * sr6 - sr6;
        double rwca2 = (TWO_SIXTH * s) * (TWO_SIXTH * s);
        return pair_energy_ah(r2, s, l, rwca2, shift);
    };

    // Precompute single-site perturbation trajectories:
    // dU_ah_site[(i * 20 + a) * M + f] and dU_dh_site[(i * 20 + a) * M + f]
    // Also compute WT contact density & WT interaction energy per residue i
    std::vector<float> dU_ah_site((size_t)N * 20 * M, 0.0f);
    std::vector<float> dU_dh_site((size_t)N * 20 * M, 0.0f);
    std::vector<double> wt_contacts(N, 0.0);
    std::vector<double> wt_u_ah_res(N, 0.0);
    std::vector<double> wt_u_dh_res(N, 0.0);

    {
        std::atomic<int> next_i{0};
        auto site_worker = [&]() {
            while (true) {
                int i = next_i.fetch_add(1);
                if (i >= N) break;
                double term_q = (i == 0 ? 1.0 : 0.0) + (i == N - 1 ? -1.0 : 0.0);
                double wt_si = wt.sig[i], wt_li = wt.lam[i], wt_qi = wt.q[i];
                double c_sum = 0.0, uah_sum = 0.0, udh_sum = 0.0;

                for (int f = 0; f < M; ++f) {
                    const auto& pos = frames[f];
                    const double xi = pos[i].x, yi = pos[i].y, zi = pos[i].z;
                    double du_ah_loc[20] = {0};
                    double du_dh_loc[20] = {0};

                    for (int j = 0; j < N; ++j) {
                        if (std::abs(i - j) <= 1) continue; // exclude self & bonded neighbors
                        double dx = xi - pos[j].x;
                        double dy = yi - pos[j].y;
                        double dz = zi - pos[j].z;
                        double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 >= RC_YU2) continue;

                        if (r2 < 0.64 && std::abs(i - j) >= 3) c_sum += 1.0; // r < 0.8 nm contact

                        double sj = wt.sig[j], lj = wt.lam[j], qj = wt.q[j];
                        if (r2 < RC_AH2) {
                            double u0 = pair_u_ah(r2, wt_si, wt_li, sj, lj);
                            uah_sum += u0;
                            for (int a = 0; a < 20; ++a) {
                                du_ah_loc[a] += pair_u_ah(r2, aa_sig[a], aa_lam[a], sj, lj) - u0;
                            }
                        }
                        if (qj != 0.0) {
                            double r = std::sqrt(r2);
                            double g = wt.eps_yu * (std::exp(-wt.kappa * r) / r - wt.yu_shift) * qj;
                            udh_sum += wt_qi * g;
                            for (int a = 0; a < 20; ++a) {
                                double qa = aa_q[a] + term_q;
                                du_dh_loc[a] += (qa - wt_qi) * g;
                            }
                        }
                    }
                    for (int a = 0; a < 20; ++a) {
                        dU_ah_site[((size_t)i * 20 + a) * M + f] = static_cast<float>(du_ah_loc[a]);
                        dU_dh_site[((size_t)i * 20 + a) * M + f] = static_cast<float>(du_dh_loc[a]);
                    }
                }
                wt_contacts[i] = c_sum / M;
                wt_u_ah_res[i] = uah_sum / M;
                wt_u_dh_res[i] = udh_sum / M;
            }
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(site_worker);
        for (auto& th : pool) th.join();
    }

    auto t1 = std::chrono::steady_clock::now();

    // Read mutant list
    std::ifstream fin(mut_in_path);
    if (!fin) { std::cerr << "Cannot open " << mut_in_path << "\n"; return 1; }
    std::vector<MutSpec> muts;
    std::string line;
    std::getline(fin, line); // header: label\tsubs  (subs like "0:A;21:G")
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        MutSpec ms;
        std::string subs_str;
        std::getline(ss, ms.label, '\t');
        std::getline(ss, subs_str, '\t');
        std::stringstream s2(subs_str);
        std::string tok;
        while (std::getline(s2, tok, ';')) {
            if (tok.empty()) continue;
            auto colon = tok.find(':');
            int pos0 = std::stoi(tok.substr(0, colon));
            char new_aa = tok[colon + 1];
            ms.subs.push_back({pos0, new_aa});
        }
        muts.push_back(std::move(ms));
    }

    struct MutOut {
        double dF_mono = 0.0;
        double dU_mean = 0.0;
        double dU_ah = 0.0;
        double dU_dh = 0.0;
        double dRg_reweight = 0.0;
        double dRg_lin = 0.0;
        double dU_pair_cross = 0.0;
        double ess_frac = 0.0;
        double wt_contact_sum = 0.0;
        double wt_uah_sum = 0.0;
        double wt_udh_sum = 0.0;
    };
    std::vector<MutOut> outs(muts.size());
    const double beta = 1.0 / wt.RT;

    {
        std::atomic<size_t> next_m{0};
        auto mut_worker = [&]() {
            std::vector<double> dU_tot(M);
            while (true) {
                size_t idx = next_m.fetch_add(1);
                if (idx >= muts.size()) break;
                const auto& ms = muts[idx];
                double sum_ah = 0.0, sum_dh = 0.0, sum_pair = 0.0;
                double wt_c = 0.0, wt_ua = 0.0, wt_ud = 0.0;

                for (const auto& [p, ch] : ms.subs) {
                    wt_c += wt_contacts[p];
                    wt_ua += wt_u_ah_res[p];
                    wt_ud += wt_u_dh_res[p];
                }

                // Sum single-site terms
                std::fill(dU_tot.begin(), dU_tot.end(), 0.0);
                for (const auto& [p, ch] : ms.subs) {
                    int a = aa_idx[(unsigned char)ch];
                    const float* pah = &dU_ah_site[((size_t)p * 20 + a) * M];
                    const float* pdh = &dU_dh_site[((size_t)p * 20 + a) * M];
                    for (int f = 0; f < M; ++f) {
                        double ua = pah[f];
                        double ud = pdh[f];
                        sum_ah += ua;
                        sum_dh += ud;
                        dU_tot[f] += ua + ud;
                    }
                }
                // Exact pairwise cross-term for multi-mutants (|p1 - p2| >= 2)
                for (size_t u = 0; u < ms.subs.size(); ++u) {
                    for (size_t v = u + 1; v < ms.subs.size(); ++v) {
                        int p1 = ms.subs[u].first, p2 = ms.subs[v].first;
                        if (std::abs(p1 - p2) <= 1) continue;
                        int a1 = aa_idx[(unsigned char)ms.subs[u].second];
                        int a2 = aa_idx[(unsigned char)ms.subs[v].second];
                        double tq1 = (p1 == 0 ? 1.0 : 0.0) + (p1 == N - 1 ? -1.0 : 0.0);
                        double tq2 = (p2 == 0 ? 1.0 : 0.0) + (p2 == N - 1 ? -1.0 : 0.0);
                        double s1 = aa_sig[a1], l1 = aa_lam[a1], q1 = aa_q[a1] + tq1;
                        double s2 = aa_sig[a2], l2 = aa_lam[a2], q2 = aa_q[a2] + tq2;
                        double ws1 = wt.sig[p1], wl1 = wt.lam[p1], wq1 = wt.q[p1];
                        double ws2 = wt.sig[p2], wl2 = wt.lam[p2], wq2 = wt.q[p2];
                        double dqq = (q1 - wq1) * (q2 - wq2);
                        for (int f = 0; f < M; ++f) {
                            const auto& pos = frames[f];
                            double dx = pos[p1].x - pos[p2].x;
                            double dy = pos[p1].y - pos[p2].y;
                            double dz = pos[p1].z - pos[p2].z;
                            double r2 = dx * dx + dy * dy + dz * dz;
                            double cross = 0.0;
                            if (r2 < RC_AH2) {
                                cross += pair_u_ah(r2, s1, l1, s2, l2)
                                       - pair_u_ah(r2, s1, l1, ws2, wl2)
                                       - pair_u_ah(r2, ws1, wl1, s2, l2)
                                       + pair_u_ah(r2, ws1, wl1, ws2, wl2);
                            }
                            if (dqq != 0.0 && r2 < RC_YU2) {
                                double r = std::sqrt(r2);
                                cross += dqq * wt.eps_yu * (std::exp(-wt.kappa * r) / r - wt.yu_shift);
                            }
                            dU_tot[f] += cross;
                            sum_pair += cross;
                        }
                    }
                }

                // Exact Zwanzig Boltzmann reweighting (log-sum-exp for stability)
                double min_bdu = std::numeric_limits<double>::infinity();
                double mean_du = 0.0;
                for (int f = 0; f < M; ++f) {
                    mean_du += dU_tot[f];
                    double bdu = beta * dU_tot[f];
                    if (bdu < min_bdu) min_bdu = bdu;
                }
                mean_du /= M;

                double sum_w = 0.0, sum_w2 = 0.0, sum_w_rg = 0.0, cov_rg_du = 0.0;
                for (int f = 0; f < M; ++f) {
                    double w = std::exp(-(beta * dU_tot[f] - min_bdu));
                    sum_w += w;
                    sum_w2 += w * w;
                    sum_w_rg += w * rgs[f];
                    cov_rg_du += (rgs[f] - wt_rg_mean) * (dU_tot[f] - mean_du);
                }
                cov_rg_du /= M;

                MutOut o;
                o.dF_mono = (min_bdu - std::log(sum_w / M)) / beta;
                o.dU_mean = mean_du;
                o.dU_ah = sum_ah / M;
                o.dU_dh = sum_dh / M;
                o.dU_pair_cross = sum_pair / M;
                o.dRg_reweight = (sum_w_rg / sum_w) - wt_rg_mean;
                o.dRg_lin = -beta * cov_rg_du;
                o.ess_frac = (sum_w * sum_w) / (M * sum_w2);
                o.wt_contact_sum = wt_c;
                o.wt_uah_sum = wt_ua;
                o.wt_udh_sum = wt_ud;
                outs[idx] = o;
            }
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(mut_worker);
        for (auto& th : pool) th.join();
    }

    auto t2 = std::chrono::steady_clock::now();
    std::ofstream fout(out_path);
    fout << "mutant\tdF_mono\tdU_mean\tdU_ah\tdU_dh\tdU_pair_cross\tdRg_reweight\tdRg_lin\tess_frac\twt_contact_sum\twt_uah_sum\twt_udh_sum\n";
    for (size_t i = 0; i < muts.size(); ++i) {
        const auto& o = outs[i];
        fout << muts[i].label << "\t"
             << std::fixed << std::setprecision(6)
             << o.dF_mono << "\t" << o.dU_mean << "\t" << o.dU_ah << "\t" << o.dU_dh << "\t"
             << o.dU_pair_cross << "\t" << o.dRg_reweight << "\t" << o.dRg_lin << "\t"
             << o.ess_frac << "\t" << o.wt_contact_sum << "\t" << o.wt_uah_sum << "\t" << o.wt_udh_sum << "\n";
    }
    std::cerr << "[fep-mutants] N=" << N << " M=" << M << " WT_Rg_rms=" << std::fixed << std::setprecision(4)
              << std::sqrt(wt_rg2_mean) << " nm | sim+site=" << std::setprecision(2)
              << std::chrono::duration<double>(t1 - t0).count() << "s | "
              << muts.size() << " mutants=" << std::chrono::duration<double>(t2 - t1).count() << "s\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  calvados2_sim batch-rg <in.tsv> <out.tsv> [threads=4] [steps=300000] [eq=40000] [stride=200] [reps=2]\n"
                  << "  calvados2_sim fep-mutants <wt_seq> <T> <pH> <ionic> <muts.tsv> <out.tsv> [threads=4] [steps=600000] [eq=50000] [stride=400] [reps=4]\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "batch-rg") {
        std::string in_p = argv[2], out_p = argv[3];
        int th = (argc > 4) ? std::stoi(argv[4]) : 4;
        int steps = (argc > 5) ? std::stoi(argv[5]) : 300000;
        int eq = (argc > 6) ? std::stoi(argv[6]) : 40000;
        int stride = (argc > 7) ? std::stoi(argv[7]) : 200;
        int reps = (argc > 8) ? std::stoi(argv[8]) : 2;
        return cmd_batch_rg(in_p, out_p, th, steps, eq, stride, reps);
    } else if (mode == "fep-mutants") {
        std::string wt = argv[2];
        double T = std::stod(argv[3]), pH = std::stod(argv[4]), ion = std::stod(argv[5]);
        std::string in_p = argv[6], out_p = argv[7];
        int th = (argc > 8) ? std::stoi(argv[8]) : 4;
        int steps = (argc > 9) ? std::stoi(argv[9]) : 600000;
        int eq = (argc > 10) ? std::stoi(argv[10]) : 50000;
        int stride = (argc > 11) ? std::stoi(argv[11]) : 400;
        int reps = (argc > 12) ? std::stoi(argv[12]) : 4;
        return cmd_fep_mutants(wt, T, pH, ion, in_p, out_p, th, steps, eq, stride, reps);
    }
    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
