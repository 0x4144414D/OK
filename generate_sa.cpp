/**
 * @file generate_sa.cpp
 * @brief Wysokowydajny generator spojnych grafow calkowitych w C++20 (OpenMP)
 *        oparty na hybrydowej metaheurystyce Symulowanego Wyzarzania (SA + Tabu + ILS).
 * @details Kluczowe rozwiazania algorytmiczne i inzynierskie:
 *          - Bezstertowa (POD) reprezentacja bitowa GraphBit z listami krawedzi O(1) w L1 cache
 *          - Wklesly potencjal poszukiwan L_{0.5} (sum sqrt(|lambda_i - round(lambda_i)|))
 *            eliminujacy martwe plateau hiperpłaszczyzn sladu (E_L1 = 1, 2, ...)
 *          - Krotkoterminowa pamiec Tabu na krawedziach z kryterium aspiracji (ucieczka z plateau)
 *          - Deterministyczna faza Greedy Polish (First-Improvement bez powtorzen, partial Fisher-Yates)
 *          - Adaptacyjny reheating z perturbacja ILS (kick) do ucieczki z lokalnych minimow
 *          - Specjalizacja solwera Eigen w czasie kompilacji (N = 10,12,14,15,16,18,20,24) + zapis kolumnowy
 *          - Bezwzgledna gwarancja spojnosci (bitowy BFS O(n) bezpieczny dla pelnego zakresu n <= 32)
 *          - Scisla weryfikacja algebraiczna (slady A, A^2, A^3 oraz Gauss mod dwa liczby pierwsze)
 *          - Kanonizacja nauty dla wynikow oraz listy TOP-3 (brak duplikatow izomorficznych)
 *
 * @author Politechnika Poznanska - Optymalizacja Kombinatoryczna
 */

#include <iostream>
#include <vector>
#include <array>
#include <variant>
#include <string>
#include <cmath>
#include <random>
#include <chrono>
#include <thread>
#include <mutex>
#include <atomic>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <cstring>
#include <cstdint>
#include <cassert>
#include <numeric>
#include <csignal>

#include <omp.h>
#include <Eigen/Dense>

#define MAXN 64
#define WORDSIZE 64
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#include <nauty.h>
#pragma GCC diagnostic pop

namespace {

constexpr double EPS_IMPROVE = 1e-12;
constexpr double INTEGRAL_L1_TOL = 1e-6;

enum class PotentialMode {
    Sqrt,
    L1,
    Hybrid
};

struct EdgePair {
    uint8_t u;
    uint8_t v;
};

/**
 * @struct GraphBit
 * @brief Bezstertowa reprezentacja grafu nieskierowanego (n <= 32) na maskach bitowych uint32_t
 *        z utrzymywaniem tablic krawedzi i niekrawedzi w czasie O(1).
 */
struct GraphBit {
    static constexpr int MAX_V = 32;
    static constexpr int MAX_PAIRS = 512; // >= 32 * 31 / 2 = 496

    int n = 18;
    int m = 63;
    int num_edges = 0;
    int num_non_edges = 0;
    std::array<uint32_t, MAX_V> adj{};
    std::array<EdgePair, MAX_PAIRS> edges{};
    std::array<EdgePair, MAX_PAIRS> non_edges{};
    std::array<std::array<int16_t, MAX_V>, MAX_V> pos{};

    void init(int _n, int _m) {
        n = _n;
        m = _m;
        num_edges = 0;
        num_non_edges = 0;
        adj.fill(0);
        for (auto& row : pos) row.fill(-1);
    }

    inline void add_edge_bit(int u, int v) {
        adj[u] |= (1u << v);
        adj[v] |= (1u << u);
    }

    inline void remove_edge_bit(int u, int v) {
        adj[u] &= ~(1u << v);
        adj[v] &= ~(1u << u);
    }

    inline bool has_edge(int u, int v) const {
        return (adj[u] >> v) & 1u;
    }

    inline int degree(int v) const {
        return __builtin_popcount(adj[v]);
    }

    /**
     * @brief Pelna odbudowa tablic edges/non_edges i indeksow pos.
     */
    void rebuild_edge_lists() {
        num_edges = 0;
        num_non_edges = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (has_edge(i, j)) {
                    int16_t idx = static_cast<int16_t>(num_edges++);
                    edges[idx] = {static_cast<uint8_t>(i), static_cast<uint8_t>(j)};
                    pos[i][j] = pos[j][i] = idx;
                } else {
                    int16_t idx = static_cast<int16_t>(num_non_edges++);
                    non_edges[idx] = {static_cast<uint8_t>(i), static_cast<uint8_t>(j)};
                    pos[i][j] = pos[j][i] = idx;
                }
            }
        }
    }

    /**
     * @brief Przenosi pare (u, v) z edges do non_edges w czasie O(1).
     */
    inline void move_edge_to_non_edge(int u, int v) {
        if (u > v) std::swap(u, v);
        int16_t idx = pos[u][v];
        EdgePair last = edges[--num_edges];
        edges[idx] = last;
        pos[last.u][last.v] = pos[last.v][last.u] = idx;

        int16_t ne_idx = static_cast<int16_t>(num_non_edges++);
        non_edges[ne_idx] = {static_cast<uint8_t>(u), static_cast<uint8_t>(v)};
        pos[u][v] = pos[v][u] = ne_idx;
    }

    /**
     * @brief Przenosi pare (u, v) z non_edges do edges w czasie O(1).
     */
    inline void move_non_edge_to_edge(int u, int v) {
        if (u > v) std::swap(u, v);
        int16_t idx = pos[u][v];
        EdgePair last = non_edges[--num_non_edges];
        non_edges[idx] = last;
        pos[last.u][last.v] = pos[last.v][last.u] = idx;

        int16_t e_idx = static_cast<int16_t>(num_edges++);
        edges[e_idx] = {static_cast<uint8_t>(u), static_cast<uint8_t>(v)};
        pos[u][v] = pos[v][u] = e_idx;
    }

    /**
     * @brief Test spojnosci BFS na maskach bitowych w czasie O(n).
     *        Bezpieczny rowniez dla n == 32 (brak UB przesuniecia 1u << 32).
     */
    inline bool is_connected() const {
        const uint32_t all_nodes = (~0u) >> (32 - n);
        uint32_t visited = 1u, frontier = 1u;
        while (frontier) {
            uint32_t next = 0, tmp = frontier;
            while (tmp) {
                int u = __builtin_ctz(tmp);
                tmp &= (tmp - 1);
                next |= adj[u];
            }
            next &= ~visited;
            visited |= next;
            frontier = next;
        }
        return visited == all_nodes;
    }

    /**
     * @brief Dokladna wartosc Tr(A^3) = 6 * liczba_trojkatow w czasie O(m).
     */
    inline long long trace_A3() const {
        long long tri3 = 0;
        for (int i = 0; i < num_edges; ++i) {
            tri3 += __builtin_popcount(adj[edges[i].u] & adj[edges[i].v]);
        }
        return 2LL * tri3;
    }
};

/**
 * @struct EdgeTabu
 * @brief Lekka pamiec krotkoterminowa Tabu zapobiegajaca natychmiastowym cyklom cofania ruchu.
 */
struct EdgeTabu {
    std::array<std::array<int, 32>, 32> until{};
    int cur_step = 0;
    int tenure = 10;

    explicit EdgeTabu(int _tenure = 10) : tenure(_tenure) {
        clear();
    }

    void clear() {
        for (auto& row : until) row.fill(0);
        cur_step = 0;
    }

    inline void advance() {
        ++cur_step;
        if (cur_step > 1000000000) {
            clear();
        }
    }

    inline bool is_tabu(int u, int v) const {
        return tenure > 0 && until[u][v] > cur_step;
    }

    inline void forbid(int u, int v) {
        if (tenure > 0) {
            int exp_step = cur_step + tenure;
            until[u][v] = exp_step;
            until[v][u] = exp_step;
        }
    }
};

/**
 * @brief Konwersja grafu do formatu graph6.
 */
std::string to_graph6(const GraphBit& G) {
    int n = G.n;
    std::string s;
    s.reserve(1 + (n * (n - 1) / 2 + 5) / 6);
    s += static_cast<char>(63 + n);

    int cur_byte = 0;
    int bits_in_cur = 0;

    for (int i = 1; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            cur_byte = (cur_byte << 1) | (G.has_edge(j, i) ? 1 : 0);
            bits_in_cur++;
            if (bits_in_cur == 6) {
                s += static_cast<char>(63 + cur_byte);
                cur_byte = 0;
                bits_in_cur = 0;
            }
        }
    }
    if (bits_in_cur > 0) {
        cur_byte <<= (6 - bits_in_cur);
        s += static_cast<char>(63 + cur_byte);
    }
    return s;
}

/**
 * @brief Dekodowanie grafu z formatu graph6 (dla n <= 32).
 */
bool from_graph6(const std::string& s, GraphBit& G) {
    if (s.empty()) return false;
    int n = static_cast<int>(s[0] - 63);
    if (n < 2 || n > 32) return false;

    int char_idx = 1;
    int bit_pos = 5;
    int total_edges = 0;
    G.init(n, 0);

    for (int i = 1; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            if (char_idx >= static_cast<int>(s.size())) return false;
            int val = static_cast<int>(s[char_idx] - 63);
            if (val < 0 || val > 63) return false;
            if ((val >> bit_pos) & 1) {
                G.add_edge_bit(j, i);
                total_edges++;
            }
            bit_pos--;
            if (bit_pos < 0) {
                bit_pos = 5;
                char_idx++;
            }
        }
    }
    G.m = total_edges;
    G.rebuild_edge_lists();
    return true;
}

std::mutex g_nauty_mutex;

/**
 * @brief Kanonizacja grafu przy uzyciu pakietu nauty (eliminacja izomorfizmow).
 */
std::string canonicalize_nauty(const GraphBit& G) {
    std::lock_guard<std::mutex> lock(g_nauty_mutex);
    int n = G.n;
    int m_words = SETWORDSNEEDED(n);
    graph g[MAXN * 1];
    std::memset(g, 0, sizeof(g));

    for (int i = 0; i < n; ++i) {
        setword row = 0;
        uint32_t nbrs = G.adj[i];
        while (nbrs) {
            int j = __builtin_ctz(nbrs);
            nbrs &= (nbrs - 1);
            row |= (1ULL << (WORDSIZE - 1 - j));
        }
        g[i] = row;
    }

    int lab[MAXN], ptn[MAXN], orbits[MAXN];
    for (int i = 0; i < n; ++i) {
        lab[i] = i;
        ptn[i] = 1;
    }
    ptn[n - 1] = 0;

    DEFAULTOPTIONS_GRAPH(options);
    options.getcanon = TRUE;
    statsblk stats;
    graph cg[MAXN * 1];
    std::memset(cg, 0, sizeof(cg));

    densenauty(g, lab, ptn, orbits, &options, &stats, m_words, n, cg);

    GraphBit canonG;
    canonG.init(n, G.m);
    for (int i = 0; i < n; ++i) {
        setword row = cg[i];
        for (int j = i + 1; j < n; ++j) {
            if (row & (1ULL << (WORDSIZE - 1 - j))) {
                canonG.add_edge_bit(i, j);
            }
        }
    }
    return to_graph6(canonG);
}

template <int N>
struct FixedEigenWorkspace {
    static constexpr int kSize = N;
    Eigen::Matrix<double, N, N> A;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> solver;

    FixedEigenWorkspace() {
        A.setZero();
    }
};

struct DynamicEigenWorkspace {
    Eigen::MatrixXd A;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver;

    explicit DynamicEigenWorkspace(int n) : A(Eigen::MatrixXd::Zero(n, n)), solver(n) {}
};

/**
 * @struct EnergyEvaluator
 * @brief Prealokowany ewaluator energii L1 oraz potencjalu poszukiwan U(G)
 *        ze specjalizacja kompilacyjna dla popularnych rozmiarow N i kolumnowym wypelnianiem macierzy.
 */
struct EnergyEvaluator {
    int n;
    PotentialMode mode;
    std::variant<
        std::monostate,
        FixedEigenWorkspace<10>,
        FixedEigenWorkspace<12>,
        FixedEigenWorkspace<14>,
        FixedEigenWorkspace<15>,
        FixedEigenWorkspace<16>,
        FixedEigenWorkspace<18>,
        FixedEigenWorkspace<20>,
        FixedEigenWorkspace<24>,
        DynamicEigenWorkspace
    > ws;

    EnergyEvaluator(int _n, PotentialMode _mode) : n(_n), mode(_mode) {
        switch (n) {
            case 10: ws.emplace<FixedEigenWorkspace<10>>(); break;
            case 12: ws.emplace<FixedEigenWorkspace<12>>(); break;
            case 14: ws.emplace<FixedEigenWorkspace<14>>(); break;
            case 15: ws.emplace<FixedEigenWorkspace<15>>(); break;
            case 16: ws.emplace<FixedEigenWorkspace<16>>(); break;
            case 18: ws.emplace<FixedEigenWorkspace<18>>(); break;
            case 20: ws.emplace<FixedEigenWorkspace<20>>(); break;
            case 24: ws.emplace<FixedEigenWorkspace<24>>(); break;
            default: ws.emplace<DynamicEigenWorkspace>(n); break;
        }
    }

    template <typename VecType>
    inline double accumulate_spectrum(const VecType& evals,
                                      std::vector<double>& out_evals,
                                      double& out_l1) const {
        double sum_l1 = 0.0;
        double sum_sqrt = 0.0;
        long long sum_r = 0;

        for (int i = 0; i < n; ++i) {
            double val = evals[i];
            out_evals[i] = val;
            double r = std::round(val);
            double d = std::abs(val - r);
            sum_l1 += d;
            if (mode != PotentialMode::L1) {
                sum_sqrt += std::sqrt(d);
                if (mode == PotentialMode::Hybrid) {
                    sum_r += static_cast<long long>(r);
                }
            }
        }
        out_l1 = sum_l1;

        switch (mode) {
            case PotentialMode::Sqrt:
                return sum_sqrt;
            case PotentialMode::Hybrid:
                return sum_l1 + 0.35 * sum_sqrt + 0.10 * static_cast<double>(std::abs(sum_r));
            case PotentialMode::L1:
            default:
                return sum_l1;
        }
    }

    inline double compute(const GraphBit& G,
                          std::vector<double>& out_evals,
                          double& out_l1) {
        out_evals.resize(n);
        return std::visit([&](auto& w) -> double {
            using T = std::decay_t<decltype(w)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                out_l1 = 1e9;
                return 1e9;
            } else if constexpr (std::is_same_v<T, DynamicEigenWorkspace>) {
                // Kolumnowy zapis dolnego trojkata (zgodny z ukladem ColumnMajor w Eigen)
                for (int j = 0; j < n; ++j) {
                    uint32_t col = G.adj[j];
                    w.A(j, j) = 0.0;
                    for (int i = j + 1; i < n; ++i) {
                        w.A(i, j) = ((col >> i) & 1u) ? 1.0 : 0.0;
                    }
                }
                w.solver.compute(w.A, Eigen::EigenvaluesOnly);
                return accumulate_spectrum(w.solver.eigenvalues(), out_evals, out_l1);
            } else {
                constexpr int N = T::kSize;
                for (int j = 0; j < N; ++j) {
                    uint32_t col = G.adj[j];
                    w.A(j, j) = 0.0;
                    for (int i = j + 1; i < N; ++i) {
                        w.A(i, j) = ((col >> i) & 1u) ? 1.0 : 0.0;
                    }
                }
                w.solver.compute(w.A, Eigen::EigenvaluesOnly);
                return accumulate_spectrum(w.solver.eigenvalues(), out_evals, out_l1);
            }
        }, ws);
    }
};

long long mod_inv(long long a, long long mod) {
    long long m0 = mod, y = 0, x = 1;
    if (mod == 1) return 0LL;
    while (a > 1) {
        long long q = a / mod;
        long long t = mod;
        mod = a % mod;
        a = t;
        t = y;
        y = x - q * y;
        x = t;
    }
    if (x < 0) x += m0;
    return x;
}

bool check_nullity_mod_prime(const GraphBit& G, int val, int expected_mult, long long mod) {
    const int n = G.n;
    std::array<std::array<long long, 32>, 32> M{};

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            long long elem = G.has_edge(i, j) ? 1LL : 0LL;
            if (i == j) elem -= val;
            elem %= mod;
            if (elem < 0) elem += mod;
            M[i][j] = elem;
        }
    }

    int rank = 0;
    for (int col = 0; col < n && rank < n; ++col) {
        int pivot = -1;
        for (int row = rank; row < n; ++row) {
            if (M[row][col] != 0) {
                pivot = row;
                break;
            }
        }
        if (pivot == -1) continue;
        if (pivot != rank) std::swap(M[rank], M[pivot]);

        long long inv = mod_inv(M[rank][col], mod);
        for (int c = col; c < n; ++c) {
            M[rank][c] = (M[rank][c] * inv) % mod;
        }
        for (int row = 0; row < n; ++row) {
            if (row != rank && M[row][col] != 0) {
                long long factor = M[row][col];
                for (int c = col; c < n; ++c) {
                    long long v = (M[row][c] - factor * M[rank][c]) % mod;
                    if (v < 0) v += mod;
                    M[row][c] = v;
                }
            }
        }
        rank++;
    }

    return (n - rank) == expected_mult;
}

/**
 * @brief Scisla bezstertowa weryfikacja calkowitosci grafu:
 *        1) Momenty spektralne Tr(A) = 0, Tr(A^2) = 2m, Tr(A^3) = 6 * #trojkatow
 *        2) Eliminacja Gaussa nad dwoma cialami F_p (10^9+7 oraz 10^9+9).
 */
bool verify_exact_integral(const GraphBit& G, const std::vector<double>& evals) {
    const int n = G.n;
    std::array<int, 32> r{};
    long long sum_r = 0;
    long long sum_r2 = 0;
    long long sum_r3 = 0;

    for (int i = 0; i < n; ++i) {
        long long ri = std::lround(evals[i]);
        r[i] = static_cast<int>(ri);
        sum_r += ri;
        sum_r2 += ri * ri;
        sum_r3 += ri * ri * ri;
    }

    if (sum_r != 0) return false;
    if (sum_r2 != 2LL * G.m) return false;
    if (sum_r3 != G.trace_A3()) return false;

    std::sort(r.begin(), r.begin() + n);
    int idx = 0;
    while (idx < n) {
        int val = r[idx];
        int mult = 0;
        while (idx < n && r[idx] == val) {
            mult++;
            idx++;
        }
        if (!check_nullity_mod_prime(G, val, mult, 1000000007LL)) return false;
        if (!check_nullity_mod_prime(G, val, mult, 1000000009LL)) return false;
    }
    return true;
}

/**
 * @brief Generowanie losowego spojnego grafu ogolnego G(n, m).
 */
GraphBit generate_random_general(int n, int m, std::mt19937_64& rng) {
    GraphBit G;
    G.init(n, m);

    std::array<int, 32> p{};
    std::iota(p.begin(), p.begin() + n, 0);
    std::shuffle(p.begin(), p.begin() + n, rng);

    for (int i = 1; i < n; ++i) {
        std::uniform_int_distribution<int> dist_parent(0, i - 1);
        int j = dist_parent(rng);
        G.add_edge_bit(p[i], p[j]);
    }

    std::array<EdgePair, GraphBit::MAX_PAIRS> remaining{};
    int rem_cnt = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (!G.has_edge(i, j)) {
                remaining[rem_cnt++] = {static_cast<uint8_t>(i), static_cast<uint8_t>(j)};
            }
        }
    }
    std::shuffle(remaining.begin(), remaining.begin() + rem_cnt, rng);
    int needed = m - (n - 1);
    for (int i = 0; i < needed && i < rem_cnt; ++i) {
        G.add_edge_bit(remaining[i].u, remaining[i].v);
    }
    G.rebuild_edge_lists();
    assert(G.is_connected());
    return G;
}

/**
 * @brief Generowanie losowego spojnego grafu d-regularnego (2*m = n*d).
 */
GraphBit generate_random_regular(int n, int m, std::mt19937_64& rng) {
    int d = (2 * m) / n;
    assert((2 * m) % n == 0);
    assert(d < n);

    GraphBit G;
    G.init(n, m);

    int half_d = d / 2;
    for (int i = 0; i < n; ++i) {
        for (int j = 1; j <= half_d; ++j) {
            int nbr = (i + j) % n;
            G.add_edge_bit(i, nbr);
        }
    }
    if (d % 2 == 1) {
        assert(n % 2 == 0);
        for (int i = 0; i < n / 2; ++i) {
            G.add_edge_bit(i, i + n / 2);
        }
    }
    G.rebuild_edge_lists();
    assert(G.is_connected());

    if (G.num_edges >= 2) {
        std::uniform_int_distribution<int> dist_edge(0, G.num_edges - 1);
        int target_switches = std::max(300, 6 * m);
        int successful_switches = 0;
        int attempts = 0;
        while (successful_switches < target_switches && attempts < 25000) {
            attempts++;
            int e1 = dist_edge(rng);
            int e2 = dist_edge(rng);
            if (e1 == e2) continue;

            auto [u, v] = G.edges[e1];
            auto [x, y] = G.edges[e2];
            if (u == x || u == y || v == x || v == y) continue;

            if (rng() & 1ULL) std::swap(x, y);

            if (!G.has_edge(u, x) && !G.has_edge(v, y)) {
                G.remove_edge_bit(u, v);
                G.remove_edge_bit(x, y);
                G.add_edge_bit(u, x);
                G.add_edge_bit(v, y);
                if (G.is_connected()) {
                    G.move_edge_to_non_edge(u, v);
                    G.move_edge_to_non_edge(x, y);
                    G.move_non_edge_to_edge(u, x);
                    G.move_non_edge_to_edge(v, y);
                    successful_switches++;
                } else {
                    G.remove_edge_bit(u, x);
                    G.remove_edge_bit(v, y);
                    G.add_edge_bit(u, v);
                    G.add_edge_bit(x, y);
                }
            }
        }
    }
    assert(G.is_connected());
    return G;
}

/**
 * @struct SAConfig
 * @brief Konfiguracja parametrow algorytmu SA + Tabu + ILS.
 */
struct SAConfig {
    int n = 18;
    int m = 63;
    bool is_regular = true;
    int num_threads = 1;
    uint64_t seed = 0;

    PotentialMode potential = PotentialMode::Sqrt;
    double t0 = 0.30;
    double tmin = 0.005;
    double alpha = 0.98;
    int steps_per_temp = 150;
    int max_reheats = 2;
    int reheat_patience = 40;
    int polish_steps = 2000;
    int tabu_tenure = 10;
    int kick_steps = 2;

    double time_limit_sec = 0.0;
    int max_found = 0;

    std::string output_file;
    std::string exclude_file;
};

struct TopEntry {
    double energy;
    std::string g6;
    std::string canon;
};

std::mutex g_top_mutex;
std::vector<TopEntry> g_top_graphs;
std::unordered_set<std::string> g_known_canonical;
std::string g_output_filename;
std::string g_top3_filename;

std::atomic<bool> g_stop_requested{false};
std::atomic<long long> g_total_steps{0};
std::atomic<long long> g_total_accepted{0};
std::atomic<long long> g_total_restarts{0};
std::atomic<long long> g_total_reheats{0};
std::atomic<int> g_session_found{0};
std::atomic<double> g_global_best_energy{1e9};
std::atomic<double> g_top3_threshold{1e9};

std::vector<std::atomic<double>> g_thread_temps;

void handle_signal(int) {
    g_stop_requested.store(true, std::memory_order_relaxed);
}

/**
 * @brief Wczytanie grafow w formacie graph6 do zbioru deduplikacji.
 */
int load_graphs_to_known(const std::string& filename, int expected_n) {
    std::ifstream in(filename);
    if (!in.is_open()) return 0;

    std::string line;
    int count = 0;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
            start++;
        }
        if (start >= line.size() || line[start] == '#') continue;

        std::string g6 = line.substr(start);
        GraphBit G;
        if (from_graph6(g6, G) && G.n == expected_n) {
            std::string canon = canonicalize_nauty(G);
            if (g_known_canonical.insert(canon).second) {
                count++;
            }
        }
    }
    return count;
}

void refresh_top3_threshold_locked() {
    if (g_top_graphs.size() < 3) {
        g_top3_threshold.store(1e9, std::memory_order_relaxed);
    } else {
        g_top3_threshold.store(g_top_graphs.back().energy, std::memory_order_relaxed);
    }
}

/**
 * @brief Wczytanie dotychczasowego pliku TOP-3 z deduplikacja kanoniczna nauty.
 */
void load_existing_top3(const std::string& filename, int expected_n) {
    std::ifstream in(filename);
    if (!in.is_open()) return;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        double e;
        std::string g6;
        if (iss >> e >> g6) {
            GraphBit G;
            if (!from_graph6(g6, G) || G.n != expected_n) continue;
            std::string canon = canonicalize_nauty(G);
            bool dup = false;
            for (auto& item : g_top_graphs) {
                if (item.canon == canon) {
                    if (e < item.energy) {
                        item.energy = e;
                        item.g6 = g6;
                    }
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                g_top_graphs.push_back({e, g6, canon});
            }
        }
    }
    std::sort(g_top_graphs.begin(), g_top_graphs.end(),
              [](const TopEntry& a, const TopEntry& b) { return a.energy < b.energy; });
    if (g_top_graphs.size() > 3) g_top_graphs.resize(3);
    if (!g_top_graphs.empty()) {
        g_global_best_energy.store(g_top_graphs.front().energy, std::memory_order_relaxed);
    }
    refresh_top3_threshold_locked();
}

void update_global_best(double energy_l1) {
    double old_best = g_global_best_energy.load(std::memory_order_relaxed);
    while (energy_l1 < old_best && !g_global_best_energy.compare_exchange_weak(old_best, energy_l1)) {}
}

/**
 * @brief Aktualizacja listy TOP-3 z atomowym pre-filtrem oraz deduplikacja izomorfizmow (nauty).
 */
void update_top3(double energy_l1, const GraphBit& G) {
    if (energy_l1 >= g_top3_threshold.load(std::memory_order_relaxed) - EPS_IMPROVE) return;
    if (!G.is_connected()) return;

    std::string canon = canonicalize_nauty(G);
    std::string g6 = to_graph6(G);

    std::lock_guard<std::mutex> lock(g_top_mutex);
    if (g_top_graphs.size() == 3 && energy_l1 >= g_top_graphs.back().energy - EPS_IMPROVE) {
        refresh_top3_threshold_locked();
        return;
    }

    bool updated = false;
    for (auto& item : g_top_graphs) {
        if (item.canon == canon) {
            if (energy_l1 < item.energy - EPS_IMPROVE) {
                item.energy = energy_l1;
                item.g6 = g6;
                updated = true;
                break;
            }
            return;
        }
    }

    if (!updated) {
        g_top_graphs.push_back({energy_l1, g6, canon});
    }
    std::sort(g_top_graphs.begin(), g_top_graphs.end(),
              [](const TopEntry& a, const TopEntry& b) { return a.energy < b.energy; });
    if (g_top_graphs.size() > 3) g_top_graphs.resize(3);
    refresh_top3_threshold_locked();

    std::ofstream out(g_top3_filename);
    if (out.is_open()) {
        out << "# TOP 3 nieizomorficzne grafy o najnizszej energii (SA) dla N=" << G.n << ", M=" << G.m << "\n";
        out << "# Format: energia L1 grafu, graf w formacie graph6\n";
        for (const auto& entry : g_top_graphs) {
            out << std::fixed << std::setprecision(8) << entry.energy << " " << entry.g6 << "\n";
        }
    }
}

/**
 * @brief Rejestracja i zapis znalezionego spojnego grafu calkowitego (E_L1 = 0).
 * @return true jesli graf byl nowy (nieizomorficzny z wczesniej znanymi).
 */
bool handle_integral_graph(const GraphBit& G, int max_found) {
    update_global_best(0.0);
    update_top3(0.0, G);

    std::string canon = canonicalize_nauty(G);
    std::string g6 = to_graph6(G);
    bool is_new = false;

    {
        std::lock_guard<std::mutex> lock(g_top_mutex);
        if (g_known_canonical.insert(canon).second) {
            is_new = true;
            if (!g_output_filename.empty()) {
                std::ofstream out(g_output_filename, std::ios::app);
                if (out.is_open()) {
                    out << g6 << "\n";
                    out.flush();
                }
            }
        }
    }

    if (is_new) {
        int cnt = g_session_found.fetch_add(1, std::memory_order_relaxed) + 1;
        std::cout << g6 << "\n" << std::flush;
        if (max_found > 0 && cnt >= max_found) {
            g_stop_requested.store(true, std::memory_order_relaxed);
        }
    }
    return is_new;
}

/**
 * @brief Pojedynczy krok SA z losowaniem dopuszczalnego spojnego sasiada (do 16 prob bitowych)
 *        oraz obsluga pamieci Tabu z kryterium aspiracji.
 */
inline bool try_sa_step(GraphBit& G,
                        bool is_regular,
                        double& cur_pot,
                        double& cur_l1,
                        double best_pot,
                        double temp,
                        EdgeTabu& tabu,
                        EnergyEvaluator& evaluator,
                        std::vector<double>& evals,
                        std::mt19937_64& rng,
                        std::uniform_real_distribution<double>& dist_u01,
                        bool& out_evaluated) {
    out_evaluated = false;
    tabu.advance();

    if (is_regular) {
        if (G.num_edges < 2) return false;
        std::uniform_int_distribution<int> dist_e(0, G.num_edges - 1);

        int u = -1, v = -1, x = -1, y = -1;
        bool is_move_tabu = false;
        bool found_move = false;

        for (int attempt = 0; attempt < 16; ++attempt) {
            int e1 = dist_e(rng);
            int e2 = dist_e(rng);
            if (e1 == e2) continue;

            u = G.edges[e1].u;
            v = G.edges[e1].v;
            x = G.edges[e2].u;
            y = G.edges[e2].v;
            if (u == x || u == y || v == x || v == y) continue;

            if (rng() & 1ULL) std::swap(x, y);
            if (G.has_edge(u, x) || G.has_edge(v, y)) {
                std::swap(x, y);
                if (G.has_edge(u, x) || G.has_edge(v, y)) continue;
            }

            bool t_flag = tabu.is_tabu(u, x) || tabu.is_tabu(v, y);
            // W pierwszych 12 probach preferuj ruchy spoza listy Tabu
            if (t_flag && attempt < 12) continue;

            G.remove_edge_bit(u, v);
            G.remove_edge_bit(x, y);
            G.add_edge_bit(u, x);
            G.add_edge_bit(v, y);

            if (G.is_connected()) {
                is_move_tabu = t_flag;
                found_move = true;
                break;
            }

            G.remove_edge_bit(u, x);
            G.remove_edge_bit(v, y);
            G.add_edge_bit(u, v);
            G.add_edge_bit(x, y);
        }

        if (!found_move) return false;

        out_evaluated = true;
        double new_l1 = 0.0;
        double new_pot = evaluator.compute(G, evals, new_l1);
        double delta = new_pot - cur_pot;

        bool aspiration = (new_pot < best_pot - EPS_IMPROVE) || (new_l1 < INTEGRAL_L1_TOL);
        bool accept = false;

        if (is_move_tabu && !aspiration) {
            accept = false;
        } else if (delta < -EPS_IMPROVE) {
            accept = true;
        } else if (std::abs(delta) <= EPS_IMPROVE) {
            // Na plaskim plateau akceptuj tylko ruchy niezakazane (juz przefiltrowane wyzej)
            accept = true;
        } else if (temp > 0.0) {
            accept = (dist_u01(rng) < std::exp(-delta / temp));
        }

        if (accept) {
            if (delta >= -EPS_IMPROVE) {
                tabu.forbid(u, v);
                tabu.forbid(x, y);
            }
            cur_pot = new_pot;
            cur_l1 = new_l1;
            G.move_edge_to_non_edge(u, v);
            G.move_edge_to_non_edge(x, y);
            G.move_non_edge_to_edge(u, x);
            G.move_non_edge_to_edge(v, y);
            return true;
        } else {
            G.remove_edge_bit(u, x);
            G.remove_edge_bit(v, y);
            G.add_edge_bit(u, v);
            G.add_edge_bit(x, y);
            return false;
        }
    } else {
        if (G.num_edges == 0 || G.num_non_edges == 0) return false;
        std::uniform_int_distribution<int> dist_e(0, G.num_edges - 1);
        std::uniform_int_distribution<int> dist_ne(0, G.num_non_edges - 1);

        int u = -1, v = -1, x = -1, y = -1;
        bool is_move_tabu = false;
        bool found_move = false;

        for (int attempt = 0; attempt < 16; ++attempt) {
            auto e = G.edges[dist_e(rng)];
            auto ne = G.non_edges[dist_ne(rng)];
            u = e.u;
            v = e.v;
            x = ne.u;
            y = ne.v;

            bool t_flag = tabu.is_tabu(x, y);
            if (t_flag && attempt < 12) continue;

            G.remove_edge_bit(u, v);
            G.add_edge_bit(x, y);

            if (G.is_connected()) {
                is_move_tabu = t_flag;
                found_move = true;
                break;
            }

            G.add_edge_bit(u, v);
            G.remove_edge_bit(x, y);
        }

        if (!found_move) return false;

        out_evaluated = true;
        double new_l1 = 0.0;
        double new_pot = evaluator.compute(G, evals, new_l1);
        double delta = new_pot - cur_pot;

        bool aspiration = (new_pot < best_pot - EPS_IMPROVE) || (new_l1 < INTEGRAL_L1_TOL);
        bool accept = false;

        if (is_move_tabu && !aspiration) {
            accept = false;
        } else if (delta < -EPS_IMPROVE) {
            accept = true;
        } else if (std::abs(delta) <= EPS_IMPROVE) {
            accept = true;
        } else if (temp > 0.0) {
            accept = (dist_u01(rng) < std::exp(-delta / temp));
        }

        if (accept) {
            if (delta >= -EPS_IMPROVE) {
                tabu.forbid(u, v);
            }
            cur_pot = new_pot;
            cur_l1 = new_l1;
            G.move_edge_to_non_edge(u, v);
            G.move_non_edge_to_edge(x, y);
            return true;
        } else {
            G.add_edge_bit(u, v);
            G.remove_edge_bit(x, y);
            return false;
        }
    }
}

/**
 * @brief Perturbacja ILS (kick) zlozona z k losowych spojnych ruchow, z wpisaniem usunietych
 *        krawedzi na liste Tabu, aby zapobiec natychmiastowemu powrotowi do tego samego minimum.
 */
void apply_ils_kick(GraphBit& G, bool is_regular, int kick_steps, EdgeTabu& tabu, std::mt19937_64& rng) {
    if (kick_steps <= 0) return;

    if (is_regular) {
        if (G.num_edges < 2) return;
        std::uniform_int_distribution<int> dist_e(0, G.num_edges - 1);
        int done = 0;
        int tries = 0;
        while (done < kick_steps && tries < 64 * kick_steps) {
            tries++;
            int e1 = dist_e(rng);
            int e2 = dist_e(rng);
            if (e1 == e2) continue;
            int u = G.edges[e1].u, v = G.edges[e1].v;
            int x = G.edges[e2].u, y = G.edges[e2].v;
            if (u == x || u == y || v == x || v == y) continue;

            if (rng() & 1ULL) std::swap(x, y);
            if (G.has_edge(u, x) || G.has_edge(v, y)) {
                std::swap(x, y);
                if (G.has_edge(u, x) || G.has_edge(v, y)) continue;
            }

            G.remove_edge_bit(u, v);
            G.remove_edge_bit(x, y);
            G.add_edge_bit(u, x);
            G.add_edge_bit(v, y);
            if (G.is_connected()) {
                G.move_edge_to_non_edge(u, v);
                G.move_edge_to_non_edge(x, y);
                G.move_non_edge_to_edge(u, x);
                G.move_non_edge_to_edge(v, y);
                tabu.advance();
                tabu.forbid(u, v);
                tabu.forbid(x, y);
                done++;
            } else {
                G.remove_edge_bit(u, x);
                G.remove_edge_bit(v, y);
                G.add_edge_bit(u, v);
                G.add_edge_bit(x, y);
            }
        }
    } else {
        if (G.num_edges == 0 || G.num_non_edges == 0) return;
        std::uniform_int_distribution<int> dist_e(0, G.num_edges - 1);
        std::uniform_int_distribution<int> dist_ne(0, G.num_non_edges - 1);
        int done = 0;
        int tries = 0;
        while (done < kick_steps && tries < 64 * kick_steps) {
            tries++;
            auto e = G.edges[dist_e(rng)];
            auto ne = G.non_edges[dist_ne(rng)];
            G.remove_edge_bit(e.u, e.v);
            G.add_edge_bit(ne.u, ne.v);
            if (G.is_connected()) {
                G.move_edge_to_non_edge(e.u, e.v);
                G.move_non_edge_to_edge(ne.u, ne.v);
                tabu.advance();
                tabu.forbid(e.u, e.v);
                done++;
            } else {
                G.add_edge_bit(e.u, e.v);
                G.remove_edge_bit(ne.u, ne.v);
            }
        }
    }
}

/**
 * @brief Deterministyczne przeszukiwanie lokalne First-Improvement bez powtorzen
 *        (leniwe tasowanie Fisher-Yates calego sasiedztwa) wolne od dryfu po szumie numerycznym.
 * @return true jesli w trakcie fazy znaleziono graf calkowity.
 */
bool run_greedy_polish(GraphBit& G,
                       const SAConfig& cfg,
                       double& cur_pot,
                       double& cur_l1,
                       GraphBit& best_G,
                       double& best_pot,
                       double& best_l1,
                       EnergyEvaluator& evaluator,
                       std::vector<double>& evals,
                       std::vector<std::pair<uint16_t, uint16_t>>& cand_pairs,
                       std::mt19937_64& rng,
                       long long& out_evals_cnt,
                       long long& out_acc_cnt) {
    out_evals_cnt = 0;
    out_acc_cnt = 0;
    if (cfg.polish_steps <= 0) return false;

    int evals_since_improve = 0;

    while (evals_since_improve < cfg.polish_steps && !g_stop_requested.load(std::memory_order_relaxed)) {
        cand_pairs.clear();
        if (cfg.is_regular) {
            const int ne = G.num_edges;
            for (int i = 0; i < ne; ++i) {
                for (int j = i + 1; j < ne; ++j) {
                    cand_pairs.emplace_back(static_cast<uint16_t>(i), static_cast<uint16_t>(j));
                }
            }
        } else {
            const int ne = G.num_edges;
            const int nne = G.num_non_edges;
            for (int i = 0; i < ne; ++i) {
                for (int j = 0; j < nne; ++j) {
                    cand_pairs.emplace_back(static_cast<uint16_t>(i), static_cast<uint16_t>(j));
                }
            }
        }

        if (cand_pairs.empty()) break;

        bool improved_in_pass = false;
        const size_t total_pairs = cand_pairs.size();

        for (size_t idx = 0; idx < total_pairs; ++idx) {
            if (evals_since_improve >= cfg.polish_steps ||
                g_stop_requested.load(std::memory_order_relaxed)) {
                break;
            }

            // Leniwy krok tasowania Fisher-Yates (probkowanie bez powtorzen)
            std::uniform_int_distribution<size_t> dist_pick(idx, total_pairs - 1);
            std::swap(cand_pairs[idx], cand_pairs[dist_pick(rng)]);
            auto [i1, i2] = cand_pairs[idx];

            if (cfg.is_regular) {
                int u = G.edges[i1].u, v = G.edges[i1].v;
                int x0 = G.edges[i2].u, y0 = G.edges[i2].v;
                if (u == x0 || u == y0 || v == x0 || v == y0) continue;

                int first_dir = static_cast<int>(rng() & 1ULL);
                for (int d = 0; d < 2; ++d) {
                    int dir = first_dir ^ d;
                    int x = (dir == 0) ? x0 : y0;
                    int y = (dir == 0) ? y0 : x0;
                    if (G.has_edge(u, x) || G.has_edge(v, y)) continue;

                    G.remove_edge_bit(u, v);
                    G.remove_edge_bit(x, y);
                    G.add_edge_bit(u, x);
                    G.add_edge_bit(v, y);

                    if (!G.is_connected()) {
                        G.remove_edge_bit(u, x);
                        G.remove_edge_bit(v, y);
                        G.add_edge_bit(u, v);
                        G.add_edge_bit(x, y);
                        continue;
                    }

                    out_evals_cnt++;
                    double new_l1 = 0.0;
                    double new_pot = evaluator.compute(G, evals, new_l1);

                    if (new_pot < cur_pot - EPS_IMPROVE || new_l1 < INTEGRAL_L1_TOL) {
                        cur_pot = new_pot;
                        cur_l1 = new_l1;
                        G.move_edge_to_non_edge(u, v);
                        G.move_edge_to_non_edge(x, y);
                        G.move_non_edge_to_edge(u, x);
                        G.move_non_edge_to_edge(v, y);

                        out_acc_cnt++;
                        evals_since_improve = 0;
                        improved_in_pass = true;

                        if (cur_pot < best_pot - EPS_IMPROVE) {
                            best_pot = cur_pot;
                            best_G = G;
                        }
                        if (cur_l1 < best_l1 - EPS_IMPROVE) {
                            best_l1 = cur_l1;
                            update_global_best(best_l1);
                            update_top3(best_l1, G);
                        }
                        if (cur_l1 < INTEGRAL_L1_TOL && verify_exact_integral(G, evals)) {
                            handle_integral_graph(G, cfg.max_found);
                            return true;
                        }
                        break;
                    } else {
                        G.remove_edge_bit(u, x);
                        G.remove_edge_bit(v, y);
                        G.add_edge_bit(u, v);
                        G.add_edge_bit(x, y);
                        evals_since_improve++;
                    }
                }

                if (improved_in_pass) break;
            } else {
                int u = G.edges[i1].u, v = G.edges[i1].v;
                int x = G.non_edges[i2].u, y = G.non_edges[i2].v;

                G.remove_edge_bit(u, v);
                G.add_edge_bit(x, y);

                if (!G.is_connected()) {
                    G.add_edge_bit(u, v);
                    G.remove_edge_bit(x, y);
                    continue;
                }

                out_evals_cnt++;
                double new_l1 = 0.0;
                double new_pot = evaluator.compute(G, evals, new_l1);

                if (new_pot < cur_pot - EPS_IMPROVE || new_l1 < INTEGRAL_L1_TOL) {
                    cur_pot = new_pot;
                    cur_l1 = new_l1;
                    G.move_edge_to_non_edge(u, v);
                    G.move_non_edge_to_edge(x, y);

                    out_acc_cnt++;
                    evals_since_improve = 0;
                    improved_in_pass = true;

                    if (cur_pot < best_pot - EPS_IMPROVE) {
                        best_pot = cur_pot;
                        best_G = G;
                    }
                    if (cur_l1 < best_l1 - EPS_IMPROVE) {
                        best_l1 = cur_l1;
                        update_global_best(best_l1);
                        update_top3(best_l1, G);
                    }
                    if (cur_l1 < INTEGRAL_L1_TOL && verify_exact_integral(G, evals)) {
                        handle_integral_graph(G, cfg.max_found);
                        return true;
                    }
                    break;
                } else {
                    G.add_edge_bit(u, v);
                    G.remove_edge_bit(x, y);
                    evals_since_improve++;
                }
            }
        }

        // Pelny przeglad calego sasiedztwa bez zadnego ruchu poprawiajacego = scisle minimum lokalne!
        if (!improved_in_pass) {
            break;
        }
    }

    return false;
}

/**
 * @brief Procedura robocza watku OpenMP realizujaca hybryde SA + Tabu + ILS + Greedy Polish.
 */
void run_sa_worker(int tid, const SAConfig& cfg) {
    std::mt19937_64 rng(cfg.seed + static_cast<uint64_t>(tid) * 0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> dist_u01(0.0, 1.0);

    EnergyEvaluator evaluator(cfg.n, cfg.potential);
    EdgeTabu tabu(cfg.tabu_tenure);
    std::vector<double> evals;
    evals.reserve(cfg.n);

    std::vector<std::pair<uint16_t, uint16_t>> cand_pairs;
    cand_pairs.reserve(cfg.is_regular
                           ? static_cast<size_t>(cfg.m * (cfg.m - 1) / 2)
                           : static_cast<size_t>(cfg.m * (cfg.n * (cfg.n - 1) / 2 - cfg.m)));

    // Dywersyfikacja temperatury startowej miedzy watkami (0.75x .. 1.35x)
    double thread_scale = 1.0;
    if (cfg.num_threads > 1) {
        double frac = static_cast<double>(tid) / static_cast<double>(cfg.num_threads - 1);
        thread_scale = 0.75 + 0.60 * frac;
    }
    const double local_t0 = cfg.t0 * thread_scale;

    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        g_total_restarts.fetch_add(1, std::memory_order_relaxed);
        tabu.clear();

        // 1. Spojny graf startowy
        GraphBit G = cfg.is_regular ? generate_random_regular(cfg.n, cfg.m, rng)
                                    : generate_random_general(cfg.n, cfg.m, rng);
        double cur_l1 = 0.0;
        double cur_pot = evaluator.compute(G, evals, cur_l1);

        GraphBit best_G = G;
        double best_pot = cur_pot;
        double best_l1 = cur_l1;

        update_global_best(cur_l1);
        update_top3(cur_l1, G);

        if (cur_l1 < INTEGRAL_L1_TOL && G.is_connected() && verify_exact_integral(G, evals)) {
            handle_integral_graph(G, cfg.max_found);
            continue;
        }

        // 2. Petla Symulowanego Wyzarzania z pamiecia Tabu i reheatingiem ILS
        double temp = local_t0;
        int reheats_done = 0;
        int epochs_without_best = 0;
        bool found_in_cycle = false;

        while (temp > cfg.tmin && !g_stop_requested.load(std::memory_order_relaxed)) {
            g_thread_temps[tid].store(temp, std::memory_order_relaxed);

            long long local_evals = 0;
            long long local_accepted = 0;
            bool improved_best_in_epoch = false;

            for (int step = 0; step < cfg.steps_per_temp; ++step) {
                if (g_stop_requested.load(std::memory_order_relaxed)) break;

                bool evaluated = false;
                bool accepted = try_sa_step(G, cfg.is_regular, cur_pot, cur_l1, best_pot, temp,
                                            tabu, evaluator, evals, rng, dist_u01, evaluated);
                if (evaluated) local_evals++;
                if (accepted) {
                    local_accepted++;

                    if (cur_pot < best_pot - EPS_IMPROVE) {
                        best_pot = cur_pot;
                        best_G = G;
                        improved_best_in_epoch = true;
                    }
                    if (cur_l1 < best_l1 - EPS_IMPROVE) {
                        best_l1 = cur_l1;
                        update_global_best(best_l1);
                        update_top3(best_l1, G);
                    }
                    if (cur_l1 < INTEGRAL_L1_TOL && verify_exact_integral(G, evals)) {
                        handle_integral_graph(G, cfg.max_found);
                        found_in_cycle = true;
                        break;
                    }
                }
            }

            g_total_steps.fetch_add(local_evals, std::memory_order_relaxed);
            g_total_accepted.fetch_add(local_accepted, std::memory_order_relaxed);

            if (found_in_cycle || g_stop_requested.load(std::memory_order_relaxed)) break;

            if (improved_best_in_epoch) {
                epochs_without_best = 0;
            } else {
                epochs_without_best++;
            }

            temp *= cfg.alpha;

            // Adaptacyjny reheating + perturbacja ILS po stagnacji
            if (cfg.reheat_patience > 0 &&
                epochs_without_best >= cfg.reheat_patience &&
                reheats_done < cfg.max_reheats) {
                reheats_done++;
                epochs_without_best = 0;
                g_total_reheats.fetch_add(1, std::memory_order_relaxed);

                G = best_G;
                cur_pot = best_pot;
                cur_l1 = best_l1;
                tabu.clear();

                // Jesli best_G jest juz blisko rozwiazania, sprawdz szybkie zejscie lokalne przed kickiem
                if (best_l1 < 1.6 && cfg.polish_steps > 0) {
                    long long p_ev = 0, p_acc = 0;
                    bool hit = run_greedy_polish(G, cfg, cur_pot, cur_l1, best_G, best_pot, best_l1,
                                                 evaluator, evals, cand_pairs, rng, p_ev, p_acc);
                    g_total_steps.fetch_add(p_ev, std::memory_order_relaxed);
                    g_total_accepted.fetch_add(p_acc, std::memory_order_relaxed);
                    if (hit) {
                        found_in_cycle = true;
                        break;
                    }
                }

                // Od drugiego podgrzania (lub po zejsciu do minimum lokalnego) wykonaj kick ILS
                if ((reheats_done >= 2 || best_l1 < 1.6) && cfg.kick_steps > 0) {
                    G = best_G;
                    apply_ils_kick(G, cfg.is_regular, cfg.kick_steps, tabu, rng);
                    cur_pot = evaluator.compute(G, evals, cur_l1);
                    g_total_steps.fetch_add(1, std::memory_order_relaxed);
                    if (cur_l1 < INTEGRAL_L1_TOL && verify_exact_integral(G, evals)) {
                        handle_integral_graph(G, cfg.max_found);
                        found_in_cycle = true;
                        break;
                    }
                }

                double reheat_factor = 0.35 / std::pow(1.35, reheats_done - 1);
                temp = std::max(temp * 3.5, local_t0 * reheat_factor);
                if (temp > local_t0) temp = local_t0;
            }
        }

        if (found_in_cycle || g_stop_requested.load(std::memory_order_relaxed)) continue;

        // 3. Deterministyczna faza koncowego dopracowania zachlannego (First-Improvement Polish)
        if (cfg.polish_steps > 0) {
            G = best_G;
            cur_pot = best_pot;
            cur_l1 = best_l1;
            g_thread_temps[tid].store(0.0, std::memory_order_relaxed);

            long long polish_evals = 0;
            long long polish_acc = 0;
            run_greedy_polish(G, cfg, cur_pot, cur_l1, best_G, best_pot, best_l1,
                              evaluator, evals, cand_pairs, rng, polish_evals, polish_acc);
            g_total_steps.fetch_add(polish_evals, std::memory_order_relaxed);
            g_total_accepted.fetch_add(polish_acc, std::memory_order_relaxed);
        }
    }
}

const char* potential_name(PotentialMode m) {
    switch (m) {
        case PotentialMode::Sqrt: return "sqrt (L0.5)";
        case PotentialMode::Hybrid: return "hybrid (L1+L0.5+Tr)";
        case PotentialMode::L1: default: return "l1";
    }
}

void print_help(const char* prog, int default_threads) {
    std::cerr << "Uzycie: " << prog << " [opcje]\n"
              << "  -n <N>                Liczba wierzcholkow (domyslnie 18, max 32)\n"
              << "  -m, -k <M>            Liczba krawedzi (domyslnie 63)\n"
              << "  --mode <mode>         Tryb poszukiwan: 'regular', 'general', 'auto' (domyslnie)\n"
              << "  -t, --threads <T>     Liczba watkow OpenMP (domyslnie " << default_threads << ")\n"
              << "  -s, --seed <S>        Ziarno generatora liczb losowych\n"
              << "  -o, --output <F>      Plik wynikowy (domyslnie: wyniki_sa_N=<N>_M=<M>.txt)\n"
              << "  --exclude <F>         Plik graph6 z grafami do pominiecia\n"
              << "  --potential <P>       Potencjal: 'sqrt' (domyslnie), 'hybrid', 'l1'\n"
              << "  --t0 <T>              Temperatura poczatkowa\n"
              << "  --tmin <T>            Temperatura koncowa\n"
              << "  --alpha <A>           Wspolczynnik chlodzenia (domyslnie 0.98)\n"
              << "  --steps-per-temp <S>  Kroki na epoke temperaturowa (domyslnie 150)\n"
              << "  --max-reheats <R>     Limit podgrzan na restart (domyslnie 2)\n"
              << "  --reheat-patience <P> Epoki bez poprawy przed podgrzaniem (domyslnie 40)\n"
              << "  --polish-steps <K>    Kroki fazy dopracowania (domyslnie 2000)\n"
              << "  --tabu-tenure <L>     Dlugosc listy tabu (domyslnie 10, 0=wyl.)\n"
              << "  --kick-steps <K>      Liczba ruchow perturbacji (domyslnie 2)\n"
              << "  --time-limit <SEC>    Limit czasu w sekundach (0 = bez limitu)\n"
              << "  --max-found <N>       Stop po znalezieniu N nowych grafow (0 = bez limitu)\n"
              << "  -h, --help            Wyswietla te pomoc\n";
}

} // namespace

int main(int argc, char* argv[]) {
    SAConfig cfg;
    cfg.num_threads = omp_get_max_threads();
    cfg.seed = std::random_device{}();
    std::string mode_str = "auto";
    std::string pot_str = "sqrt";
    bool user_set_t0 = false;
    bool user_set_tmin = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& prefix) -> std::string {
            if (arg.rfind(prefix, 0) == 0 && arg.size() > prefix.size() && arg[prefix.size()] == '=') {
                return arg.substr(prefix.size() + 1);
            }
            if (arg == prefix && i + 1 < argc) {
                return argv[++i];
            }
            return "";
        };

        if (arg == "-h" || arg == "--help") {
            print_help(argv[0], cfg.num_threads);
            return 0;
        } else if (std::string v = next_val("-n"); !v.empty()) {
            cfg.n = std::stoi(v);
        } else if (std::string v = next_val("-m"); !v.empty()) {
            cfg.m = std::stoi(v);
        } else if (std::string v = next_val("-k"); !v.empty()) {
            cfg.m = std::stoi(v);
        } else if (std::string v = next_val("--mode"); !v.empty()) {
            mode_str = v;
        } else if (std::string v = next_val("--potential"); !v.empty()) {
            pot_str = v;
        } else if (std::string v = next_val("-t"); !v.empty()) {
            cfg.num_threads = std::stoi(v);
        } else if (std::string v = next_val("--threads"); !v.empty()) {
            cfg.num_threads = std::stoi(v);
        } else if (std::string v = next_val("-s"); !v.empty()) {
            cfg.seed = std::stoull(v);
        } else if (std::string v = next_val("--seed"); !v.empty()) {
            cfg.seed = std::stoull(v);
        } else if (std::string v = next_val("-o"); !v.empty()) {
            cfg.output_file = v;
        } else if (std::string v = next_val("--output"); !v.empty()) {
            cfg.output_file = v;
        } else if (std::string v = next_val("--exclude"); !v.empty()) {
            cfg.exclude_file = v;
        } else if (std::string v = next_val("--t0"); !v.empty()) {
            cfg.t0 = std::stod(v);
            user_set_t0 = true;
        } else if (std::string v = next_val("--tmin"); !v.empty()) {
            cfg.tmin = std::stod(v);
            user_set_tmin = true;
        } else if (std::string v = next_val("--alpha"); !v.empty()) {
            cfg.alpha = std::stod(v);
        } else if (std::string v = next_val("--steps-per-temp"); !v.empty()) {
            cfg.steps_per_temp = std::stoi(v);
        } else if (std::string v = next_val("--max-reheats"); !v.empty()) {
            cfg.max_reheats = std::stoi(v);
        } else if (std::string v = next_val("--reheat-patience"); !v.empty()) {
            cfg.reheat_patience = std::stoi(v);
        } else if (std::string v = next_val("--polish-steps"); !v.empty()) {
            cfg.polish_steps = std::stoi(v);
        } else if (std::string v = next_val("--tabu-tenure"); !v.empty()) {
            cfg.tabu_tenure = std::stoi(v);
        } else if (std::string v = next_val("--kick-steps"); !v.empty()) {
            cfg.kick_steps = std::stoi(v);
        } else if (std::string v = next_val("--time-limit"); !v.empty()) {
            cfg.time_limit_sec = std::stod(v);
        } else if (std::string v = next_val("--max-found"); !v.empty()) {
            cfg.max_found = std::stoi(v);
        } else {
            std::cerr << "UWAGA: Nieznana opcja: " << arg << "\n";
        }
    }

    if (pot_str == "sqrt" || pot_str == "l0.5") {
        cfg.potential = PotentialMode::Sqrt;
    } else if (pot_str == "l1") {
        cfg.potential = PotentialMode::L1;
        if (!user_set_t0) cfg.t0 = 0.18;
        if (!user_set_tmin) cfg.tmin = 0.001;
    } else if (pot_str == "hybrid") {
        cfg.potential = PotentialMode::Hybrid;
        if (!user_set_t0) cfg.t0 = 0.30;
        if (!user_set_tmin) cfg.tmin = 0.003;
    } else {
        std::cerr << "BLAD: Nieznany potencjal: " << pot_str << " (dozwolone: sqrt, hybrid, l1)\n";
        return 1;
    }

    if (cfg.n < 3 || cfg.n > 32) {
        std::cerr << "BLAD: Liczba wierzcholkow n musi byc w przedziale [3, 32].\n";
        return 1;
    }
    int max_edges = cfg.n * (cfg.n - 1) / 2;
    if (cfg.m < cfg.n - 1 || cfg.m > max_edges) {
        std::cerr << "BLAD: Liczba krawedzi m musi byc w przedziale [" << cfg.n - 1 << ", " << max_edges << "].\n";
        return 1;
    }
    if (cfg.num_threads < 1) {
        std::cerr << "BLAD: Liczba watkow musi byc >= 1.\n";
        return 1;
    }
    if (cfg.t0 <= 0.0 || cfg.tmin <= 0.0 || cfg.tmin >= cfg.t0) {
        std::cerr << "BLAD: Wymagane 0 < tmin < t0.\n";
        return 1;
    }
    if (cfg.alpha <= 0.0 || cfg.alpha >= 1.0) {
        std::cerr << "BLAD: Wspolczynnik alpha musi byc w przedziale (0, 1).\n";
        return 1;
    }

    if (mode_str == "auto") {
        cfg.is_regular = ((2 * cfg.m) % cfg.n == 0);
    } else if (mode_str == "regular") {
        if ((2 * cfg.m) % cfg.n != 0) {
            std::cerr << "BLAD: 2*m (" << 2 * cfg.m << ") nie jest podzielne przez n (" << cfg.n << ") dla trybu regularnego!\n";
            return 1;
        }
        cfg.is_regular = true;
    } else if (mode_str == "general") {
        cfg.is_regular = false;
    } else {
        std::cerr << "BLAD: Nieznany tryb: " << mode_str << "\n";
        return 1;
    }

    if (cfg.output_file.empty()) {
        cfg.output_file = "wyniki_sa_N=" + std::to_string(cfg.n) + "_M=" + std::to_string(cfg.m) + ".txt";
    }
    g_output_filename = cfg.output_file;
    g_top3_filename = "TOP3_SA_N=" + std::to_string(cfg.n) + "_M=" + std::to_string(cfg.m) + ".txt";

    load_graphs_to_known(g_output_filename, cfg.n);
    if (!cfg.exclude_file.empty()) {
        load_graphs_to_known(cfg.exclude_file, cfg.n);
    }
    load_existing_top3(g_top3_filename, cfg.n);

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    omp_set_num_threads(cfg.num_threads);
    g_thread_temps = std::vector<std::atomic<double>>(cfg.num_threads);
    for (int i = 0; i < cfg.num_threads; ++i) {
        g_thread_temps[i].store(cfg.t0, std::memory_order_relaxed);
    }

    auto start_time = std::chrono::steady_clock::now();

    std::thread telemetry_thread([&]() {
        auto prev_time = start_time;
        long long prev_steps = 0;

        while (!g_stop_requested.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - start_time).count();

            if (cfg.time_limit_sec > 0.0 && elapsed >= cfg.time_limit_sec) {
                g_stop_requested.store(true, std::memory_order_relaxed);
                break;
            }

            double dt = std::chrono::duration<double>(now - prev_time).count();
            if (dt < 0.95) continue;
            prev_time = now;

            long long steps = g_total_steps.load(std::memory_order_relaxed);
            long long restarts = g_total_restarts.load(std::memory_order_relaxed);
            double speed = (dt > 0.0) ? ((steps - prev_steps) / dt) : 0.0;
            prev_steps = steps;
            double best_e = g_global_best_energy.load(std::memory_order_relaxed);
            int session_cnt = g_session_found.load(std::memory_order_relaxed);

            std::cerr << std::fixed << std::setprecision(1)
                      << "[" << std::setw(5) << elapsed << "s] "
                      << "Kroki: " << steps << " (" << (speed / 1000.0) << " k/s) | "
                      << "Restarty: " << restarts << " | "
                      << "Min E(G): " << std::setprecision(6) << best_e << " | "
                      << "Spojne calkowite: " << session_cnt << "\r" << std::flush;
        }
    });

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        run_sa_worker(tid, cfg);
    }

    g_stop_requested.store(true, std::memory_order_relaxed);
    if (telemetry_thread.joinable()) telemetry_thread.join();

    std::cerr << "\n";

    return 0;
}
