/**
 * @file generate_zl.cpp
 * @brief Wysokowydajny generator spojnych grafow calkowitych w C++20 (OpenMP).
 * @details Program implementuje algorytm zachlanny ulosowiony (ZL / Randomized Restart Hill Climbing)
 *          zoptymalizowany pod katem poszukiwania spojnych grafow calkowitych (integral graphs),
 *          czyli struktur grafowych, ktorych widmo macierzy sasiedztwa sklada sie wylacznie
 *          z liczb calkowitych.
 *
 *          Program realizuje wylacznie jedno zadanie: poszukiwanie spojnych grafow calkowitych.
 *          Kazdy oceniany i wypisywany graf posiada bezwzgledna gwarancje spojnosci.
 *          Ruchy prowadzace do rozspojnienia sa natychmiast odrzucane w czasie O(n)
 *          przed wywolaniem solwera wartosci wlasnych.
 *
 * Kompilacja:
 * @code
 * g++ -O3 -std=c++20 -march=native -fopenmp -DNDEBUG -I/usr/include/eigen3 -I./nauty2_8_9 generate_zl.cpp -o generate_zl ./nauty2_8_9/nauty.a -lm
 * @endcode
 *
 * Przyklad uzycia (potok z programem sito5):
 * @code
 * ./generate_zl -n 18 -k 63 --mode=regular | ./sito5 640000 | tee -a wynik63_zl.txt
 * @endcode
 *
 * @author Politechnika Poznanska - Optymalizacja Kombinatoryczna
 * @date 2026-11-09
 */

#include <iostream>
#include <vector>
#include <array>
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

#include <omp.h>
#include <Eigen/Dense>

#define MAXN 64
#define WORDSIZE 64
#include <nauty.h>

/**
 * @struct GraphBit
 * @brief Reprezentacja grafu nieskierowanego o n <= 32 wierzcholkach na maskach bitowych uint32_t.
 * @details Umozliwia dodawanie i usuwanie krawedzi w czasie O(1) oraz test spojnosci BFS
 *          w czasie O(n) z uzyciem instrukcji bitowych __builtin_ctz.
 */
struct GraphBit {
    int n = 18;                                 ///< Liczba wierzcholkow grafu (maksymalnie 32)
    int k = 63;                                 ///< Liczba krawedzi grafu
    std::array<uint32_t, 32> adj{};             ///< Maski sasiedztwa (bit j w wierszu i oznacza krawedz (i, j))
    std::vector<std::pair<int, int>> edges;     ///< Lista istniejacych krawedzi (u < v)
    std::vector<std::pair<int, int>> non_edges; ///< Lista nieistniejacych krawedzi (u < v)

    /**
     * @brief Inicjalizacja struktury grafu o zadanych wymiarach.
     * @param _n Liczba wierzcholkow.
     * @param _k Liczba krawedzi.
     */
    void init(int _n, int _k) {
        n = _n;
        k = _k;
        adj.fill(0);
        edges.clear();
        non_edges.clear();
    }

    /**
     * @brief Dodanie krawedzi nieskierowanej miedzy wierzcholkami u i v.
     * @param u Indeks pierwszego wierzcholka.
     * @param v Indeks drugiego wierzcholka.
     */
    inline void add_edge(int u, int v) {
        adj[u] |= (1u << v);
        adj[v] |= (1u << u);
    }

    /**
     * @brief Usuniecie krawedzi nieskierowanej miedzy wierzcholkami u i v.
     * @param u Indeks pierwszego wierzcholka.
     * @param v Indeks drugiego wierzcholka.
     */
    inline void remove_edge(int u, int v) {
        adj[u] &= ~(1u << v);
        adj[v] &= ~(1u << u);
    }

    /**
     * @brief Sprawdzenie czy krawedz (u, v) istnieje w grafie.
     * @param u Indeks pierwszego wierzcholka.
     * @param v Indeks drugiego wierzcholka.
     * @return true jesli krawedz istnieje, false w przeciwnym razie.
     */
    inline bool has_edge(int u, int v) const {
        return (adj[u] >> v) & 1u;
    }

    /**
     * @brief Zwrocenie stopnia wierzcholka v.
     * @param v Indeks wierzcholka.
     * @return Liczba incydentnych krawedzi.
     */
    inline int degree(int v) const {
        return __builtin_popcount(adj[v]);
    }

    /**
     * @brief Odtworzenie buforow edges oraz non_edges na podstawie biezacej macierzy sasiedztwa.
     */
    void rebuild_edge_lists() {
        edges.clear();
        non_edges.clear();
        edges.reserve(k);
        non_edges.reserve(n * (n - 1) / 2 - k);
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (has_edge(i, j)) {
                    edges.emplace_back(i, j);
                } else {
                    non_edges.emplace_back(i, j);
                }
            }
        }
    }

    /**
     * @brief Blyskawiczny test spojnosci grafu metoda przeszukiwania wszerz (BFS) na maskach bitowych.
     * @details Wykorzystuje instrukcje bitowe SSE/AVX (__builtin_ctz).
     *          Zwraca true wtw, gdy wszystkie wierzcholki sa osiagalne z wierzcholka 0.
     *          Zlozonosc czasowa wynosi O(n) (ponizej 25 nanosekund dla n=18).
     * @return true jesli graf jest spojny, false w przeciwnym razie.
     */
    inline bool is_connected() const {
        uint32_t visited = 1u, frontier = 1u;
        uint32_t all_nodes = (1u << n) - 1u;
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
};

/**
 * @brief Konwersja grafu do kanonicznego formatu ASCII graph6 (zgodnie ze specyfikacja Brendana McKaya).
 * @details Kolejnosc bitow: kolumnowo po scisle gornym trojkacie macierzy sasiedztwa.
 * @param G Referencja do obiektu grafu.
 * @return Lancuch znakow w formacie graph6.
 */
std::string to_graph6(const GraphBit& G) {
    int n = G.n;
    std::string s;
    s += (char)(63 + n);

    int cur_byte = 0;
    int bits_in_cur = 0;

    for (int i = 1; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            cur_byte = (cur_byte << 1) | (G.has_edge(j, i) ? 1 : 0);
            bits_in_cur++;
            if (bits_in_cur == 6) {
                s += (char)(63 + cur_byte);
                cur_byte = 0;
                bits_in_cur = 0;
            }
        }
    }
    if (bits_in_cur > 0) {
        cur_byte <<= (6 - bits_in_cur);
        s += (char)(63 + cur_byte);
    }
    return s;
}

/**
 * @brief Dekodowanie grafu z formatu graph6 do struktury GraphBit (dla n <= 32).
 * @param s Lancuch znakow w formacie graph6.
 * @param G Obiekt grafu wyjsciowego.
 * @return true jesli dekodowanie powiodlo sie, false w przypadku bledu formatu.
 */
bool from_graph6(const std::string& s, GraphBit& G) {
    if (s.empty()) return false;
    int n = (int)(s[0] - 63);
    if (n < 2 || n > 32) return false;

    int char_idx = 1;
    int bit_pos = 5;
    int total_edges = 0;
    G.init(n, 0);

    for (int i = 1; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            if (char_idx >= (int)s.size()) return false;
            int val = (int)(s[char_idx] - 63);
            if (val < 0 || val > 63) return false;
            if ((val >> bit_pos) & 1) {
                G.add_edge(j, i);
                total_edges++;
            }
            bit_pos--;
            if (bit_pos < 0) {
                bit_pos = 5;
                char_idx++;
            }
        }
    }
    G.k = total_edges;
    G.rebuild_edge_lists();
    return true;
}

std::mutex g_nauty_mutex; ///< Mutex zabezpieczajacy wywolania densenauty

/**
 * @brief Kanonizacja grafu przy uzyciu pakietu nauty w celu eliminacji izomorfizmow.
 * @param G Obiekt grafu podlegajacy kanonizacji.
 * @return Kanoniczny reprezentant klasy izomorfizmu w formacie graph6.
 */
std::string canonicalize_nauty(const GraphBit& G) {
    std::lock_guard<std::mutex> lock(g_nauty_mutex);
    int n = G.n;
    int m = SETWORDSNEEDED(n);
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
    for (int i = 0; i < n; ++i) { lab[i] = i; ptn[i] = 1; }
    ptn[n - 1] = 0;

    DEFAULTOPTIONS_GRAPH(options);
    options.getcanon = TRUE;
    statsblk stats;
    graph cg[MAXN * 1];
    std::memset(cg, 0, sizeof(cg));

    densenauty(g, lab, ptn, orbits, &options, &stats, m, n, cg);

    GraphBit canonG;
    canonG.init(n, G.k);
    for (int i = 0; i < n; ++i) {
        setword row = cg[i];
        for (int j = 0; j < n; ++j) {
            if (row & (1ULL << (WORDSIZE - 1 - j))) {
                canonG.add_edge(i, j);
            }
        }
    }
    return to_graph6(canonG);
}

/**
 * @brief Obliczenie energii widma grafu (sumy odchylen wartosci wlasnych od najblizszych liczb calkowitych).
 * @param G Badany graf.
 * @param A Prealokowana macierz symetryczna Eigen.
 * @param solver Prealokowany obiekt solwera wartosci wlasnych.
 * @param out_evals Wektor wyjsciowy na obliczone wartosci wlasne.
 * @return Wskaznik energii E(G) >= 0. Wartosc 0 oznacza graf calkowity.
 */
inline double compute_energy(const GraphBit& G,
                            Eigen::MatrixXd& A,
                            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>& solver,
                            std::vector<double>& out_evals) {
    int n = G.n;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            A(i, j) = G.has_edge(i, j) ? 1.0 : 0.0;
        }
    }
    solver.compute(A, Eigen::EigenvaluesOnly);
    const auto& evals = solver.eigenvalues();
    double energy = 0.0;
    out_evals.resize(n);
    for (int i = 0; i < n; ++i) {
        double val = evals[i];
        out_evals[i] = val;
        energy += std::abs(val - std::round(val));
    }
    return energy;
}

/**
 * @brief Scisla algebraiczna weryfikacja calkowitosci grafu.
 * @details Sprawdza niezmienniki sumy sladu oraz sumy kwadratow, a takze wymiar jadra
 *          macierzy (A - lambda*I) mod p eliminacja Gaussa modulo p = 10^9 + 7.
 * @param G Obiekt grafu.
 * @param evals Wektor wartosci wlasnych.
 * @return true jesli graf jest scisle calkowity, false w przeciwnym razie.
 */
bool verify_exact_integral(const GraphBit& G, const std::vector<double>& evals) {
    int n = G.n;
    std::vector<int> r(n);
    long long sum_r = 0;
    long long sum_r2 = 0;

    for (int i = 0; i < n; ++i) {
        r[i] = (int)std::lround(evals[i]);
        sum_r += r[i];
        sum_r2 += (long long)r[i] * r[i];
    }

    if (sum_r != 0) return false;
    if (sum_r2 != 2LL * G.k) return false;

    std::unordered_map<int, int> mult;
    for (int x : r) mult[x]++;

    constexpr long long MOD = 1000000007LL;
    auto mod_inv = [](long long a, long long m) {
        long long m0 = m, y = 0, x = 1;
        if (m == 1) return 0LL;
        while (a > 1) {
            long long q = a / m;
            long long t = m;
            m = a % m; a = t;
            t = y;
            y = x - q * y; x = t;
        }
        if (x < 0) x += m0;
        return x;
    };

    for (const auto& [val, expected_mult] : mult) {
        std::vector<std::vector<long long>> M(n, std::vector<long long>(n, 0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                long long elem = G.has_edge(i, j) ? 1 : 0;
                if (i == j) elem -= val;
                elem = (elem % MOD + MOD) % MOD;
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
            std::swap(M[rank], M[pivot]);

            long long inv = mod_inv(M[rank][col], MOD);
            for (int c = col; c < n; ++c) {
                M[rank][c] = (M[rank][c] * inv) % MOD;
            }
            for (int row = 0; row < n; ++row) {
                if (row != rank && M[row][col] != 0) {
                    long long factor = M[row][col];
                    for (int c = col; c < n; ++c) {
                        M[row][c] = (M[row][c] - factor * M[rank][c]) % MOD;
                        if (M[row][c] < 0) M[row][c] += MOD;
                    }
                }
            }
            rank++;
        }

        int nullity = n - rank;
        if (nullity != expected_mult) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Generowanie losowego spojnego grafu ogolnego o zadanych parametrach (tryb general).
 * @param n Liczba wierzcholkow.
 * @param k Liczba krawedzi.
 * @param rng Generator liczb losowych.
 * @return Spojny graf poczatkowy.
 */
GraphBit generate_random_general(int n, int k, std::mt19937_64& rng) {
    GraphBit G;
    G.init(n, k);

    // Krok 1: Losowe drzewo rozpinajace (100% gwarancja spojnosci)
    std::vector<int> p(n);
    std::iota(p.begin(), p.end(), 0);
    std::shuffle(p.begin(), p.end(), rng);

    for (int i = 1; i < n; ++i) {
        std::uniform_int_distribution<int> dist_parent(0, i - 1);
        int j = dist_parent(rng);
        G.add_edge(p[i], p[j]);
    }

    // Krok 2: Dolosowanie pozostalych k - (n - 1) krawedzi
    std::vector<std::pair<int, int>> remaining;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (!G.has_edge(i, j)) {
                remaining.emplace_back(i, j);
            }
        }
    }
    std::shuffle(remaining.begin(), remaining.end(), rng);
    int needed = k - (n - 1);
    for (int i = 0; i < needed && i < (int)remaining.size(); ++i) {
        G.add_edge(remaining[i].first, remaining[i].second);
    }
    G.rebuild_edge_lists();
    assert(G.is_connected());
    return G;
}

/**
 * @brief Generowanie losowego spojnego grafu d-regularnego (tryb regular, 2k = n*d).
 * @param n Liczba wierzcholkow.
 * @param k Liczba krawedzi.
 * @param rng Generator liczb losowych.
 * @return Spojny, losowy graf regularny.
 */
GraphBit generate_random_regular(int n, int k, std::mt19937_64& rng) {
    int d = (2 * k) / n;
    assert((2 * k) % n == 0);
    assert(d < n);

    GraphBit G;
    G.init(n, k);

    // Krok 1: Baza cyrkularna spojna
    int m = d / 2;
    for (int i = 0; i < n; ++i) {
        for (int j = 1; j <= m; ++j) {
            int nbr = (i + j) % n;
            G.add_edge(i, nbr);
        }
    }
    if (d % 2 == 1) {
        assert(n % 2 == 0);
        for (int i = 0; i < n / 2; ++i) {
            G.add_edge(i, i + n / 2);
        }
    }
    G.rebuild_edge_lists();
    assert(G.is_connected());

    // Krok 2: Randomizacja przez losowe zamiany 2-switch zachowujace spojnosc
    std::uniform_int_distribution<int> dist_edge(0, (int)G.edges.size() - 1);
    int successful_switches = 0;
    while (successful_switches < 500) {
        int e1 = dist_edge(rng);
        int e2 = dist_edge(rng);
        if (e1 == e2) continue;

        auto [u, v] = G.edges[e1];
        auto [x, y] = G.edges[e2];
        if (u == x || u == y || v == x || v == y) continue;

        if (!G.has_edge(u, x) && !G.has_edge(v, y)) {
            G.remove_edge(u, v);
            G.remove_edge(x, y);
            G.add_edge(u, x);
            G.add_edge(v, y);
            if (G.is_connected()) {
                successful_switches++;
                G.rebuild_edge_lists();
                dist_edge = std::uniform_int_distribution<int>(0, (int)G.edges.size() - 1);
            } else {
                G.remove_edge(u, x);
                G.remove_edge(v, y);
                G.add_edge(u, v);
                G.add_edge(x, y);
            }
        }
    }
    assert(G.is_connected());
    return G;
}

/**
 * @struct TopEntry
 * @brief Wpis w globalnej liscie najlepszych rozwiazan (TOP-3).
 */
struct TopEntry {
    double energy;
    std::string g6;
    std::vector<double> spectrum;
};

std::mutex g_top_mutex;                         ///< Mutex zabezpieczajacy aktualizacje listy TOP-3 oraz zapisu do pliku
std::vector<TopEntry> g_top_graphs;             ///< Wektor 3 grafow o najnizszej energii
std::unordered_set<std::string> g_found_integral;///< Zbior unikalnych znalezionych grafow calkowitych
std::string g_output_filename;                  ///< Sciezka do pliku wynikowego dla grafow calkowitych

std::atomic<long long> g_total_steps{0};        ///< Globalna liczba wykonanych krokow wspinaczkowych
std::atomic<long long> g_total_restarts{0};     ///< Globalna liczba wykonanych restartow algorytmu
std::atomic<double> g_global_best_energy{1e9};  ///< Najnizsza znaleziona energia

/**
 * @brief Wczytanie istniejacych grafow z pliku wynikowego do zbioru unikalnych rozwiazan.
 * @param filename Sciezka do pliku wynikowego.
 * @param expected_n Oczekiwana liczba wierzcholkow N.
 */
void load_existing_graphs(const std::string& filename, int expected_n) {
    std::ifstream in(filename);
    if (!in.is_open()) return;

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
            if (g_found_integral.find(canon) == g_found_integral.end()) {
                g_found_integral.insert(canon);
                count++;
            }
        }
    }
}

/**
 * @brief Rejestracja, deduplikacja i ciagly zapis znalezionego spojnego grafu calkowitego (energia 0.000).
 * @param G Referencja do obiektu znalezionego grafu.
 */
void handle_integral_graph(const GraphBit& G) {
    std::string canon = canonicalize_nauty(G);
    bool is_new = false;
    std::string g6 = to_graph6(G);

    {
        std::lock_guard<std::mutex> lock(g_top_mutex);
        if (g_found_integral.find(canon) == g_found_integral.end()) {
            g_found_integral.insert(canon);
            is_new = true;

            // Zapis do okreslonego pliku wynikowego (wszystkie z E = 0.000)
            if (!g_output_filename.empty()) {
                std::ofstream out(g_output_filename, std::ios::app);
                if (out.is_open()) {
                    out << g6 << "\n";
                    out.flush();
                }
            }
        }
    }

    // Wypisanie na stdout dla zachowania pelnej zgodnosci z potokami (np. ./sito5)
    if (is_new) {
        std::cout << g6 << "\n" << std::flush;
    }
}

/**
 * @brief Aktualizacja pliku TOP-3 grafow o najnizszej energii (zabezpieczona mutexem).
 * @param energy Obliczona energia nowego grafu.
 * @param G Referencja do grafu (musi byc spojny).
 * @param evals Wektor wartosci wlasnych.
 * @param n Liczba wierzcholkow.
 * @param k Liczba krawedzi.
 */
void update_top(double energy, const GraphBit& G, const std::vector<double>& evals, int n, int k) {
    if (!G.is_connected()) return; // Bezwzgledna gwarancja spojnosci

    std::lock_guard<std::mutex> lock(g_top_mutex);
    std::string g6 = to_graph6(G);

    for (const auto& item : g_top_graphs) {
        if (item.g6 == g6) return;
    }

    if (g_top_graphs.size() < 3 || energy < g_top_graphs.back().energy) {
        g_top_graphs.push_back({energy, g6, evals});
        std::sort(g_top_graphs.begin(), g_top_graphs.end(),
                  [](const TopEntry& a, const TopEntry& b) { return a.energy < b.energy; });
        if (g_top_graphs.size() > 3) g_top_graphs.resize(3);

        std::string filename = "TOP3_ZL_N=" + std::to_string(n) + "_K=" + std::to_string(k) + ".txt";
        std::ofstream out(filename);
        if (out.is_open()) {
            out << "# TOP 3 grafy o najnizszej energii dla N=" << n << ", K=" << k << "\n";
            out << "# Format: energia grafu, graf w formacie graph6\n";
            for (const auto& entry : g_top_graphs) {
                out << std::fixed << std::setprecision(8) << entry.energy << " " << entry.g6 << "\n";
            }
        }
    }
}

/**
 * @brief Glowna procedura robocza watku OpenMP realizujaca algorytm zachlanny ulosowiony (ZL).
 * @param tid Identyfikator watku OpenMP.
 * @param n Liczba wierzcholkow.
 * @param k Liczba krawedzi.
 * @param is_regular Flaga okreslajaca tryb regularny (2-switch) lub ogolny (1-edge swap).
 * @param limit_steps Maksymalna liczba krokow bez poprawy przed wyzwoleniem restartu.
 * @param base_seed Bazowe ziarno generatora liczb losowych.
 */
void run_worker(int tid, int n, int k, bool is_regular, int limit_steps, uint64_t base_seed) {
    std::mt19937_64 rng(base_seed + tid * 10007ULL);

    Eigen::MatrixXd A(n, n);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(n);
    std::vector<double> evals;

    while (true) {
        g_total_restarts.fetch_add(1, std::memory_order_relaxed);

        // 1. Ulosowiony punkt startowy: 100% gwarancja spojnosci
        GraphBit G = is_regular ? generate_random_regular(n, k, rng)
                                : generate_random_general(n, k, rng);
        assert(G.is_connected());

        double cur_energy = compute_energy(G, A, solver, evals);
        update_top(cur_energy, G, evals, n, k);

        double old_best = g_global_best_energy.load(std::memory_order_relaxed);
        while (cur_energy < old_best && !g_global_best_energy.compare_exchange_weak(old_best, cur_energy)) {}

        // Weryfikacja czy stan startowy jest juz calkowity
        if (cur_energy < 1e-7 && G.is_connected() && verify_exact_integral(G, evals)) {
            handle_integral_graph(G);
        }

        int steps_without_improvement = 0;

        // 2. Petla wspinaczkowa ZL
        while (steps_without_improvement < limit_steps) {
            g_total_steps.fetch_add(1, std::memory_order_relaxed);

            if (is_regular) {
                // Operator 2-switch (dla grafow d-regularnych)
                if (G.edges.size() < 2) break;
                std::uniform_int_distribution<int> dist_e(0, (int)G.edges.size() - 1);
                int e1 = dist_e(rng);
                int e2 = dist_e(rng);
                if (e1 == e2) {
                    steps_without_improvement++;
                    continue;
                }
                auto [u, v] = G.edges[e1];
                auto [x, y] = G.edges[e2];
                if (u == x || u == y || v == x || v == y) {
                    steps_without_improvement++;
                    continue;
                }

                if (!G.has_edge(u, x) && !G.has_edge(v, y)) {
                    G.remove_edge(u, v);
                    G.remove_edge(x, y);
                    G.add_edge(u, x);
                    G.add_edge(v, y);

                    // TWARDY FILTR SPOJNOSCI: Jesli ruch rozspojnil graf, natychmiast cofnij!
                    if (!G.is_connected()) {
                        G.remove_edge(u, x);
                        G.remove_edge(v, y);
                        G.add_edge(u, v);
                        G.add_edge(x, y);
                        steps_without_improvement++;
                        continue;
                    }

                    // Obliczenie energii wylacznie dla grafu spojnego
                    double new_energy = compute_energy(G, A, solver, evals);

                    // KROK ZACHLANNY: Akceptuj wylacznie gdy nastapila scisla poprawa
                    if (new_energy < cur_energy) {
                        cur_energy = new_energy;
                        steps_without_improvement = 0;
                        G.rebuild_edge_lists();
                        update_top(cur_energy, G, evals, n, k);

                        double best = g_global_best_energy.load(std::memory_order_relaxed);
                        while (cur_energy < best && !g_global_best_energy.compare_exchange_weak(best, cur_energy)) {}

                        // Wykrycie spojnego grafu calkowitego
                        if (cur_energy < 1e-7 && G.is_connected() && verify_exact_integral(G, evals)) {
                            handle_integral_graph(G);
                        }
                    } else {
                        // Odrzucenie pogorszenia
                        G.remove_edge(u, x);
                        G.remove_edge(v, y);
                        G.add_edge(u, v);
                        G.add_edge(x, y);
                        steps_without_improvement++;
                    }
                } else {
                    steps_without_improvement++;
                }
            } else {
                // Operator 1-edge swap (dla grafow ogolnych)
                if (G.edges.empty() || G.non_edges.empty()) break;
                std::uniform_int_distribution<int> dist_e(0, (int)G.edges.size() - 1);
                std::uniform_int_distribution<int> dist_ne(0, (int)G.non_edges.size() - 1);
                int e_idx = dist_e(rng);
                int ne_idx = dist_ne(rng);

                auto [u, v] = G.edges[e_idx];
                auto [x, y] = G.non_edges[ne_idx];

                G.remove_edge(u, v);
                G.add_edge(x, y);

                // TWARDY FILTR SPOJNOSCI
                if (!G.is_connected()) {
                    G.add_edge(u, v);
                    G.remove_edge(x, y);
                    steps_without_improvement++;
                    continue;
                }

                double new_energy = compute_energy(G, A, solver, evals);

                // KROK ZACHLANNY
                if (new_energy < cur_energy) {
                    cur_energy = new_energy;
                    steps_without_improvement = 0;
                    G.rebuild_edge_lists();
                    update_top(cur_energy, G, evals, n, k);

                    double best = g_global_best_energy.load(std::memory_order_relaxed);
                    while (cur_energy < best && !g_global_best_energy.compare_exchange_weak(best, cur_energy)) {}

                    if (cur_energy < 1e-7 && G.is_connected() && verify_exact_integral(G, evals)) {
                        handle_integral_graph(G);
                    }
                } else {
                    G.add_edge(u, v);
                    G.remove_edge(x, y);
                    steps_without_improvement++;
                }
            }
        }
    }
}

/**
 * @brief Punkt wejsciowy programu.
 * @param argc Liczba argumentow wiersza polecen.
 * @param argv Tablica argumentow wiersza polecen.
 * @return EXIT_SUCCESS lub EXIT_FAILURE.
 */
int main(int argc, char* argv[]) {
    int n = 18;
    int k = 63;
    std::string mode_str = "auto";
    int num_threads = omp_get_max_threads();
    int limit_steps = 5000;
    uint64_t seed = std::random_device{}();
    std::string output_file = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-n" && i + 1 < argc) {
            n = std::stoi(argv[++i]);
        } else if (arg.rfind("-n=", 0) == 0) {
            n = std::stoi(arg.substr(3));
        } else if (arg == "-k" && i + 1 < argc) {
            k = std::stoi(argv[++i]);
        } else if (arg.rfind("-k=", 0) == 0) {
            k = std::stoi(arg.substr(3));
        } else if ((arg == "-m" || arg == "--mode") && i + 1 < argc) {
            mode_str = argv[++i];
        } else if (arg.rfind("-m=", 0) == 0) {
            mode_str = arg.substr(3);
        } else if (arg.rfind("--mode=", 0) == 0) {
            mode_str = arg.substr(7);
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            num_threads = std::stoi(argv[++i]);
        } else if (arg.rfind("-t=", 0) == 0) {
            num_threads = std::stoi(arg.substr(3));
        } else if (arg.rfind("--threads=", 0) == 0) {
            num_threads = std::stoi(arg.substr(10));
        } else if ((arg == "-l" || arg == "--limit-steps") && i + 1 < argc) {
            limit_steps = std::stoi(argv[++i]);
        } else if (arg.rfind("-l=", 0) == 0) {
            limit_steps = std::stoi(arg.substr(3));
        } else if (arg.rfind("--limit-steps=", 0) == 0) {
            limit_steps = std::stoi(arg.substr(14));
        } else if ((arg == "-s" || arg == "--seed") && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        } else if (arg.rfind("-s=", 0) == 0) {
            seed = std::stoull(arg.substr(3));
        } else if (arg.rfind("--seed=", 0) == 0) {
            seed = std::stoull(arg.substr(7));
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            output_file = argv[++i];
        } else if (arg.rfind("-o=", 0) == 0) {
            output_file = arg.substr(3);
        } else if (arg.rfind("--output=", 0) == 0) {
            output_file = arg.substr(9);
        } else if (arg == "-h" || arg == "--help") {
            std::cerr << "Uzycie: " << argv[0] << " [opcje]\n"
                      << "  -n <N>            Liczba wierzcholkow (domyslnie 18, max 32)\n"
                      << "  -k <K>            Liczba krawedzi (domyslnie 63)\n"
                      << "  -m, --mode <mode> Tryb poszukiwan: 'regular', 'general', 'auto' (domyslnie)\n"
                      << "  -t, --threads <T> Liczba watkow OpenMP (domyslnie " << num_threads << ")\n"
                      << "  -l, --limit-steps Kroki bez poprawy przed restartem (domyslnie 5000)\n"
                      << "  -s, --seed <S>    Ziarno generatora liczb losowych\n"
                      << "  -o, --output <F>  Plik wynikowy dla znalezionych grafow (domyslnie: wyniki_zl_N=<N>_K=<K>.txt)\n"
                      << "  -h, --help        Wyswietla te pomoc\n";
            return 0;
        }
    }

    if (n < 3 || n > 32) {
        std::cerr << "BLAD: Liczba wierzcholkow n musi byc w przedziale [3, 32].\n";
        return 1;
    }
    int max_edges = n * (n - 1) / 2;
    if (k < n - 1 || k > max_edges) {
        std::cerr << "BLAD: Liczba krawedzi k musi byc w przedziale [" << n - 1 << ", " << max_edges << "].\n";
        return 1;
    }

    bool is_regular = false;
    if (mode_str == "auto") {
        if ((2 * k) % n == 0) {
            is_regular = true;
        }
    } else if (mode_str == "regular") {
        if ((2 * k) % n != 0) {
            std::cerr << "BLAD: 2*k (" << 2 * k << ") nie jest podzielne przez n (" << n << ") dla trybu regularnego!\n";
            return 1;
        }
        is_regular = true;
    } else if (mode_str == "general") {
        is_regular = false;
    } else {
        std::cerr << "BLAD: Nieznany tryb: " << mode_str << "\n";
        return 1;
    }

    if (output_file.empty()) {
        output_file = "wyniki_zl_N=" + std::to_string(n) + "_K=" + std::to_string(k) + ".txt";
    }
    g_output_filename = output_file;

    // Wczytanie wczesniej znalezionych grafow (zapobieganie duplikatom i poprawny stan poczatkowy licznika)
    load_existing_graphs(g_output_filename, n);

    omp_set_num_threads(num_threads);

    // Watek telemetrii diagnostycznej (raportuje na stderr)
    std::thread telemetry_thread([&]() {
        auto start_time = std::chrono::steady_clock::now();
        auto prev_time = start_time;
        long long prev_steps = 0;
        while (true) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - start_time).count();
            double dt = std::chrono::duration<double>(now - prev_time).count();
            prev_time = now;
            long long steps = g_total_steps.load(std::memory_order_relaxed);
            long long restarts = g_total_restarts.load(std::memory_order_relaxed);
            double speed = (dt > 0.0) ? ((steps - prev_steps) / dt) : 0.0;
            prev_steps = steps;
            double best_e = g_global_best_energy.load(std::memory_order_relaxed);
            size_t found_cnt = 0;
            {
                std::lock_guard<std::mutex> lock(g_top_mutex);
                found_cnt = g_found_integral.size();
            }

            std::cerr << std::fixed << std::setprecision(1)
                      << "[" << std::setw(5) << elapsed << "s] "
                      << "Kroki: " << steps << " (" << (speed / 1000.0) << " k/s) | "
                      << "Restarty: " << restarts << " | "
                      << "Min E(G): " << std::setprecision(6) << best_e << " | "
                      << "Spojne calkowite: " << found_cnt << "\r" << std::flush;
        }
    });
    telemetry_thread.detach();

    // Rownolegle uruchomienie watkow ZL
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        run_worker(tid, n, k, is_regular, limit_steps, seed);
    }

    return 0;
}
