// Track-grid detailed router kernel (optional; pnr_tool.algorithms.droute has a
// pure-Python mirror of this file, same algorithm, same tie-breaking).
//
// The routing space is a multi-layer grid of track crossings. Every layer has
// a preferred direction; wires only run along it, and vias join a node to the
// node at the same (x, y) on the layer above or below. Nets are routed one by
// one with A* (multi-source from the net's tree, multi-target to the next
// pin's access points), then negotiated-congestion rip-up and reroute
// (PathFinder) removes the remaining conflicts: two nets on one node, two
// nets closer than the layer's line-end spacing along a track, and via pads
// of two nets on neighbouring tracks.
//
// Floating-point sums are written in the same order as the Python mirror so
// both paths give identical routes.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

constexpr uint8_t F_WIRE_HARD = 1;   // nobody may use the node
constexpr uint8_t F_VIA_HARD = 2;    // nobody may put a via pad here
constexpr uint8_t F_WIRE_RESV = 4;   // only net resv[n] may use the node
constexpr uint8_t F_VIA_RESV = 8;    // only net resv[n] may put a via here
constexpr uint8_t F_SOFT_RESV = 16;  // other nets pay pin_pen (pin access)

constexpr double INF = std::numeric_limits<double>::infinity();

struct Layer {
    int dir;      // 0 = horizontal (wires along x), 1 = vertical
    int si, sj;   // base-grid stride of node columns / rows
    int ni, nj;   // node columns / rows
    int64_t off;  // first global node id
    double step;  // um between neighbouring nodes along the track
    double cf;    // cost factor per um of wire
    double cross; // um between neighbouring tracks
    double ww = 0.0;  // wrong-way cost factor (0 = no wrong-way jogs)
    int excl;     // other nets may not use nodes within this many steps along
    std::vector<std::pair<int, int>> via_cross;  // (along, cross) offsets: via-via conflict
};

struct HeapItem {
    double f;
    double g;
    int64_t seq;
    int32_t loc;
    // lowest f first; on ties the deeper node (larger g) first, so A* runs
    // straight down the many equal-cost Manhattan paths instead of flooding
    // their bounding box; then insertion order
    bool operator>(const HeapItem& o) const {
        if (f != o.f) return f > o.f;
        if (g != o.g) return g < o.g;
        return seq > o.seq;
    }
};

struct NetRoute {
    std::vector<int64_t> nodes;
    std::vector<uint8_t> via;          // per node: 1 if a via pad sits there
    std::vector<int64_t> ea, eb;       // edges (global ids)
    std::vector<int64_t> access;       // chosen access node per pin (-1 = none)
    bool failed = false;
};

class DRouter {
   public:
    DRouter(int nx, int ny, double x0, double y0, double dx, double dy,
            std::vector<std::tuple<int, int, int, double, int, std::vector<std::pair<int, int>>>> layers)
        : nx_(nx), ny_(ny), x0_(x0), y0_(y0), dx_(dx), dy_(dy) {
        int64_t off = 0;
        for (auto& t : layers) {
            Layer L;
            L.dir = std::get<0>(t);
            int ts = std::get<1>(t);  // track stride (cross direction)
            int as = std::get<2>(t);  // along stride
            L.cf = std::get<3>(t);
            L.excl = std::get<4>(t);
            L.via_cross = std::get<5>(t);
            if (L.dir == 0) {
                L.si = as;
                L.sj = ts;
            } else {
                L.si = ts;
                L.sj = as;
            }
            L.ni = (nx - 1) / L.si + 1;
            L.nj = (ny - 1) / L.sj + 1;
            L.off = off;
            L.step = (L.dir == 0) ? L.si * dx : L.sj * dy;
            L.cross = (L.dir == 0) ? L.sj * dy : L.si * dx;
            off += (int64_t)L.ni * L.nj;
            L_.push_back(L);
        }
        N_ = off;
        flags_.assign(N_, 0);
        resv_.assign(N_, -1);
        occ_.assign(N_, 0);
        vocc_.assign(N_, 0);
        hist_.assign(N_, 0.0);
        mark_.assign(N_, -1);
        owner_.assign(N_, -1);
    }

    int64_t num_nodes() const { return N_; }

    py::tuple layer_dims(int l) const {
        const Layer& L = L_[l];
        return py::make_tuple(L.si, L.sj, L.ni, L.nj, L.off);
    }

    void set_verbose(bool v) { verbose_ = v; }
    void set_patience(int p) { patience_ = p; }

    void set_wrong_way(std::vector<double> ww) {
        for (size_t l = 0; l < L_.size() && l < ww.size(); ++l) L_[l].ww = ww[l];
    }

    void set_flags(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> f,
                   py::array_t<int32_t, py::array::c_style | py::array::forcecast> r) {
        if ((int64_t)f.size() != N_ || (int64_t)r.size() != N_) throw std::invalid_argument("size mismatch");
        auto fa = f.unchecked<1>();
        auto ra = r.unchecked<1>();
        for (int64_t i = 0; i < N_; ++i) {
            flags_[i] = fa(i);
            resv_[i] = ra(i);
        }
    }

    void set_params(double via_cost, double pen_unit, double pin_pen, double hist_inc,
                    double pres0, double pres_mult, int max_iters, double margin0,
                    double margin1) {
        via_cost_ = via_cost;
        pen_ = pen_unit;
        pin_pen_ = pin_pen;
        hist_inc_ = hist_inc;
        pres0_ = pres0;
        pres_mult_ = pres_mult;
        max_iters_ = max_iters;
        margin0_ = margin0;
        margin1_ = margin1;
    }

    // pins: per net, list of pins; each pin a list of (node, cost).
    void set_nets(std::vector<std::vector<std::vector<std::pair<int64_t, double>>>> nets,
                  std::vector<std::vector<uint8_t>> pin_via) {
        pins_ = std::move(nets);
        pin_via_ = std::move(pin_via);
        routes_.assign(pins_.size(), NetRoute());
    }

    // Route ``order`` then negotiate. Returns per-iteration conflict counts.
    std::vector<int64_t> route(std::vector<int32_t> order) {
        std::vector<int64_t> history;
        {
            py::gil_scoped_release nogil;
            pres_ = pres0_;
            auto t0 = std::chrono::steady_clock::now();
            auto secs = [&]() {
                return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            };
            size_t cnt = 0;
            for (int32_t n : order) {
                double ts = secs();
                route_net(n);
                double te = secs() - ts;
                ++cnt;
                if (verbose_ && te > 0.5)
                    std::fprintf(stderr, "[droute] slow net %d: %zu pins %.2f s full=%d\n", n, pins_[n].size(), te, full_searches_);
                if (verbose_ && cnt % 2000 == 0) std::fprintf(stderr, "[droute] %zu nets %.1f s\n", cnt, secs());
            }
            if (verbose_) std::fprintf(stderr, "[droute] initial pass: %zu nets, %.1f s\n", order.size(), secs());
            std::vector<int32_t> rank(pins_.size(), 0);
            for (size_t k = 0; k < order.size(); ++k) rank[order[k]] = (int32_t)k;
            // keep the best solution seen; stop after ``patience_`` rounds without improvement
            size_t best_cnt = SIZE_MAX;
            std::vector<NetRoute> best_routes;
            int stall = 0;
            size_t last_cnt = 0;
            for (int it = 0; it <= max_iters_; ++it) {
                std::vector<int64_t> cnodes;
                std::vector<int32_t> cnets = find_conflicts(order, cnodes);
                history.push_back((int64_t)cnets.size());
                last_cnt = cnets.size();
                if (verbose_)
                    std::fprintf(stderr, "[droute] iter %d: %zu nets in conflict, %zu nodes, %.1f s\n", it,
                                 cnets.size(), cnodes.size(), secs());
                if (cnets.size() < best_cnt) {
                    best_cnt = cnets.size();
                    stall = 0;
                    if (!cnets.empty()) best_routes = routes_;
                } else {
                    ++stall;
                }
                if (cnets.empty() || it == max_iters_ || stall >= patience_) break;
                for (int64_t n : cnodes) hist_[n] += hist_inc_;
                pres_ *= pres_mult_;
                if (stall > 0) add_neighbours(order, cnodes, std::min(2 * stall, 8), cnets);
                std::sort(cnets.begin(), cnets.end(),
                          [&](int32_t a, int32_t b) { return rank[a] < rank[b]; });
                for (int32_t n : cnets) rip(n);
                for (int32_t n : cnets) route_net(n);
            }
            if (last_cnt > best_cnt && !best_routes.empty()) {
                for (int32_t n : order) rip(n);
                routes_ = std::move(best_routes);
                for (const NetRoute& R : routes_)
                    for (size_t k = 0; k < R.nodes.size(); ++k) {
                        occ_[R.nodes[k]] += 1;
                        if (R.via[k]) vocc_[R.nodes[k]] += 1;
                    }
                history.push_back((int64_t)best_cnt);
                if (verbose_) std::fprintf(stderr, "[droute] kept best round: %zu nets in conflict\n", best_cnt);
            }
        }
        return history;
    }

    // Stagnation breaker (DR-worker style): also rip up every net with wiring
    // within ``rad`` base-grid steps of a conflict node, so the wires that
    // wall in a congested pin can move too.
    void add_neighbours(const std::vector<int32_t>& order, const std::vector<int64_t>& cnodes, int rad,
                        std::vector<int32_t>& cnets) {
        std::vector<uint8_t> near((size_t)nx_ * ny_, 0);
        for (int64_t n : cnodes) {
            int l = layer_of(n), i, j;
            base_ij(n, l, i, j);
            for (int dj = -rad; dj <= rad; ++dj) {
                int jj = j + dj;
                if (jj < 0 || jj >= ny_) continue;
                for (int di = -rad; di <= rad; ++di) {
                    int ii = i + di;
                    if (ii < 0 || ii >= nx_) continue;
                    near[(size_t)jj * nx_ + ii] = 1;
                }
            }
        }
        std::vector<uint8_t> in(pins_.size(), 0);
        for (int32_t n : cnets) in[n] = 1;
        for (int32_t net : order) {
            if (in[net]) continue;
            for (int64_t n : routes_[net].nodes) {
                int l = layer_of(n), i, j;
                base_ij(n, l, i, j);
                if (near[(size_t)j * nx_ + i]) {
                    in[net] = 1;
                    cnets.push_back(net);
                    break;
                }
            }
        }
    }

    py::tuple net_result(int32_t n) const {
        const NetRoute& R = routes_[n];
        return py::make_tuple(R.nodes, R.via, R.ea, R.eb, R.access, R.failed);
    }

    // Nets still in conflict (and the nodes involved).
    py::tuple conflicts(std::vector<int32_t> order) {
        std::vector<int64_t> cnodes;
        std::vector<int32_t> cnets = find_conflicts(order, cnodes);
        return py::make_tuple(cnets, cnodes);
    }

   private:
    int nx_, ny_;
    double x0_, y0_, dx_, dy_;
    std::vector<Layer> L_;
    int64_t N_ = 0;
    std::vector<uint8_t> flags_;
    std::vector<int32_t> resv_;
    std::vector<uint16_t> occ_;
    std::vector<uint16_t> vocc_;
    std::vector<double> hist_;
    std::vector<int64_t> mark_;
    std::vector<int32_t> owner_;
    int64_t stamp_ = 0;
    bool verbose_ = false;
    int patience_ = 4;
    int full_searches_ = 0;
    double last_cost_ = 0.0;
    double via_cost_ = 1.0, pen_ = 4.0, pin_pen_ = 8.0, hist_inc_ = 1.0;
    double pres0_ = 0.5, pres_mult_ = 1.6, pres_ = 0.5;
    int max_iters_ = 30;
    double margin0_ = 4.0, margin1_ = 20.0;
    std::vector<std::vector<std::vector<std::pair<int64_t, double>>>> pins_;
    std::vector<NetRoute> routes_;
    std::vector<std::vector<uint8_t>> pin_via_;

    // --- node helpers ---
    inline int layer_of(int64_t g) const {
        int l = 0;
        while (l + 1 < (int)L_.size() && g >= L_[l + 1].off) ++l;
        return l;
    }
    inline void base_ij(int64_t g, int l, int& i, int& j) const {
        const Layer& L = L_[l];
        int64_t k = g - L.off;
        i = (int)(k % L.ni) * L.si;
        j = (int)(k / L.ni) * L.sj;
    }
    inline int64_t node_at(int l, int i, int j) const {
        const Layer& L = L_[l];
        if (i < 0 || j < 0 || i >= nx_ || j >= ny_) return -1;
        if (i % L.si || j % L.sj) return -1;
        return L.off + (int64_t)(j / L.sj) * L.ni + (i / L.si);
    }
    // neighbour of node (l,i,j) by (along, cross) node steps, or -1
    inline int64_t offset_node(int l, int i, int j, int da, int dc) const {
        const Layer& L = L_[l];
        if (L.dir == 0) return node_at(l, i + da * L.si, j + dc * L.sj);
        return node_at(l, i + dc * L.si, j + da * L.sj);
    }
    inline bool mine(int64_t n) const { return (mark_[n] >> 1) == stamp_; }
    inline int others(int64_t n) const { return (int)occ_[n] - (mine(n) ? 1 : 0); }
    inline int others_via(int64_t n) const {
        return (int)vocc_[n] - ((mine(n) && (mark_[n] & 1)) ? 1 : 0);
    }

    // Cost of occupying node n (layer l, base i, j) as wire (via=false) or via pad.
    double node_cost(int64_t n, int l, int i, int j, bool via, int32_t net) const {
        const uint8_t f = flags_[n];
        if (f & F_WIRE_HARD) return INF;
        if ((f & F_WIRE_RESV) && resv_[n] != net) return INF;
        if (via) {
            if (f & F_VIA_HARD) return INF;
            if ((f & F_VIA_RESV) && resv_[n] != net) return INF;
        }
        double c = hist_[n];
        if ((f & F_SOFT_RESV) && resv_[n] != net) c += pin_pen_;
        int conf = others(n);
        const Layer& L = L_[l];
        for (int d = 1; d <= L.excl; ++d) {
            int64_t a = offset_node(l, i, j, d, 0);
            if (a >= 0) conf += others(a);
            int64_t b = offset_node(l, i, j, -d, 0);
            if (b >= 0) conf += others(b);
        }
        if (via) {
            for (auto& o : L.via_cross) {
                int64_t a = offset_node(l, i, j, o.first, o.second);
                if (a >= 0) conf += others_via(a);
            }
        }
        if (conf > 0) c += pres_ * pen_ * conf;
        return c;
    }

    void mark_via(int32_t net, int64_t n) {
        if (mark_[n] & 1) return;
        mark_[n] |= 1;
        vocc_[n] += 1;
        NetRoute& R = routes_[net];
        for (size_t k = R.nodes.size(); k-- > 0;) {
            if (R.nodes[k] == n) {
                R.via[k] = 1;
                break;
            }
        }
    }

    void add_usage(int32_t net, int64_t n, bool via) {
        NetRoute& R = routes_[net];
        if (!mine(n)) {
            mark_[n] = stamp_ * 2;
            occ_[n] += 1;
            R.nodes.push_back(n);
            R.via.push_back(0);
        }
        if (via) mark_via(net, n);
        // the same net on the layer directly above/below at this point gets a
        // cut in the extracted geometry: account both nodes as via pads
        int l = layer_of(n), i, j;
        base_ij(n, l, i, j);
        for (int dl = -1; dl <= 1; dl += 2) {
            int l2 = l + dl;
            if (l2 < 0 || l2 >= (int)L_.size()) continue;
            int64_t m = node_at(l2, i, j);
            if (m >= 0 && mine(m)) {
                mark_via(net, n);
                mark_via(net, m);
            }
        }
    }

    void rip(int32_t net) {
        NetRoute& R = routes_[net];
        for (size_t k = 0; k < R.nodes.size(); ++k) {
            int64_t n = R.nodes[k];
            if (occ_[n]) occ_[n] -= 1;
            if (R.via[k] && vocc_[n]) vocc_[n] -= 1;
        }
        R = NetRoute();
    }

    std::vector<int32_t> find_conflicts(const std::vector<int32_t>& order, std::vector<int64_t>& cnodes) {
        std::vector<uint8_t> bad(pins_.size(), 0);
        for (int32_t net : order) {
            for (int64_t n : routes_[net].nodes) {
                if (owner_[n] == -1) owner_[n] = net;
                else if (owner_[n] != net) {
                    bad[net] = 1;
                    bad[owner_[n]] = 1;
                    cnodes.push_back(n);
                }
            }
        }
        for (int32_t net : order) {
            const NetRoute& R = routes_[net];
            for (size_t k = 0; k < R.nodes.size(); ++k) {
                int64_t n = R.nodes[k];
                int l = layer_of(n);
                int i, j;
                base_ij(n, l, i, j);
                const Layer& L = L_[l];
                for (int d = -L.excl; d <= L.excl; ++d) {
                    if (d == 0) continue;
                    int64_t a = offset_node(l, i, j, d, 0);
                    if (a >= 0 && owner_[a] >= 0 && owner_[a] != net) {
                        bad[net] = 1;
                        bad[owner_[a]] = 1;
                        cnodes.push_back(n);
                    }
                }
                if (R.via[k]) {
                    for (auto& o : L.via_cross) {
                        int64_t a = offset_node(l, i, j, o.first, o.second);
                        if (a >= 0 && vocc_[a] && owner_[a] >= 0 && owner_[a] != net) {
                            bad[net] = 1;
                            bad[owner_[a]] = 1;
                            cnodes.push_back(n);
                        }
                    }
                }
            }
        }
        for (int32_t net : order)
            for (int64_t n : routes_[net].nodes) owner_[n] = -1;
        std::vector<int32_t> out;
        for (int32_t net : order)
            if (bad[net]) out.push_back(net);
        return out;
    }

    // ---- A* search -------------------------------------------------------
    struct Region {
        int i0, i1, j0, j1;
        std::vector<int> li0, lj0, lw, lh;
        std::vector<int64_t> loff;
        int64_t size = 0;
    };

    void make_region(Region& R, int i0, int i1, int j0, int j1) const {
        R.i0 = std::max(0, i0);
        R.i1 = std::min(nx_ - 1, i1);
        R.j0 = std::max(0, j0);
        R.j1 = std::min(ny_ - 1, j1);
        R.li0.clear(); R.lj0.clear(); R.lw.clear(); R.lh.clear(); R.loff.clear();
        int64_t off = 0;
        for (const Layer& L : L_) {
            int a0 = (R.i0 + L.si - 1) / L.si, a1 = R.i1 / L.si;
            int b0 = (R.j0 + L.sj - 1) / L.sj, b1 = R.j1 / L.sj;
            int w = std::max(0, a1 - a0 + 1), h = std::max(0, b1 - b0 + 1);
            R.li0.push_back(a0); R.lj0.push_back(b0); R.lw.push_back(w); R.lh.push_back(h);
            R.loff.push_back(off);
            off += (int64_t)w * h;
        }
        R.size = off;
    }
    inline int64_t to_local(const Region& R, int l, int i, int j) const {
        if (i < R.i0 || i > R.i1 || j < R.j0 || j > R.j1) return -1;
        return node_at(l, i, j);
    }
    inline void from_local(const Region&, int64_t g, int& l, int& i, int& j) const {
        l = layer_of(g);
        base_ij(g, l, i, j);
    }

    // search state, indexed by global node id; reset lazily with a stamp
    std::vector<double> dist_;
    std::vector<int32_t> prev_;
    std::vector<double> tcost_;
    std::vector<int32_t> vstamp_;
    int32_t sstamp_ = 0;
    inline void touch(int64_t x) {
        if (vstamp_[x] != sstamp_) {
            vstamp_[x] = sstamp_;
            dist_[x] = INF;
            prev_[x] = -1;
            tcost_[x] = -1.0;
        }
    }

    // One connection: from tree (or pin0 candidates) to any candidate of ``pin``.
    // Returns the path (global ids, source first), or empty.
    bool search(int32_t net, const Region& Rg, const std::vector<std::pair<int64_t, double>>& sources,
                const std::vector<std::pair<int64_t, double>>& targets, bool tvia,
                std::vector<int64_t>& path, int64_t& goal) {
        if ((int64_t)vstamp_.size() != N_) {
            dist_.assign(N_, INF);
            prev_.assign(N_, -1);
            tcost_.assign(N_, -1.0);
            vstamp_.assign(N_, 0);
        }
        ++sstamp_;
        double tx0 = INF, tx1 = -INF, ty0 = INF, ty1 = -INF;
        bool any_t = false;
        for (auto& t : targets) {
            int l = layer_of(t.first), i, j;
            base_ij(t.first, l, i, j);
            int64_t loc = to_local(Rg, l, i, j);
            if (loc < 0) continue;
            touch(loc);
            if (tcost_[loc] < 0 || t.second < tcost_[loc]) tcost_[loc] = t.second;
            double x = x0_ + i * dx_, y = y0_ + j * dy_;
            tx0 = std::min(tx0, x); tx1 = std::max(tx1, x);
            ty0 = std::min(ty0, y); ty1 = std::max(ty1, y);
            any_t = true;
        }
        if (!any_t) return false;
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        int64_t seq = 0;
        auto h = [&](int i, int j) {
            double x = x0_ + i * dx_, y = y0_ + j * dy_;
            double hx = (x < tx0) ? (tx0 - x) : ((x > tx1) ? (x - tx1) : 0.0);
            double hy = (y < ty0) ? (ty0 - y) : ((y > ty1) ? (y - ty1) : 0.0);
            return hx + hy;
        };
        for (auto& s : sources) {
            int l = layer_of(s.first), i, j;
            base_ij(s.first, l, i, j);
            int64_t loc = to_local(Rg, l, i, j);
            if (loc < 0) continue;
            touch(loc);
            if (s.second < dist_[loc]) {
                dist_[loc] = s.second;
                prev_[loc] = -1;
                pq.push({s.second + h(i, j), s.second, seq++, (int32_t)loc});
            }
        }
        double best = INF;
        int64_t best_loc = -1;
        while (!pq.empty()) {
            HeapItem it = pq.top();
            pq.pop();
            if (it.f >= best) break;
            const int64_t u = it.loc;
            const double g = dist_[u];
            if (it.g > g) continue;  // stale entry
            int l, i, j;
            from_local(Rg, u, l, i, j);
            const int64_t gu = node_at(l, i, j);
            if (tcost_[u] >= 0) {
                double c = node_cost(gu, l, i, j, tvia, net);
                double tot = g + tcost_[u] + c;
                if (tot < best) {
                    best = tot;
                    best_loc = u;
                }
            }
            const Layer& L = L_[l];
            // planar moves
            for (int d = -1; d <= 1; d += 2) {
                int ni = i, nj = j;
                if (L.dir == 0) ni += d * L.si; else nj += d * L.sj;
                int64_t v = to_local(Rg, l, ni, nj);
                if (v < 0) continue;
                int64_t gv = node_at(l, ni, nj);
                double c = node_cost(gv, l, ni, nj, false, net);
                if (c == INF) continue;
                double nd = g + L.step * L.cf + c;
                touch(v);
                if (nd < dist_[v]) {
                    dist_[v] = nd;
                    prev_[v] = (int32_t)u;
                    pq.push({nd + h(ni, nj), nd, seq++, (int32_t)v});
                }
            }
            // wrong-way jogs to the neighbouring track
            if (L.ww > 0) {
                for (int d = -1; d <= 1; d += 2) {
                    int ni = i, nj = j;
                    if (L.dir == 0) nj += d * L.sj; else ni += d * L.si;
                    int64_t v = to_local(Rg, l, ni, nj);
                    if (v < 0) continue;
                    int64_t gv = node_at(l, ni, nj);
                    double c = node_cost(gv, l, ni, nj, false, net);
                    if (c == INF) continue;
                    double nd = g + L.cross * L.ww + c;
                    touch(v);
                    if (nd < dist_[v]) {
                        dist_[v] = nd;
                        prev_[v] = (int32_t)u;
                        pq.push({nd + h(ni, nj), nd, seq++, (int32_t)v});
                    }
                }
            }
            // vias
            for (int d = -1; d <= 1; d += 2) {
                int nl = l + d;
                if (nl < 0 || nl >= (int)L_.size()) continue;
                int64_t v = to_local(Rg, nl, i, j);
                if (v < 0) continue;
                int64_t gv = node_at(nl, i, j);
                double cu = node_cost(gu, l, i, j, true, net);
                if (cu == INF) continue;
                double cv = node_cost(gv, nl, i, j, true, net);
                if (cv == INF) continue;
                double nd = g + via_cost_ + cu + cv;
                touch(v);
                if (nd < dist_[v]) {
                    dist_[v] = nd;
                    prev_[v] = (int32_t)u;
                    pq.push({nd + h(i, j), nd, seq++, (int32_t)v});
                }
            }
        }
        if (best_loc < 0) return false;
        last_cost_ = best;
        path.clear();
        for (int64_t u = best_loc; u >= 0; u = prev_[u]) {
            int l, i, j;
            from_local(Rg, u, l, i, j);
            path.push_back(node_at(l, i, j));
        }
        std::reverse(path.begin(), path.end());
        int l, i, j;
        from_local(Rg, best_loc, l, i, j);
        goal = node_at(l, i, j);
        return true;
    }

    void bbox_of(const std::vector<std::pair<int64_t, double>>& v, int& i0, int& i1, int& j0, int& j1) const {
        for (auto& p : v) {
            int l = layer_of(p.first), i, j;
            base_ij(p.first, l, i, j);
            i0 = std::min(i0, i); i1 = std::max(i1, i);
            j0 = std::min(j0, j); j1 = std::max(j1, j);
        }
    }

    void route_net(int32_t net) {
        NetRoute& R = routes_[net];
        R = NetRoute();
        const auto& P = pins_[net];
        R.access.assign(P.size(), -1);
        ++stamp_;
        if (P.size() < 2) return;
        // pin centres (base grid) for Prim ordering
        std::vector<double> cx(P.size()), cy(P.size());
        std::vector<char> usable(P.size(), 0);
        for (size_t p = 0; p < P.size(); ++p) {
            if (P[p].empty()) continue;
            int i0 = nx_, i1 = -1, j0 = ny_, j1 = -1;
            bbox_of(P[p], i0, i1, j0, j1);
            cx[p] = 0.5 * (i0 + i1) * dx_;
            cy[p] = 0.5 * (j0 + j1) * dy_;
            usable[p] = 1;
        }
        int first = -1;
        for (size_t p = 0; p < P.size(); ++p)
            if (usable[p]) { first = (int)p; break; }
        if (first < 0) return;
        std::vector<char> done(P.size(), 0);
        done[first] = 1;
        std::vector<int> connected{first};
        bool tree_empty = true;
        std::vector<int64_t> path;
        Region Rg;
        for (;;) {
            // nearest unconnected pin to any connected pin centre
            int nxt = -1;
            double bd = INF;
            for (size_t p = 0; p < P.size(); ++p) {
                if (done[p] || !usable[p]) continue;
                for (int c : connected) {
                    double d = std::fabs(cx[p] - cx[c]) + std::fabs(cy[p] - cy[c]);
                    if (d < bd) { bd = d; nxt = (int)p; }
                }
            }
            if (nxt < 0) break;
            done[nxt] = 1;
            const auto& T = P[nxt];
            // already touching the tree?
            int64_t hit = -1;
            if (!tree_empty) {
                for (auto& t : T)
                    if (mine(t.first)) { hit = t.first; break; }
            }
            if (hit >= 0) {
                add_usage(net, hit, pin_via_[net][nxt] != 0);
                R.access[nxt] = hit;
                connected.push_back(nxt);
                continue;
            }
            std::vector<std::pair<int64_t, double>> src;
            int ti0 = nx_, ti1 = -1, tj0 = ny_, tj1 = -1;
            bbox_of(T, ti0, ti1, tj0, tj1);
            int si0 = ti0, si1 = ti1, sj0 = tj0, sj1 = tj1;
            if (tree_empty) {
                // the first pin's access node pays its own occupancy (via pad
                // spacing to other nets' access vias, history, soft reserves)
                const bool fvia = pin_via_[net][first] != 0;
                for (auto& s0 : P[first]) {
                    int l0 = layer_of(s0.first), i0, j0;
                    base_ij(s0.first, l0, i0, j0);
                    double c = node_cost(s0.first, l0, i0, j0, fvia, net);
                    if (c < INF) src.push_back({s0.first, s0.second + c});
                }
                if (src.empty()) src = P[first];
                bbox_of(src, si0, si1, sj0, sj1);
            } else {
                // nearest tree node to the target box
                int64_t bestn = -1;
                long bestd = -1;
                for (int64_t n : R.nodes) {
                    int l = layer_of(n), i, j;
                    base_ij(n, l, i, j);
                    long ddx = i < ti0 ? ti0 - i : (i > ti1 ? i - ti1 : 0);
                    long ddy = j < tj0 ? tj0 - j : (j > tj1 ? j - tj1 : 0);
                    long d = ddx * 3 + ddy * 4;
                    if (bestd < 0 || d < bestd) { bestd = d; bestn = n; }
                }
                int l = layer_of(bestn), i, j;
                base_ij(bestn, l, i, j);
                si0 = std::min(si0, i); si1 = std::max(si1, i);
                sj0 = std::min(sj0, j); sj1 = std::max(sj1, j);
            }
            bool ok = false;
            int64_t goal = -1;
            double best_cost = INF;
            std::vector<int64_t> try_path;
            int64_t try_goal = -1;
            for (int attempt = 0; attempt < 3; ++attempt) {
                if (ok) {
                    // a path exists; widen the window only to dodge conflicts
                    if (attempt == 2) break;
                    bool conflicted = false;
                    for (int64_t n : path)
                        if (others(n) > 0) { conflicted = true; break; }
                    if (!conflicted) break;
                }
                double m = attempt == 0 ? margin0_ : (attempt == 1 ? margin1_ : 1e9);
                int mi = (int)std::min(1e8, std::ceil(m / dx_)), mj = (int)std::min(1e8, std::ceil(m / dy_));
                make_region(Rg, si0 - mi, si1 + mi, sj0 - mj, sj1 + mj);
                if (!tree_empty) {
                    src.clear();
                    for (int64_t n : R.nodes) {
                        int l = layer_of(n), i, j;
                        base_ij(n, l, i, j);
                        if (to_local(Rg, l, i, j) >= 0) src.push_back({n, 0.0});
                    }
                }
                if (attempt == 2) ++full_searches_;
                if (search(net, Rg, src, T, pin_via_[net][nxt] != 0, try_path, try_goal) &&
                    last_cost_ < best_cost) {
                    best_cost = last_cost_;
                    path = try_path;
                    goal = try_goal;
                    ok = true;
                }
            }
            if (!ok) {
                R.failed = true;
                continue;
            }
            // commit
            if (tree_empty) {
                add_usage(net, path.front(), pin_via_[net][first] != 0);  // access of the first pin
                for (auto& s : P[first])
                    if (s.first == path.front()) { R.access[first] = s.first; break; }
                tree_empty = false;
            }
            for (size_t k = 0; k < path.size(); ++k) {
                int64_t n = path[k];
                bool v = false;
                if (k + 1 < path.size() && layer_of(path[k + 1]) != layer_of(n)) v = true;
                if (k > 0 && layer_of(path[k - 1]) != layer_of(n)) v = true;
                add_usage(net, n, v);
                if (k > 0) {
                    R.ea.push_back(path[k - 1]);
                    R.eb.push_back(n);
                }
            }
            add_usage(net, goal, pin_via_[net][nxt] != 0);
            R.access[nxt] = goal;
            connected.push_back(nxt);
        }
    }
};

}  // namespace

PYBIND11_MODULE(_pnr_droute, m) {
    m.doc() = "Track-grid detailed router kernel";
    py::class_<DRouter>(m, "DRouter")
        .def(py::init<int, int, double, double, double, double,
                      std::vector<std::tuple<int, int, int, double, int, std::vector<std::pair<int, int>>>>>())
        .def("num_nodes", &DRouter::num_nodes)
        .def("layer_dims", &DRouter::layer_dims)
        .def("set_flags", &DRouter::set_flags)
        .def("set_wrong_way", &DRouter::set_wrong_way)
        .def("set_verbose", &DRouter::set_verbose)
        .def("set_patience", &DRouter::set_patience)
        .def("set_params", &DRouter::set_params)
        .def("set_nets", &DRouter::set_nets)
        .def("route", &DRouter::route)
        .def("net_result", &DRouter::net_result)
        .def("conflicts", &DRouter::conflicts);
}
