// Native kernels for pnr_tool (optional; every caller has a pure-Python fallback).
//
// Floating-point code here mirrors the Python reference expression by
// expression (same operation order, std::min/std::max tie behaviour matching
// Python's min/max on two floats, std::pow(x, 0.5) for ``x ** 0.5``) so the
// results are bit-identical to the fallback. Build with FP contraction off.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

inline double pymin(double a, double b) { return (b < a) ? b : a; }
inline double pymax(double a, double b) { return (b > a) ? b : a; }

// drc.edge_gap: signed edge-to-edge gap, negative means overlap.
inline double edge_gap(const double* a, const double* b) {
    const double ox = pymin(a[2], b[2]) - pymax(a[0], b[0]);
    const double oy = pymin(a[3], b[3]) - pymax(a[1], b[1]);
    if (ox > 0 && oy > 0) return -pymin(ox, oy);
    if (ox > 0) return pymax(a[1], b[1]) - pymin(a[3], b[3]);
    if (oy > 0) return pymax(a[0], b[0]) - pymin(a[2], b[2]);
    const double dx = pymax(a[0], b[0]) - pymin(a[2], b[2]);
    const double dy = pymax(a[1], b[1]) - pymin(a[3], b[3]);
    return std::pow(dx * dx + dy * dy, 0.5);
}

using F64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using I64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

// All pairs (i < j) whose boxes, each grown by ``expand``, intersect with
// libspatialindex (rtree) semantics: closed intervals, touching counts.
// Returns (I, J, gap) sorted by (i, j); gap = edge_gap of the *ungrown* boxes.
std::tuple<I64, I64, F64> box_pairs(F64 boxes_in, double expand) {
    auto boxes = boxes_in.unchecked<2>();
    const py::ssize_t n = boxes.shape(0);
    if (n > 0 && boxes.shape(1) != 4) throw std::invalid_argument("boxes must be (N, 4)");
    std::vector<std::pair<int64_t, int64_t>> pairs;
    {
        py::gil_scoped_release nogil;
        std::vector<double> g(static_cast<size_t>(n) * 4);
        double ext_x = 0.0, ext_y = 0.0;
        for (py::ssize_t i = 0; i < n; ++i) {
            g[4 * i + 0] = boxes(i, 0) - expand;
            g[4 * i + 1] = boxes(i, 1) - expand;
            g[4 * i + 2] = boxes(i, 2) + expand;
            g[4 * i + 3] = boxes(i, 3) + expand;
            ext_x += g[4 * i + 2] - g[4 * i + 0];
            ext_y += g[4 * i + 3] - g[4 * i + 1];
        }
        // sweep along the axis where shapes are short (wires on a layer are
        // mostly one direction; sweeping along their length is quadratic)
        const int ax = (ext_x <= ext_y) ? 0 : 1;
        const int oa = 1 - ax;
        std::vector<int64_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int64_t p, int64_t q) {
            const double lp = g[4 * p + ax], lq = g[4 * q + ax];
            return lp < lq || (lp == lq && p < q);
        });
        for (py::ssize_t k = 0; k < n; ++k) {
            const int64_t i = order[k];
            const double hi = g[4 * i + ax + 2];
            const double olo = g[4 * i + oa], ohi = g[4 * i + oa + 2];
            for (py::ssize_t m = k + 1; m < n; ++m) {
                const int64_t j = order[m];
                if (g[4 * j + ax] > hi) break;
                if (g[4 * j + ax + 2] < g[4 * i + ax]) continue;
                if (g[4 * j + oa] > ohi || g[4 * j + oa + 2] < olo) continue;
                pairs.emplace_back(std::min(i, j), std::max(i, j));
            }
        }
        std::sort(pairs.begin(), pairs.end());
    }
    const py::ssize_t m = static_cast<py::ssize_t>(pairs.size());
    I64 I(m), J(m);
    F64 G(m);
    auto pi = I.mutable_unchecked<1>();
    auto pj = J.mutable_unchecked<1>();
    auto pg = G.mutable_unchecked<1>();
    const double* raw = boxes_in.data();
    for (py::ssize_t k = 0; k < m; ++k) {
        pi(k) = pairs[k].first;
        pj(k) = pairs[k].second;
        pg(k) = edge_gap(raw + 4 * pairs[k].first, raw + 4 * pairs[k].second);
    }
    return {I, J, G};
}



// Pairs (a, b), a indexing ``A`` and b indexing ``B``, whose boxes intersect
// with rtree closed-box semantics. Sorted by (a, b).
std::tuple<I64, I64> box_cross_pairs(F64 a_in, F64 b_in) {
    auto A = a_in.unchecked<2>();
    auto B = b_in.unchecked<2>();
    const py::ssize_t na = A.shape(0), nb = B.shape(0);
    std::vector<std::pair<int64_t, int64_t>> out;
    {
        py::gil_scoped_release nogil;
        const py::ssize_t n = na + nb;
        std::vector<double> g(static_cast<size_t>(n) * 4);
        double ext_x = 0.0, ext_y = 0.0;
        for (py::ssize_t i = 0; i < n; ++i) {
            for (int c = 0; c < 4; ++c) g[4 * i + c] = i < na ? A(i, c) : B(i - na, c);
            ext_x += g[4 * i + 2] - g[4 * i + 0];
            ext_y += g[4 * i + 3] - g[4 * i + 1];
        }
        const int ax = (ext_x <= ext_y) ? 0 : 1;
        const int oa = 1 - ax;
        std::vector<int64_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int64_t p, int64_t q) {
            const double lp = g[4 * p + ax], lq = g[4 * q + ax];
            return lp < lq || (lp == lq && p < q);
        });
        // separate active lists per side keep same-side neighbours out of the scan
        std::vector<int64_t> act_a, act_b;
        for (py::ssize_t k = 0; k < n; ++k) {
            const int64_t i = order[k];
            const double lo = g[4 * i + ax];
            const bool is_a = i < na;
            auto& other = is_a ? act_b : act_a;
            size_t w = 0;
            for (size_t r = 0; r < other.size(); ++r) {
                const int64_t j = other[r];
                if (g[4 * j + ax + 2] < lo) continue;  // ended: drop
                other[w++] = j;
                if (g[4 * j + oa] > g[4 * i + oa + 2] || g[4 * j + oa + 2] < g[4 * i + oa]) continue;
                if (is_a)
                    out.emplace_back(i, j - na);
                else
                    out.emplace_back(j, i - na);
            }
            other.resize(w);
            (is_a ? act_a : act_b).push_back(i);
        }
        std::sort(out.begin(), out.end());
    }
    const py::ssize_t m = static_cast<py::ssize_t>(out.size());
    I64 I(m), J(m);
    auto pi = I.mutable_unchecked<1>();
    auto pj = J.mutable_unchecked<1>();
    for (py::ssize_t k = 0; k < m; ++k) {
        pi(k) = out[k].first;
        pj(k) = out[k].second;
    }
    return {I, J};
}

// --------------------------------------------------------------------------
// Pin-access stub search (mirror of algorithms/detail_route.py:_best_stub and
// its _Occupancy). Python owns the orchestration; this class owns the
// occupancy index and scores every candidate stub.

// Python's round(x, nd): correctly rounded decimal, then nearest double.
inline double py_round(double x, int nd) {
    if (!std::isfinite(x) || std::fabs(x) > 1e15) return x;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", nd, x);
    return std::strtod(buf, nullptr);
}

// Python's built-in sum() over floats: plain left-to-right addition before
// CPython 3.12, Neumaier-compensated summation from 3.12 on.
struct PySum {
    bool comp;
    double f = 0.0, c = 0.0;
    explicit PySum(bool compensated) : comp(compensated) {}
    void add(double x) {
        if (!comp) {
            f += x;
            return;
        }
        const double t = f + x;
        if (std::fabs(f) >= std::fabs(x))
            c += (f - t) + x;
        else
            c += (x - t) + f;
        f = t;
    }
    double result() const {
        if (comp && c != 0.0 && std::isfinite(c)) return f + c;
        return f;
    }
};

struct LayerParams {
    double width = 0.14, space = 0.14, pitch = 0.46, offset = 0.23;
    int stack = -1;
};

struct Leg {
    int layer;
    double x1, y1, x2, y2;
    bool stub;  // role "stub" (else "pin")
};

struct CellKey {
    int layer;
    long long i, j;
    bool operator==(const CellKey& o) const { return layer == o.layer && i == o.i && j == o.j; }
};
struct CellKeyHash {
    size_t operator()(const CellKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.i) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(k.j) + 0x7F4A7C159E3779B9ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.layer) * 0xC2B2AE3D27D4EB4FULL;
        return static_cast<size_t>(h);
    }
};
struct RectKey {
    int layer, net;
    double b[4];
    bool operator==(const RectKey& o) const {
        return layer == o.layer && net == o.net && b[0] == o.b[0] && b[1] == o.b[1] && b[2] == o.b[2] &&
               b[3] == o.b[3];
    }
};
struct RectKeyHash {
    size_t operator()(const RectKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.layer) * 31 + static_cast<uint64_t>(k.net) * 0x9E3779B97F4A7C15ULL;
        for (double v : k.b) {
            double z = v + 0.0;  // -0.0 == 0.0 in Python tuples
            uint64_t bits;
            std::memcpy(&bits, &z, sizeof bits);
            h ^= bits + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

class StubRouter {
  public:
    StubRouter(py::dict layers, std::vector<std::pair<double, double>> pad_halves, double bucket,
               double conflict_cost)
        : pad_halves_(std::move(pad_halves)), bucket_(bucket), cost_(conflict_cost) {
        py::object vi = py::module_::import("sys").attr("version_info");
        neumaier_ = py::make_tuple(vi[py::int_(0)], vi[py::int_(1)]) >= py::make_tuple(3, 12);
        static const char* stack[] = {"li1", "met1", "met2", "met3", "met4", "met5"};
        for (int s = 0; s < 6; ++s) layer_id(stack[s]);
        for (auto item : layers) {
            const std::string name = py::str(item.first);
            py::tuple t = item.second.cast<py::tuple>();
            LayerParams& p = params_[layer_id(name)];
            p.width = t[0].cast<double>();
            p.space = t[1].cast<double>();
            p.pitch = t[2].cast<double>();
            p.offset = t[3].cast<double>();
        }
        met1_ = layer_id("met1");
        met2_ = layer_id("met2");
        met3_ = layer_id("met3");
        met4_ = layer_id("met4");
        li1_ = layer_id("li1");
    }

    void add_rect(const std::string& net, const std::string& layer, double x0, double y0, double x1, double y1) {
        add_rect_ids(net_id(net), layer_id(layer), x0, y0, x1, y1);
    }

    int conflicts_rect(const std::string& net, const std::string& layer, double x0, double y0, double x1,
                       double y1) {
        return count(net_id(net), layer_id(layer), x0, y0, x1, y1, -1);
    }

    // access: [(ax, ay, cx, cy, pin_layer|None, ix)], targets: [(layer, x1, y1, x2, y2)]
    py::object best_stub(const std::string& net_name, py::list access, py::list targets) {
        const int net = net_id(net_name);
        struct Acc {
            double ax, ay, cx, cy, ix;
            int layer;  // -1 for None
        };
        struct Tgt {
            int layer;
            double x1, y1, x2, y2;
        };
        std::vector<Acc> accs;
        for (auto a : access) {
            py::tuple t = a.cast<py::tuple>();
            Acc r{t[0].cast<double>(), t[1].cast<double>(), t[2].cast<double>(), t[3].cast<double>(),
                  t[5].cast<double>(), t[4].is_none() ? -1 : layer_id(py::str(t[4]))};
            accs.push_back(r);
        }
        std::vector<Tgt> tgts;
        for (auto a : targets) {
            py::tuple t = a.cast<py::tuple>();
            tgts.push_back(Tgt{layer_id(py::str(t[0])), t[1].cast<double>(), t[2].cast<double>(),
                               t[3].cast<double>(), t[4].cast<double>()});
        }

        bool have = false;
        double best_cost = 0.0;
        int best_conf = 0;
        std::vector<Leg> best_legs;
        double best_tap[2] = {0, 0};
        std::vector<std::pair<int, std::array<double, 4>>> best_pads;
        bool done = false;
        {
            py::gil_scoped_release nogil;
            std::vector<Leg> base, legs, all;
            std::vector<std::vector<Leg>> cands;
            std::vector<std::pair<int, std::array<double, 4>>> pads;
            for (const Acc& acc : accs) {
                if (done) break;
                pin_legs(acc.ax, acc.ay, acc.cx, acc.cy, acc.layer, acc.ix, base);
                PySum bl(neumaier_);
                int base_conf = 0;
                for (const Leg& l : base)
                    if (l.stub) bl.add(std::fabs(l.x1 - l.x2) + std::fabs(l.y1 - l.y2));
                const double base_len = bl.result();
                for (const Leg& l : base)
                    if (l.stub) base_conf += count_leg(net, l, -1);
                const double jog = 0.2 * (std::fabs(acc.ix - acc.cx) + std::fabs(acc.ay - acc.cy));
                for (const Tgt& tg : tgts) {
                    if (done) break;
                    stub_candidates(acc.ax, acc.ay, tg.layer, tg.x1, tg.y1, tg.x2, tg.y2, cands);
                    for (const auto& cl : cands) {
                        // Python: base_len + sum(...) -- sum the legs first
                        PySum ls(neumaier_);
                        for (const Leg& l : cl) ls.add(std::fabs(l.x1 - l.x2) + std::fabs(l.y1 - l.y2));
                        const double length = base_len + ls.result();
                        if (have && length + cost_ * base_conf + jog >= best_cost) continue;
                        double tap[2];
                        if (!cl.empty()) {
                            tap[0] = cl.back().x2;
                            tap[1] = cl.back().y2;
                        } else {
                            tap[0] = acc.ax;
                            tap[1] = acc.ay;
                        }
                        all.assign(base.begin(), base.end());
                        all.insert(all.end(), cl.begin(), cl.end());
                        candidate_pads(all, tap, tg.layer, pads);
                        int conflicts = base_conf;
                        bool pruned = false;
                        for (const Leg& l : cl) {
                            conflicts += count_leg(net, l, -1);
                            if (have && length + cost_ * conflicts + jog >= best_cost) {
                                pruned = true;
                                break;
                            }
                        }
                        if (pruned) continue;
                        for (const auto& pd : pads) {
                            conflicts += count(net, pd.first, pd.second[0], pd.second[1], pd.second[2],
                                               pd.second[3], -1);
                            if (have && length + cost_ * conflicts + jog >= best_cost) {
                                pruned = true;
                                break;
                            }
                        }
                        if (pruned) continue;
                        const double cost = length + cost_ * conflicts + jog;
                        if (!have || cost < best_cost) {
                            have = true;
                            best_cost = cost;
                            best_conf = conflicts;
                            best_legs = all;
                            best_tap[0] = tap[0];
                            best_tap[1] = tap[1];
                            best_pads = pads;
                        }
                        if (best_conf == 0 && cost < 1e-6) {
                            done = true;
                            break;
                        }
                    }
                }
            }
        }
        if (!have) return py::none();
        py::list legs_out;
        for (const Leg& l : best_legs)
            legs_out.append(py::make_tuple(names_[l.layer], l.x1, l.y1, l.x2, l.y2, l.stub ? "stub" : "pin"));
        py::list pads_out;
        for (const auto& pd : best_pads)
            pads_out.append(py::make_tuple(names_[pd.first],
                                           py::make_tuple(pd.second[0], pd.second[1], pd.second[2], pd.second[3])));
        return py::make_tuple(best_cost, legs_out, best_conf, py::make_tuple(best_tap[0], best_tap[1]), pads_out);
    }

    // exposed for tests
    std::vector<double> tracks_near(const std::string& layer, double v, double lo, double hi, int n) {
        std::vector<double> out;
        tracks(layer_id(layer), v, lo, hi, n, out);
        return out;
    }

  private:
    std::unordered_map<std::string, int> layer_ids_, net_ids_;
    std::vector<std::string> names_;
    std::vector<LayerParams> params_;
    std::vector<std::pair<double, double>> pad_halves_;  // per stack pair i: (half on lower, half on upper)
    double bucket_, cost_;
    bool neumaier_ = false;
    int met1_, met2_, met3_, met4_, li1_;
    std::unordered_map<CellKey, std::vector<int>, CellKeyHash> cells_;
    std::unordered_map<RectKey, int, RectKeyHash> canon_;
    std::vector<int> rect_net_;
    std::vector<std::array<double, 4>> rect_box_;
    std::vector<uint64_t> stamp_;
    uint64_t query_ = 0;

    int layer_id(const std::string& name) {
        auto it = layer_ids_.find(name);
        if (it != layer_ids_.end()) return it->second;
        const int id = static_cast<int>(names_.size());
        layer_ids_.emplace(name, id);
        names_.push_back(name);
        LayerParams p;
        static const char* stack[] = {"li1", "met1", "met2", "met3", "met4", "met5"};
        for (int s = 0; s < 6; ++s)
            if (name == stack[s]) p.stack = s;
        params_.push_back(p);
        return id;
    }
    int net_id(const std::string& name) {
        auto it = net_ids_.find(name);
        if (it != net_ids_.end()) return it->second;
        const int id = static_cast<int>(net_ids_.size());
        net_ids_.emplace(name, id);
        return id;
    }

    long long cell(double v) const { return static_cast<long long>(std::floor(v / bucket_)); }

    void add_rect_ids(int net, int layer, double x0, double y0, double x1, double y1) {
        RectKey key{layer, net, {x0, y0, x1, y1}};
        int rid;
        auto it = canon_.find(key);
        if (it == canon_.end()) {
            rid = static_cast<int>(rect_net_.size());
            canon_.emplace(key, rid);
            rect_net_.push_back(net);
            rect_box_.push_back({x0, y0, x1, y1});
            stamp_.push_back(0);
        } else {
            rid = it->second;
        }
        for (long long i = cell(x0); i <= cell(x1); ++i)
            for (long long j = cell(y0); j <= cell(y1); ++j) cells_[CellKey{layer, i, j}].push_back(rid);
    }

    int count(int net, int layer, double x0, double y0, double x1, double y1, int) {
        const double sp = params_[layer].space - 1e-6;
        const double g0 = x0 - sp, g1 = y0 - sp, g2 = x1 + sp, g3 = y1 + sp;
        ++query_;
        int n = 0;
        for (long long i = cell(g0); i <= cell(g2); ++i) {
            for (long long j = cell(g1); j <= cell(g3); ++j) {
                auto it = cells_.find(CellKey{layer, i, j});
                if (it == cells_.end()) continue;
                for (int rid : it->second) {
                    if (rect_net_[rid] == net) continue;
                    const auto& o = rect_box_[rid];
                    if (o[0] < g2 && g0 < o[2] && o[1] < g3 && g1 < o[3]) {
                        if (stamp_[rid] != query_) {
                            stamp_[rid] = query_;
                            ++n;
                        }
                    }
                }
            }
        }
        return n;
    }

    int count_leg(int net, const Leg& l, int) {
        const double hw = params_[l.layer].width / 2;
        // Python: x1, x2 = sorted((x1, x2))
        const bool sx = l.x2 < l.x1, sy = l.y2 < l.y1;
        const double xa = sx ? l.x2 : l.x1, xb = sx ? l.x1 : l.x2;
        const double ya = sy ? l.y2 : l.y1, yb = sy ? l.y1 : l.y2;
        return count(net, l.layer, xa - hw, ya - hw, xb + hw, yb + hw, -1);
    }

    void pin_legs(double ax, double ay, double cx, double cy, int layer, double ix, std::vector<Leg>& out) {
        out.clear();
        if (layer < 0) return;
        if (std::fabs(ay - cy) > 1e-9) out.push_back(Leg{layer, ix, ay, ix, cy, false});
        if (std::fabs(ix - cx) > 1e-9) out.push_back(Leg{layer, ix, cy, cx, cy, false});
        if (out.empty()) out.push_back(Leg{layer, ix, ay, ix, ay + 0.17, false});
        if (std::fabs(ax - ix) > 1e-9) {
            const int jl = (layer == li1_) ? met1_ : layer;
            out.push_back(Leg{jl, ix, ay, ax, ay, true});
        }
    }

    void tracks(int layer, double v, double lo, double hi, int n, std::vector<double>& out) {
        out.clear();
        const double p = params_[layer].pitch, off = params_[layer].offset;
        const long long k0 = static_cast<long long>(std::ceil((lo - off) / p - 1e-9));
        const long long k1 = static_cast<long long>(std::floor((hi - off) / p + 1e-9));
        std::vector<std::pair<double, double>> vals;  // (key, value)
        if (k0 <= k1) {
            // only a window around v can hold the n nearest tracks
            long long kc = static_cast<long long>(std::nearbyint((v - off) / p));
            kc = std::max(k0, std::min(k1, kc));
            const long long a = std::max(k0, kc - n - 3), b = std::min(k1, kc + n + 3);
            for (long long k = a; k <= b; ++k) {
                const double t = py_round(off + static_cast<double>(k) * p, 4);
                vals.emplace_back(std::fabs(t - v), t);
            }
        } else {
            const long long k = static_cast<long long>(std::nearbyint((v - off) / p));
            for (int d : {0, -1, 1}) {
                const double t = py_round(off + static_cast<double>(k + d) * p, 4);
                vals.emplace_back(std::fabs(t - v), t);
            }
        }
        std::stable_sort(vals.begin(), vals.end(),
                         [](const std::pair<double, double>& x, const std::pair<double, double>& y) {
                             return x.first < y.first;
                         });
        for (size_t i = 0; i < vals.size() && static_cast<int>(i) < n; ++i) out.push_back(vals[i].second);
    }

    void stub_candidates(double ax, double ay, int tl, double x1, double y1, double x2, double y2,
                         std::vector<std::vector<Leg>>& out) {
        out.clear();
        const int vlayer = met2_;
        const double dx = std::fabs(x1 - x2), dy = std::fabs(y1 - y2);
        if (dy < 1e-9 && dx > 1e-9) {  // horizontal wire at y1
            const double yt = y1;
            const double qx = pymin(pymax(ax, pymin(x1, x2)), pymax(x1, x2));
            std::vector<Leg> legs;
            if (std::fabs(ay - yt) > 1e-9) legs.push_back(Leg{vlayer, ax, ay, ax, yt, true});
            if (std::fabs(qx - ax) > 1e-9) legs.push_back(Leg{tl, ax, yt, qx, yt, true});
            out.push_back(std::move(legs));
            return;
        }
        const double xt = x1;
        const double lo = pymin(y1, y2), hi = pymax(y1, y2);
        if (std::fabs(ax - xt) < 1e-9) {
            const double qy = pymin(pymax(ay, lo), hi);
            out.push_back({Leg{std::fabs(qy - ay) > 1e-9 ? tl : vlayer, ax, ay, ax, qy, true}});
            return;
        }
        const int hlayer = (tl == met2_ || tl == met4_) ? met3_ : met1_;
        const double ylo = pymin(ay, lo), yhi = pymax(ay, hi);
        std::vector<double> ys;
        tracks(hlayer, pymin(pymax(ay, lo), hi), ylo, yhi, 4, ys);
        for (double yh : ys) {
            std::vector<Leg> legs;
            if (std::fabs(yh - ay) > 1e-9) legs.push_back(Leg{vlayer, ax, ay, ax, yh, true});
            legs.push_back(Leg{hlayer, ax, yh, xt, yh, true});
            const double qy = pymin(pymax(yh, lo), hi);
            if (std::fabs(qy - yh) > 1e-9) legs.push_back(Leg{tl, xt, yh, xt, qy, true});
            out.push_back(std::move(legs));
        }
    }

    void candidate_pads(const std::vector<Leg>& segs, const double* tap, int tgt_layer,
                        std::vector<std::pair<int, std::array<double, 4>>>& pads) {
        pads.clear();
        struct Pt {
            double x, y;
            unsigned mask;
        };
        std::vector<Pt> at;
        auto add = [&](double x, double y, int layer) {
            const double rx = py_round(x, 6), ry = py_round(y, 6);
            const int s = params_[layer].stack;
            const unsigned bit = s >= 0 ? (1u << s) : 0u;
            for (Pt& p : at)
                if (p.x == rx && p.y == ry) {
                    p.mask |= bit;
                    return;
                }
            at.push_back(Pt{rx, ry, bit});
        };
        for (const Leg& l : segs) {
            add(l.x1, l.y1, l.layer);
            add(l.x2, l.y2, l.layer);
        }
        add(tap[0], tap[1], tgt_layer);
        for (const Pt& p : at) {
            if (!p.mask) continue;
            int lo = -1, hi = -1;
            for (int s = 0; s < 6; ++s)
                if (p.mask & (1u << s)) {
                    if (lo < 0) lo = s;
                    hi = s;
                }
            for (int i = lo; i < hi; ++i) {
                const double h0 = pad_halves_[i].first, h1 = pad_halves_[i].second;
                pads.push_back({layer_id_stack(i), {p.x - h0, p.y - h0, p.x + h0, p.y + h0}});
                pads.push_back({layer_id_stack(i + 1), {p.x - h1, p.y - h1, p.x + h1, p.y + h1}});
            }
        }
    }
    int layer_id_stack(int s) const { return s; }  // stack layers were interned first (ids 0..5)
};

}  // namespace

PYBIND11_MODULE(_pnr_native, mod) {
    mod.doc() = "Optional native kernels for pnr_tool";
    mod.attr("ABI_VERSION") = 1;
    mod.def("box_pairs", &box_pairs, py::arg("boxes"), py::arg("expand"));
    mod.def("box_cross_pairs", &box_cross_pairs, py::arg("a"), py::arg("b"));
    mod.def("py_round", &py_round);
    py::class_<StubRouter>(mod, "StubRouter")
        .def(py::init<py::dict, std::vector<std::pair<double, double>>, double, double>())
        .def("add_rect", &StubRouter::add_rect)
        .def("conflicts_rect", &StubRouter::conflicts_rect)
        .def("best_stub", &StubRouter::best_stub)
        .def("tracks_near", &StubRouter::tracks_near);
}
