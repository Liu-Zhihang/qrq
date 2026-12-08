#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;

namespace {

using Vec3 = std::array<double, 3>;
using Vec4 = std::array<double, 4>;

struct Box3 {
    Vec3 lower{};
    Vec3 upper{};
};

struct Box4 {
    Vec4 lower{};
    Vec4 upper{};
};

struct Segment3 {
    Vec3 start{};
    Vec3 end{};
    Box3 box{};
    std::int64_t trajectory{};
    std::int32_t category{};
};

struct Segment4 {
    Vec3 start3{};
    Vec3 end3{};
    Box3 box3{};
    Box4 box4{};
    std::int64_t trajectory{};
    std::int32_t category{};
};

bool intersects3(const Box3& a, const Box3& b) {
    for (int axis = 0; axis < 3; ++axis) {
        if (a.upper[axis] < b.lower[axis] || a.lower[axis] > b.upper[axis]) {
            return false;
        }
    }
    return true;
}

bool contains3(const Box3& outer, const Box3& inner) {
    for (int axis = 0; axis < 3; ++axis) {
        if (outer.lower[axis] > inner.lower[axis] || outer.upper[axis] < inner.upper[axis]) {
            return false;
        }
    }
    return true;
}

bool segment_intersects3(const Vec3& start, const Vec3& end, const Box3& query) {
    double enter = 0.0;
    double leave = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double direction = end[axis] - start[axis];
        if (std::abs(direction) <= std::numeric_limits<double>::epsilon()) {
            if (start[axis] < query.lower[axis] || start[axis] > query.upper[axis]) {
                return false;
            }
            continue;
        }
        double first = (query.lower[axis] - start[axis]) / direction;
        double second = (query.upper[axis] - start[axis]) / direction;
        if (first > second) {
            std::swap(first, second);
        }
        enter = std::max(enter, first);
        leave = std::min(leave, second);
        if (enter > leave) {
            return false;
        }
    }
    return true;
}

Vec3 center3(const Box3& box) {
    return Vec3{
        (box.lower[0] + box.upper[0]) * 0.5,
        (box.lower[1] + box.upper[1]) * 0.5,
        (box.lower[2] + box.upper[2]) * 0.5
    };
}

Vec4 center4(const Box4& box) {
    return Vec4{
        (box.lower[0] + box.upper[0]) * 0.5,
        (box.lower[1] + box.upper[1]) * 0.5,
        (box.lower[2] + box.upper[2]) * 0.5,
        (box.lower[3] + box.upper[3]) * 0.5
    };
}

Box3 union_boxes3(const Box3& a, const Box3& b) {
    Box3 result;
    for (int axis = 0; axis < 3; ++axis) {
        result.lower[axis] = std::min(a.lower[axis], b.lower[axis]);
        result.upper[axis] = std::max(a.upper[axis], b.upper[axis]);
    }
    return result;
}

Box4 union_boxes4(const Box4& a, const Box4& b) {
    Box4 result;
    for (int axis = 0; axis < 4; ++axis) {
        result.lower[axis] = std::min(a.lower[axis], b.lower[axis]);
        result.upper[axis] = std::max(a.upper[axis], b.upper[axis]);
    }
    return result;
}

enum class TreeKind { PackedRTree, TBTree, KDTree };

TreeKind parse_kind(const std::string& value) {
    if (value == "packed_rtree") return TreeKind::PackedRTree;
    if (value == "tb_tree") return TreeKind::TBTree;
    if (value == "kd_tree") return TreeKind::KDTree;
    throw std::invalid_argument("tree_type must be packed_rtree, tb_tree, or kd_tree");
}

std::vector<std::pair<std::int32_t, std::int32_t>> merge_closed_intervals(
    std::vector<std::pair<std::int32_t, std::int32_t>> ivs
) {
    std::vector<std::pair<std::int32_t, std::int32_t>> out;
    if (ivs.empty()) return out;
    std::sort(ivs.begin(), ivs.end());
    for (const auto& iv : ivs) {
        if (iv.first > iv.second) continue;
        if (out.empty() || static_cast<std::int64_t>(iv.first) > static_cast<std::int64_t>(out.back().second) + 1) {
            out.push_back(iv);
        } else {
            out.back().second = std::max(out.back().second, iv.second);
        }
    }
    return out;
}

bool cat_in_intervals(
    std::int32_t cat,
    const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs
) {
    for (const auto& iv : merged_ivs) {
        if (cat >= iv.first && cat <= iv.second) return true;
    }
    return false;
}

bool range_intersects_intervals(
    double lo, double hi,
    const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs
) {
    for (const auto& iv : merged_ivs) {
        if (hi >= static_cast<double>(iv.first) && lo <= static_cast<double>(iv.second)) {
            return true;
        }
    }
    return false;
}

bool range_contained_in_intervals(
    double lo, double hi,
    const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs
) {
    for (const auto& iv : merged_ivs) {
        if (static_cast<double>(iv.first) <= lo && hi <= static_cast<double>(iv.second)) {
            return true;
        }
    }
    return false;
}

}  // namespace

// ============================================================================
// 1. 3D Spatio-Temporal Tree with Sidecar Semantics & Node Sketches (Mode II)
// ============================================================================
class SemanticTrajectoryTree3D {
public:
    SemanticTrajectoryTree3D(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& starts,
        const py::array_t<double, py::array::c_style | py::array::forcecast>& ends,
        const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& trajectories,
        const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& categories,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& quant_embeddings,
        int branching_factor,
        const std::string& tree_type
    ) : branching_factor_(branching_factor), kind_(parse_kind(tree_type)), tree_type_(tree_type) {
        if (branching_factor_ < 2 || (branching_factor_ & (branching_factor_ - 1)) != 0) {
            throw std::invalid_argument("branching_factor must be a power of two and at least 2");
        }
        read_inputs(starts, ends, trajectories, categories, quant_embeddings);
        build();
        build_sketches();
    }

    // Baseline 3D audit compatibility when semantic predicate filtering is disabled
    py::dict audit_query_no_semantic(
        double xmin, double xmax,
        double ymin, double ymax,
        double tmin, double tmax,
        bool verify_coverage = false
    ) const {
        const Box3 query_box = make_query(xmin, xmax, ymin, ymax, tmin, tmax);
        std::uint64_t classical_io = 0;
        const std::uint64_t count = classical_count_geo(root_, query_box, classical_io);
        AuditFrontier audit;
        audit_frontier_geo(query_box, std::vector<std::size_t>{root_}, 0, verify_coverage, audit);
        if ((count > 0) != (audit.witness_height > 0)) {
            throw std::logic_error("exact answers and audit witness disagree");
        }

        const double scans = static_cast<double>(audit.scan_slots);
        double valid_expected_io = scans;
        double legacy_expected_io = scans;
        double padded_expected_io = scans;
        double padded_domain = 0.0;
        double valid_success_probability = 0.0;
        double padded_success_probability = 0.0;
        if (count > 0) {
            const double answers = static_cast<double>(count);
            const double records = static_cast<double>(audit.frontier_records);
            const double witness_height = static_cast<double>(audit.witness_height);
            padded_domain = static_cast<double>(audit.frontier_nodes) * std::pow(
                static_cast<double>(branching_factor_), witness_height
            );
            valid_success_probability = answers / records;
            padded_success_probability = answers / padded_domain;
            valid_expected_io += witness_height * records / answers;
            legacy_expected_io += witness_height * records / std::min(records, answers + 1.0);
            padded_expected_io += witness_height * padded_domain / answers;
        }

        py::object candidate_covers_answers = py::none();
        if (verify_coverage) {
            std::vector<std::size_t> candidates;
            candidates.reserve(audit.frontier_records);
            for (std::size_t node_id : audit.witness_frontier) {
                collect_subtree_ids(node_id, candidates);
            }
            std::vector<std::size_t> answers;
            collect_ids_geo(root_, query_box, answers);
            std::sort(candidates.begin(), candidates.end());
            std::sort(answers.begin(), answers.end());
            candidate_covers_answers = py::bool_(std::includes(
                candidates.begin(), candidates.end(), answers.begin(), answers.end()
            ));
        }

        return py::dict(
            "result_count"_a = count,
            "classical_io"_a = classical_io,
            "scan_slots"_a = audit.scan_slots,
            "frontier_nodes"_a = audit.frontier_nodes,
            "frontier_records"_a = audit.frontier_records,
            "witness_height"_a = audit.witness_height,
            "witness_kind"_a = audit.witness_kind,
            "witness_depth"_a = audit.witness_depth,
            "valid_expected_io"_a = valid_expected_io,
            "legacy_expected_io"_a = legacy_expected_io,
            "padded_domain"_a = padded_domain,
            "padded_expected_io"_a = padded_expected_io,
            "valid_success_probability"_a = valid_success_probability,
            "padded_success_probability"_a = padded_success_probability,
            "candidate_covers_answers"_a = candidate_covers_answers,
            "tree_type"_a = tree_type_,
            "branching_factor"_a = branching_factor_,
            "tree_height"_a = height(),
            "truth_source"_a = "offline_classical_exact_count"
        );
    }

    py::dict query_category(
        double xmin, double xmax,
        double ymin, double ymax,
        double tmin, double tmax,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& raw_intervals,
        const std::string& mode,
        bool verify = false
    ) const {
        if (mode != "plain" && mode != "sum") {
            throw std::invalid_argument("mode must be 'plain' or 'sum'");
        }
        const bool use_sketch = (mode == "sum");
        const Box3 query_box = make_query(xmin, xmax, ymin, ymax, tmin, tmax);
        const auto merged_ivs = merge_closed_intervals(raw_intervals);
        const std::vector<std::uint64_t> qmask = build_category_mask(merged_ivs);

        auto record_pred = [&](std::size_t item) -> bool {
            return cat_in_intervals_or_mask(segments_[item].category, merged_ivs, qmask);
        };
        auto sketch_disjoint = [&](std::size_t node_id) -> bool {
            return !node_mask_intersects(node_id, qmask);
        };
        auto sketch_proves_exists = [&](std::size_t node_id) -> bool {
            return node_mask_intersects(node_id, qmask);
        };
        auto sketch_all_match = [&](std::size_t node_id) -> bool {
            return all_cats_nonneg_ && node_mask_subset_of(node_id, qmask);
        };

        return execute_mode2_query(
            query_box, use_sketch, record_pred, sketch_disjoint, sketch_proves_exists, sketch_all_match, verify
        );
    }

    py::dict query_embedding(
        double xmin, double xmax,
        double ymin, double ymax,
        double tmin, double tmax,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& query_vec,
        std::int64_t tau_int,
        const std::string& mode,
        bool verify = false
    ) const {
        if (mode != "plain" && mode != "sum") {
            throw std::invalid_argument("mode must be 'plain' or 'sum'");
        }
        const py::buffer_info qinfo = query_vec.request();
        if (qinfo.ndim != 1 || static_cast<std::size_t>(qinfo.shape[0]) != emb_dim_ || emb_dim_ == 0) {
            throw std::invalid_argument("query_vec dimension must match tree embedding dimension > 0");
        }
        const auto* qptr = static_cast<const std::int16_t*>(qinfo.ptr);
        const bool use_sketch = (mode == "sum");
        const Box3 query_box = make_query(xmin, xmax, ymin, ymax, tmin, tmax);

        auto record_pred = [&](std::size_t item) -> bool {
            const std::int16_t* v = &embeddings_[item * emb_dim_];
            std::int64_t dot = 0;
            for (std::size_t j = 0; j < emb_dim_; ++j) {
                dot += static_cast<std::int64_t>(qptr[j]) * static_cast<std::int64_t>(v[j]);
            }
            return dot >= tau_int;
        };
        auto sketch_disjoint = [&](std::size_t node_id) -> bool {
            return embedding_upper_bound(node_id, qptr) < tau_int;
        };
        auto sketch_proves_exists = [&](std::size_t /*node_id*/) -> bool {
            return false;  // Embedding upper bound cannot prove existence
        };
        auto sketch_all_match = [&](std::size_t /*node_id*/) -> bool {
            return false;
        };

        return execute_mode2_query(
            query_box, use_sketch, record_pred, sketch_disjoint, sketch_proves_exists, sketch_all_match, verify
        );
    }

    py::dict query_hybrid(
        double xmin, double xmax,
        double ymin, double ymax,
        double tmin, double tmax,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& raw_intervals,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& query_vec,
        std::int64_t tau_int,
        const std::string& mode,
        bool verify = false
    ) const {
        if (mode != "plain" && mode != "sum") {
            throw std::invalid_argument("mode must be 'plain' or 'sum'");
        }
        const py::buffer_info qinfo = query_vec.request();
        if (qinfo.ndim != 1 || static_cast<std::size_t>(qinfo.shape[0]) != emb_dim_ || emb_dim_ == 0) {
            throw std::invalid_argument("query_vec dimension must match tree embedding dimension > 0");
        }
        const auto* qptr = static_cast<const std::int16_t*>(qinfo.ptr);
        const bool use_sketch = (mode == "sum");
        const Box3 query_box = make_query(xmin, xmax, ymin, ymax, tmin, tmax);
        const auto merged_ivs = merge_closed_intervals(raw_intervals);
        const std::vector<std::uint64_t> qmask = build_category_mask(merged_ivs);

        auto record_pred = [&](std::size_t item) -> bool {
            if (!cat_in_intervals_or_mask(segments_[item].category, merged_ivs, qmask)) return false;
            const std::int16_t* v = &embeddings_[item * emb_dim_];
            std::int64_t dot = 0;
            for (std::size_t j = 0; j < emb_dim_; ++j) {
                dot += static_cast<std::int64_t>(qptr[j]) * static_cast<std::int64_t>(v[j]);
            }
            return dot >= tau_int;
        };
        auto sketch_disjoint = [&](std::size_t node_id) -> bool {
            if (!node_mask_intersects(node_id, qmask)) return true;
            return embedding_upper_bound(node_id, qptr) < tau_int;
        };
        auto sketch_proves_exists = [&](std::size_t /*node_id*/) -> bool {
            return false;
        };
        auto sketch_all_match = [&](std::size_t /*node_id*/) -> bool {
            return false;
        };

        return execute_mode2_query(
            query_box, use_sketch, record_pred, sketch_disjoint, sketch_proves_exists, sketch_all_match, verify
        );
    }

    // Batch multi-threaded queries (GIL-released, read-only tree traversal, zero extra tree memory)
    struct BatchNoSemRow {
        std::uint64_t result_count{};
        std::uint64_t classical_io{};
        std::uint64_t scan_slots{};
        std::uint64_t frontier_nodes{};
        std::uint64_t frontier_records{};
        std::int32_t witness_height{};
        std::uint8_t internal_witness{};
    };

    struct BatchMode2Row {
        std::uint64_t k_geo{};
        std::uint64_t k_S{};
        std::uint64_t classical_io{};
        std::uint64_t sem_tests{};
        std::uint64_t scan_slots{};
        std::uint64_t frontier_nodes{};
        std::uint64_t w{};
        std::int32_t h{};
        std::uint8_t internal_witness{};
    };

    py::dict batch_audit_no_semantic(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        int num_threads = 32
    ) const {
        const auto qinfo = validate_queries_2d(queries_2d);
        const std::size_t n_q = static_cast<std::size_t>(qinfo.shape[0]);
        const double* qraw = static_cast<const double*>(qinfo.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        std::vector<BatchNoSemRow> rows(n_q);
        const int n_thr = std::max(1, std::min<int>(num_threads, static_cast<int>(n_q)));
        {
            py::gil_scoped_release release;
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(n_thr));
            for (int tid = 0; tid < n_thr; ++tid) {
                threads.emplace_back([&, tid]() {
                    const std::size_t beg = (n_q * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(n_thr);
                    const std::size_t end = (n_q * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(n_thr);
                    std::vector<std::size_t> bfs_curr;
                    std::vector<std::size_t> bfs_next;
                    bfs_curr.reserve(256);
                    bfs_next.reserve(256);
                    for (std::size_t i = beg; i < end; ++i) {
                        std::uint64_t cio = 0;
                        const std::uint64_t cnt = classical_count_geo(root_, qboxes[i], cio);
                        AuditFrontier audit;
                        audit_frontier_geo_iter(qboxes[i], bfs_curr, bfs_next, false, audit);
                        rows[i] = BatchNoSemRow{
                            cnt, cio, audit.scan_slots,
                            static_cast<std::uint64_t>(audit.frontier_nodes),
                            static_cast<std::uint64_t>(audit.frontier_records),
                            static_cast<std::int32_t>(audit.witness_height),
                            static_cast<std::uint8_t>(audit.witness_kind == "contained_subtree" ? 1 : 0)
                        };
                    }
                });
            }
            for (auto& th : threads) th.join();
        }
        return pack_no_sem_rows(rows);
    }

    py::dict batch_query_category(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& raw_intervals,
        const std::string& mode,
        bool compute_k_geo = false,
        int num_threads = 32
    ) const {
        if (mode != "plain" && mode != "sum") {
            throw std::invalid_argument("mode must be 'plain' or 'sum'");
        }
        const auto qinfo = validate_queries_2d(queries_2d);
        const std::size_t n_q = static_cast<std::size_t>(qinfo.shape[0]);
        const double* qraw = static_cast<const double*>(qinfo.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        const bool use_sketch = (mode == "sum");
        const auto merged_ivs = merge_closed_intervals(raw_intervals);
        const std::vector<std::uint64_t> qmask = build_category_mask(merged_ivs);
        const bool single_word = (cat_words_count_ == 1 && all_cats_nonneg_);
        const std::uint64_t qmask0 = qmask.empty() ? 0ULL : qmask[0];

        auto record_pred = [&](std::size_t item) -> bool {
            const std::int32_t c = segments_[item].category;
            if (single_word) {
                return ((qmask0 >> static_cast<unsigned>(c)) & 1ULL) != 0ULL;
            }
            return cat_in_intervals_or_mask(c, merged_ivs, qmask);
        };
        auto sketch_disjoint = [&](std::size_t node_id) -> bool {
            if (single_word) {
                return (node_cat_bits_[node_id] & qmask0) == 0ULL;
            }
            return !node_mask_intersects(node_id, qmask);
        };
        auto sketch_proves_exists = [&](std::size_t node_id) -> bool {
            if (single_word) {
                return (node_cat_bits_[node_id] & qmask0) != 0ULL;
            }
            return node_mask_intersects(node_id, qmask);
        };
        auto sketch_all_match = [&](std::size_t node_id) -> bool {
            if (single_word) {
                const std::uint64_t bits = node_cat_bits_[node_id];
                return bits != 0ULL && (bits & ~qmask0) == 0ULL;
            }
            return all_cats_nonneg_ && node_mask_subset_of(node_id, qmask);
        };

        return run_batch_mode2(
            qboxes, use_sketch, compute_k_geo, num_threads,
            record_pred, sketch_disjoint, sketch_proves_exists, sketch_all_match
        );
    }

    py::list batch_query_category_multi_plain(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>>& list_of_raw_intervals,
        int num_threads = 32
    ) const {
        const auto qinfo = validate_queries_2d(queries_2d);
        const std::size_t n_q = static_cast<std::size_t>(qinfo.shape[0]);
        const double* qraw = static_cast<const double*>(qinfo.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        const std::size_t n_p = list_of_raw_intervals.size();
        if (n_p == 0) {
            return py::list();
        }
        const std::size_t num_nodes = nodes_.size();
        if (num_nodes >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
            segments_.size() >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::overflow_error("tree size exceeds uint32 DP limit");
        }

        std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> merged_list(n_p);
        std::vector<std::vector<std::uint64_t>> qmasks(n_p);
        for (std::size_t p = 0; p < n_p; ++p) {
            merged_list[p] = merge_closed_intervals(list_of_raw_intervals[p]);
            qmasks[p] = build_category_mask(merged_list[p]);
        }

        std::vector<std::vector<BatchMode2Row>> rows_per_pred(
            n_p, std::vector<BatchMode2Row>(n_q)
        );
        const int n_thr = std::max(1, std::min<int>(num_threads, 256));
        const int q_thr = std::max(1, std::min<int>(n_thr, static_cast<int>(n_q)));
        const std::uint64_t b_slots = static_cast<std::uint64_t>(branching_factor_);
        const bool use_lut = (all_cats_nonneg_ && max_category_ < 65536);

        constexpr std::size_t MAX_DP_BYTES = 16ULL << 30;
        const std::size_t chunk_cap = std::max<std::size_t>(
            1ULL, std::min<std::size_t>(64ULL, MAX_DP_BYTES / std::max<std::size_t>(1ULL, num_nodes * sizeof(std::uint32_t)))
        );

        for (std::size_t p0 = 0; p0 < n_p; p0 += chunk_cap) {
            const std::size_t m = std::min(chunk_cap, n_p - p0);
            const std::uint64_t chunk_all_mask = (m == 64) ? ~0ULL : ((1ULL << m) - 1ULL);

            std::vector<std::uint64_t> cat_lut;
            if (use_lut) {
                cat_lut.assign(static_cast<std::size_t>(max_category_) + 1ULL, 0ULL);
                for (std::size_t j = 0; j < m; ++j) {
                    const std::uint64_t bit = (1ULL << j);
                    for (const auto& iv : merged_list[p0 + j]) {
                        const std::int32_t lo = std::max<std::int32_t>(0, iv.first);
                        const std::int32_t hi = std::min<std::int32_t>(max_category_, iv.second);
                        for (std::int32_t c = lo; c <= hi; ++c) {
                            cat_lut[static_cast<std::size_t>(c)] |= bit;
                        }
                    }
                }
            }
            auto pred_chunk_mask = [&](std::int32_t cat) -> std::uint64_t {
                if (use_lut) {
                    return cat_lut[static_cast<std::size_t>(cat)];
                }
                std::uint64_t cm = 0ULL;
                for (std::size_t j = 0; j < m; ++j) {
                    if (cat_in_intervals_or_mask(cat, merged_list[p0 + j], qmasks[p0 + j])) {
                        cm |= (1ULL << j);
                    }
                }
                return cm;
            };

            std::vector<std::uint32_t> dp_kS(num_nodes * m, 0U);
            for (const auto& lr : level_ranges_) {
                const std::size_t l_beg = lr.first;
                const std::size_t l_end = lr.second;
                const std::size_t l_cnt = l_end - l_beg;
                const int l_thr = (l_cnt < 1024ULL) ? 1 : std::min<int>(n_thr, static_cast<int>(l_cnt));
                auto run_range = [&](std::size_t rb, std::size_t re) {
                    for (std::size_t nid = rb; nid < re; ++nid) {
                        const Node& nd = nodes_[nid];
                        std::uint32_t* dst = &dp_kS[nid * m];
                        if (nd.leaf) {
                            for (const Entry& e : nd.entries) {
                                if (!e.valid) continue;
                                std::uint64_t hm = pred_chunk_mask(segments_[static_cast<std::size_t>(e.item)].category);
                                while (hm) {
                                    const int j = __builtin_ctzll(hm);
                                    hm &= hm - 1;
                                    ++dst[j];
                                }
                            }
                        } else {
                            for (const Entry& e : nd.entries) {
                                if (!e.valid || e.child < 0) continue;
                                const std::uint32_t* c_ptr = &dp_kS[static_cast<std::size_t>(e.child) * m];
                                for (std::size_t j = 0; j < m; ++j) {
                                    dst[j] += c_ptr[j];
                                }
                            }
                        }
                    }
                };
                if (l_thr == 1) {
                    run_range(l_beg, l_end);
                } else {
                    py::gil_scoped_release release;
                    std::vector<std::thread> threads;
                    threads.reserve(static_cast<std::size_t>(l_thr));
                    for (int tid = 0; tid < l_thr; ++tid) {
                        const std::size_t rb = l_beg + (l_cnt * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(l_thr);
                        const std::size_t re = l_beg + (l_cnt * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(l_thr);
                        threads.emplace_back(run_range, rb, re);
                    }
                    for (auto& th : threads) th.join();
                }
            }

            {
                py::gil_scoped_release release;
                std::atomic<std::size_t> next_q{0};
                std::vector<std::thread> threads;
                threads.reserve(static_cast<std::size_t>(q_thr));
                for (int tid = 0; tid < q_thr; ++tid) {
                    threads.emplace_back([&]() {
                        std::array<std::uint64_t, 64> ks{};
                        std::array<std::uint64_t, 64> first_slot{};
                        for (;;) {
                            const std::size_t i0 = next_q.fetch_add(static_cast<std::size_t>(16), std::memory_order_relaxed);
                            if (i0 >= n_q) break;
                            const std::size_t i1 = std::min<std::size_t>(i0 + static_cast<std::size_t>(16), n_q);
                            for (std::size_t i = i0; i < i1; ++i) {
                                const Box3& qb = qboxes[i];
                                std::uint64_t visited_nodes = 0ULL;
                                std::uint64_t s_internal = 0ULL;
                                std::uint64_t leaf_nodes = 0ULL;
                                std::uint64_t leaf_weight = 0ULL;
                                std::uint64_t leaf_slot_cursor = 0ULL;
                                std::uint64_t k_geo = 0ULL;
                                std::uint64_t unfound_mask = chunk_all_mask;
                                for (std::size_t j = 0; j < m; ++j) {
                                    ks[j] = 0ULL;
                                    first_slot[j] = 0ULL;
                                }

                                auto find_first_slot_contained = [&](std::size_t cid, int j) -> std::uint64_t {
                                    std::uint64_t off = 0ULL;
                                    std::size_t cur = cid;
                                    while (!nodes_[cur].leaf) {
                                        const Node& nd = nodes_[cur];
                                        bool descended = false;
                                        for (const Entry& ce : nd.entries) {
                                            if (!ce.valid || ce.child < 0) continue;
                                            const std::size_t gcid = static_cast<std::size_t>(ce.child);
                                            if (dp_kS[gcid * m + static_cast<std::size_t>(j)] > 0U) {
                                                cur = gcid;
                                                descended = true;
                                                break;
                                            }
                                            off += static_cast<std::uint64_t>(subtree_leaves_[gcid]) * b_slots;
                                        }
                                        if (!descended) break;
                                    }
                                    const Node& lnd = nodes_[cur];
                                    for (const Entry& le : lnd.entries) {
                                        ++off;
                                        if (!le.valid) continue;
                                        const std::int32_t cat = segments_[static_cast<std::size_t>(le.item)].category;
                                        if ((pred_chunk_mask(cat) >> j) & 1ULL) {
                                            break;
                                        }
                                    }
                                    return leaf_slot_cursor + off;
                                };

                                auto dfs_plain = [&](auto& self, std::size_t nid) -> void {
                                    const Node& node = nodes_[nid];
                                    if (!node.leaf) {
                                        ++visited_nodes;
                                        s_internal += static_cast<std::uint64_t>(node.entries.size());
                                        for (const Entry& entry : node.entries) {
                                            if (!entry.valid || entry.child < 0 || !intersects3(entry.box, qb)) continue;
                                            const std::size_t cid = static_cast<std::size_t>(entry.child);
                                            if (contains3(qb, entry.box)) {
                                                const Node& cnode = nodes_[cid];
                                                const std::uint64_t cl = static_cast<std::uint64_t>(subtree_leaves_[cid]);
                                                visited_nodes += static_cast<std::uint64_t>(cnode.subtree_nodes);
                                                s_internal += (static_cast<std::uint64_t>(cnode.subtree_nodes) - cl) * b_slots;
                                                leaf_nodes += cl;
                                                leaf_weight += static_cast<std::uint64_t>(cnode.weight);
                                                k_geo += static_cast<std::uint64_t>(cnode.weight);
                                                const std::uint32_t* c_ks = &dp_kS[cid * m];
                                                for (std::size_t j = 0; j < m; ++j) {
                                                    ks[j] += static_cast<std::uint64_t>(c_ks[j]);
                                                }
                                                std::uint64_t um = unfound_mask;
                                                while (um) {
                                                    const int j = __builtin_ctzll(um);
                                                    um &= um - 1;
                                                    if (c_ks[j] > 0U) {
                                                        first_slot[j] = find_first_slot_contained(cid, j);
                                                        unfound_mask &= ~(1ULL << j);
                                                    }
                                                }
                                                leaf_slot_cursor += cl * b_slots;
                                                continue;
                                            }
                                            self(self, cid);
                                        }
                                    } else {
                                        ++visited_nodes;
                                        ++leaf_nodes;
                                        leaf_weight += static_cast<std::uint64_t>(node.weight);
                                        for (const Entry& entry : node.entries) {
                                            ++leaf_slot_cursor;
                                            if (!entry.valid) continue;
                                            const std::size_t item = static_cast<std::size_t>(entry.item);
                                            const auto& seg = segments_[item];
                                            if (!segment_intersects3(seg.start, seg.end, qb)) continue;
                                            ++k_geo;
                                            std::uint64_t hm = pred_chunk_mask(seg.category);
                                            std::uint64_t nf = hm & unfound_mask;
                                            while (hm) {
                                                const int j = __builtin_ctzll(hm);
                                                hm &= hm - 1;
                                                ++ks[j];
                                            }
                                            while (nf) {
                                                const int j = __builtin_ctzll(nf);
                                                nf &= nf - 1;
                                                first_slot[j] = leaf_slot_cursor;
                                                unfound_mask &= ~(1ULL << j);
                                            }
                                        }
                                    }
                                };

                                dfs_plain(dfs_plain, root_);

                                if (leaf_nodes == 0ULL) {
                                    for (std::size_t j = 0; j < m; ++j) {
                                        rows_per_pred[p0 + j][i] = BatchMode2Row{
                                            0ULL, 0ULL, visited_nodes, 0ULL, s_internal, 0ULL, 0ULL, 0, 0
                                        };
                                    }
                                } else {
                                    for (std::size_t j = 0; j < m; ++j) {
                                        if (ks[j] > 0ULL) {
                                            rows_per_pred[p0 + j][i] = BatchMode2Row{
                                                k_geo, ks[j], visited_nodes, k_geo,
                                                s_internal + first_slot[j],
                                                leaf_nodes, leaf_weight, 1, 0
                                            };
                                        } else {
                                            rows_per_pred[p0 + j][i] = BatchMode2Row{
                                                k_geo, 0ULL, visited_nodes, k_geo,
                                                s_internal + leaf_slot_cursor,
                                                0ULL, 0ULL, 0, 0
                                            };
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
        }

        py::list result;
        for (std::size_t p = 0; p < n_p; ++p) {
            result.append(pack_mode2_rows(rows_per_pred[p]));
        }
        return result;
    }

    py::list batch_query_category_multi_sum(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>>& list_of_raw_intervals,
        int num_threads = 32
    ) const {
        const auto qinfo = validate_queries_2d(queries_2d);
        const std::size_t n_q = static_cast<std::size_t>(qinfo.shape[0]);
        const double* qraw = static_cast<const double*>(qinfo.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        const std::size_t n_p = list_of_raw_intervals.size();
        if (n_p == 0) {
            return py::list();
        }
        const std::size_t num_nodes = nodes_.size();
        if (num_nodes >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
            segments_.size() >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::overflow_error("tree size exceeds uint32 DP limit");
        }

        std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> merged_list(n_p);
        std::vector<std::vector<std::uint64_t>> qmasks(n_p);
        std::vector<std::uint64_t> qmask0s(n_p, 0ULL);
        for (std::size_t p = 0; p < n_p; ++p) {
            merged_list[p] = merge_closed_intervals(list_of_raw_intervals[p]);
            qmasks[p] = build_category_mask(merged_list[p]);
            if (!qmasks[p].empty()) qmask0s[p] = qmasks[p][0];
        }

        std::vector<std::vector<BatchMode2Row>> rows_per_pred(
            n_p, std::vector<BatchMode2Row>(n_q)
        );
        const int n_thr = std::max(1, std::min<int>(num_threads, 256));
        const int q_thr = std::max(1, std::min<int>(n_thr, static_cast<int>(n_q)));
        const std::uint64_t b_slots = static_cast<std::uint64_t>(branching_factor_);
        const bool single_word = (cat_words_count_ == 1 && all_cats_nonneg_);
        const bool use_lut = (all_cats_nonneg_ && max_category_ < 65536);

        constexpr std::size_t MAX_DP_BYTES = 16ULL << 30;
        const std::size_t chunk_cap = std::max<std::size_t>(
            1ULL, std::min<std::size_t>(64ULL, MAX_DP_BYTES / std::max<std::size_t>(1ULL, num_nodes * 3ULL * sizeof(std::uint32_t)))
        );

        for (std::size_t p0 = 0; p0 < n_p; p0 += chunk_cap) {
            const std::size_t m = std::min(chunk_cap, n_p - p0);
            const std::uint64_t chunk_all_mask = (m == 64) ? ~0ULL : ((1ULL << m) - 1ULL);

            std::vector<std::uint64_t> cat_lut;
            if (use_lut) {
                cat_lut.assign(static_cast<std::size_t>(max_category_) + 1ULL, 0ULL);
                for (std::size_t j = 0; j < m; ++j) {
                    const std::uint64_t bit = (1ULL << j);
                    for (const auto& iv : merged_list[p0 + j]) {
                        const std::int32_t lo = std::max<std::int32_t>(0, iv.first);
                        const std::int32_t hi = std::min<std::int32_t>(max_category_, iv.second);
                        for (std::int32_t c = lo; c <= hi; ++c) {
                            cat_lut[static_cast<std::size_t>(c)] |= bit;
                        }
                    }
                }
            }
            auto pred_chunk_mask = [&](std::int32_t cat) -> std::uint64_t {
                if (use_lut) {
                    return cat_lut[static_cast<std::size_t>(cat)];
                }
                std::uint64_t cm = 0ULL;
                for (std::size_t j = 0; j < m; ++j) {
                    if (cat_in_intervals_or_mask(cat, merged_list[p0 + j], qmasks[p0 + j])) {
                        cm |= (1ULL << j);
                    }
                }
                return cm;
            };

            std::vector<std::uint32_t> dp_io(num_nodes * m, 0U);
            std::vector<std::uint32_t> dp_st(num_nodes * m, 0U);
            std::vector<std::uint32_t> dp_kS(num_nodes * m, 0U);

            for (const auto& lr : level_ranges_) {
                const std::size_t l_beg = lr.first;
                const std::size_t l_end = lr.second;
                const std::size_t l_cnt = l_end - l_beg;
                const int l_thr = (l_cnt < 1024ULL) ? 1 : std::min<int>(n_thr, static_cast<int>(l_cnt));
                auto run_range = [&](std::size_t rb, std::size_t re) {
                    for (std::size_t nid = rb; nid < re; ++nid) {
                        const Node& nd = nodes_[nid];
                        std::uint32_t* o_io = &dp_io[nid * m];
                        std::uint32_t* o_st = &dp_st[nid * m];
                        std::uint32_t* o_ks = &dp_kS[nid * m];
                        std::uint64_t mixed_mask = 0ULL;

                        if (single_word) {
                            const std::uint64_t nbits = node_cat_bits_[nid];
                            for (std::size_t j = 0; j < m; ++j) {
                                const std::uint64_t qm = qmask0s[p0 + j];
                                if ((nbits & qm) == 0ULL) continue;
                                if ((nbits & ~qm) == 0ULL) {
                                    o_io[j] = static_cast<std::uint32_t>(nd.subtree_nodes);
                                    o_st[j] = static_cast<std::uint32_t>(nd.weight);
                                    o_ks[j] = static_cast<std::uint32_t>(nd.weight);
                                } else {
                                    mixed_mask |= (1ULL << j);
                                }
                            }
                        } else {
                            const std::uint64_t* nbits = &node_cat_bits_[nid * cat_words_count_];
                            for (std::size_t j = 0; j < m; ++j) {
                                const std::uint64_t* qm = qmasks[p0 + j].data();
                                bool any_inter = false;
                                bool all_sub = all_cats_nonneg_;
                                for (std::size_t w = 0; w < cat_words_count_; ++w) {
                                    const std::uint64_t bw = nbits[w];
                                    const std::uint64_t qw = qm[w];
                                    if (bw & qw) any_inter = true;
                                    if (bw & ~qw) all_sub = false;
                                }
                                if (!any_inter) continue;
                                if (all_sub) {
                                    o_io[j] = static_cast<std::uint32_t>(nd.subtree_nodes);
                                    o_st[j] = static_cast<std::uint32_t>(nd.weight);
                                    o_ks[j] = static_cast<std::uint32_t>(nd.weight);
                                } else {
                                    mixed_mask |= (1ULL << j);
                                }
                            }
                        }

                        if (!mixed_mask) continue;
                        if (nd.leaf) {
                            const std::uint32_t wt = static_cast<std::uint32_t>(nd.weight);
                            std::uint64_t mm = mixed_mask;
                            while (mm) {
                                const int j = __builtin_ctzll(mm);
                                mm &= mm - 1;
                                o_io[j] = 1U;
                                o_st[j] = wt;
                            }
                            for (const Entry& e : nd.entries) {
                                if (!e.valid) continue;
                                std::uint64_t hm = pred_chunk_mask(segments_[static_cast<std::size_t>(e.item)].category) & mixed_mask;
                                while (hm) {
                                    const int j = __builtin_ctzll(hm);
                                    hm &= hm - 1;
                                    ++o_ks[j];
                                }
                            }
                        } else {
                            std::uint64_t mm = mixed_mask;
                            while (mm) {
                                const int j = __builtin_ctzll(mm);
                                mm &= mm - 1;
                                o_io[j] = 1U;
                            }
                            for (const Entry& e : nd.entries) {
                                if (!e.valid || e.child < 0) continue;
                                const std::size_t cid = static_cast<std::size_t>(e.child);
                                const std::uint32_t* c_io = &dp_io[cid * m];
                                const std::uint32_t* c_st = &dp_st[cid * m];
                                const std::uint32_t* c_ks = &dp_kS[cid * m];
                                mm = mixed_mask;
                                while (mm) {
                                    const int j = __builtin_ctzll(mm);
                                    mm &= mm - 1;
                                    o_io[j] += c_io[j];
                                    o_st[j] += c_st[j];
                                    o_ks[j] += c_ks[j];
                                }
                            }
                        }
                    }
                };
                if (l_thr == 1) {
                    run_range(l_beg, l_end);
                } else {
                    py::gil_scoped_release release;
                    std::vector<std::thread> threads;
                    threads.reserve(static_cast<std::size_t>(l_thr));
                    for (int tid = 0; tid < l_thr; ++tid) {
                        const std::size_t rb = l_beg + (l_cnt * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(l_thr);
                        const std::size_t re = l_beg + (l_cnt * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(l_thr);
                        threads.emplace_back(run_range, rb, re);
                    }
                    for (auto& th : threads) th.join();
                }
            }

            std::uint64_t root_mask_const = 0ULL;
            for (std::size_t j = 0; j < m; ++j) {
                if (dp_io[root_ * m + j] != 0U) {
                    root_mask_const |= (1ULL << j);
                }
            }
            const std::uint64_t root_pruned_const = chunk_all_mask & ~root_mask_const;

            {
                py::gil_scoped_release release;
                std::atomic<std::size_t> next_q{0};
                std::vector<std::thread> threads;
                threads.reserve(static_cast<std::size_t>(q_thr));
                for (int tid = 0; tid < q_thr; ++tid) {
                    threads.emplace_back([&]() {
                        std::vector<std::size_t> bfs_curr;
                        std::vector<std::size_t> bfs_next;
                        bfs_curr.reserve(256);
                        bfs_next.reserve(256);
                        std::array<std::uint64_t, 64> cio{};
                        std::array<std::uint64_t, 64> st{};
                        std::array<std::uint64_t, 64> ks{};

                        for (;;) {
                            const std::size_t i0 = next_q.fetch_add(static_cast<std::size_t>(16), std::memory_order_relaxed);
                            if (i0 >= n_q) break;
                            const std::size_t i1 = std::min<std::size_t>(i0 + static_cast<std::size_t>(16), n_q);
                            for (std::size_t i = i0; i < i1; ++i) {
                                const Box3& qb = qboxes[i];
                                {
                                    std::uint64_t pr = root_pruned_const;
                                    while (pr) {
                                        const int j = __builtin_ctzll(pr);
                                        pr &= pr - 1;
                                        rows_per_pred[p0 + static_cast<std::size_t>(j)][i] = BatchMode2Row{
                                            0ULL, 0ULL, 1ULL, 0ULL, b_slots, 0ULL, 0ULL, 0, 0
                                        };
                                    }
                                }
                                if (!root_mask_const) continue;

                                {
                                    std::uint64_t rm = root_mask_const;
                                    while (rm) {
                                        const int j = __builtin_ctzll(rm);
                                        rm &= rm - 1;
                                        cio[j] = 0ULL;
                                        st[j] = 0ULL;
                                        ks[j] = 0ULL;
                                    }
                                }

                                auto dfs_sum = [&](auto& self, std::size_t nid, std::uint64_t active_mask) -> void {
                                    {
                                        std::uint64_t a = active_mask;
                                        while (a) {
                                            const int j = __builtin_ctzll(a);
                                            a &= a - 1;
                                            ++cio[j];
                                        }
                                    }
                                    const Node& node = nodes_[nid];
                                    for (const Entry& entry : node.entries) {
                                        if (!entry.valid || !intersects3(entry.box, qb)) continue;
                                        if (entry.child >= 0) {
                                            const std::size_t cid = static_cast<std::size_t>(entry.child);
                                            const std::uint32_t* c_io = &dp_io[cid * m];
                                            std::uint64_t child_mask = 0ULL;
                                            std::uint64_t a = active_mask;
                                            while (a) {
                                                const int j = __builtin_ctzll(a);
                                                a &= a - 1;
                                                if (c_io[j] != 0U) child_mask |= (1ULL << j);
                                            }
                                            if (!child_mask) continue;
                                            if (contains3(qb, entry.box)) {
                                                const std::uint32_t* c_st = &dp_st[cid * m];
                                                const std::uint32_t* c_ks = &dp_kS[cid * m];
                                                while (child_mask) {
                                                    const int j = __builtin_ctzll(child_mask);
                                                    child_mask &= child_mask - 1;
                                                    cio[j] += static_cast<std::uint64_t>(c_io[j]);
                                                    st[j] += static_cast<std::uint64_t>(c_st[j]);
                                                    ks[j] += static_cast<std::uint64_t>(c_ks[j]);
                                                }
                                                continue;
                                            }
                                            self(self, cid, child_mask);
                                        } else {
                                            const std::size_t item = static_cast<std::size_t>(entry.item);
                                            const auto& seg = segments_[item];
                                            if (segment_intersects3(seg.start, seg.end, qb)) {
                                                std::uint64_t hit_mask = pred_chunk_mask(seg.category) & active_mask;
                                                std::uint64_t a = active_mask;
                                                while (a) {
                                                    const int j = __builtin_ctzll(a);
                                                    a &= a - 1;
                                                    ++st[j];
                                                }
                                                while (hit_mask) {
                                                    const int j = __builtin_ctzll(hit_mask);
                                                    hit_mask &= hit_mask - 1;
                                                    ++ks[j];
                                                }
                                            }
                                        }
                                    }
                                };

                                dfs_sum(dfs_sum, root_, root_mask_const);

                                std::uint64_t rm = root_mask_const;
                                while (rm) {
                                    const int j = __builtin_ctzll(rm);
                                    rm &= rm - 1;
                                    AuditFrontier audit;
                                    quantum_bfs_mode2_iter(
                                        qb, bfs_curr, bfs_next, true,
                                        [&](std::size_t item) -> bool {
                                            return ((pred_chunk_mask(segments_[item].category) >> j) & 1ULL) != 0ULL;
                                        },
                                        [&](std::size_t cid) -> bool {
                                            return dp_io[cid * m + static_cast<std::size_t>(j)] == 0U;
                                        },
                                        [&](std::size_t cid) -> bool {
                                            return dp_io[cid * m + static_cast<std::size_t>(j)] != 0U;
                                        },
                                        false, audit
                                    );
                                    rows_per_pred[p0 + static_cast<std::size_t>(j)][i] = BatchMode2Row{
                                        0ULL, ks[j], cio[j], st[j], audit.scan_slots,
                                        static_cast<std::uint64_t>(audit.frontier_nodes),
                                        static_cast<std::uint64_t>(audit.frontier_records),
                                        static_cast<std::int32_t>(audit.witness_height),
                                        static_cast<std::uint8_t>(audit.witness_kind == "contained_subtree" ? 1 : 0)
                                    };
                                }
                            }
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
        }

        py::list result;
        for (std::size_t p = 0; p < n_p; ++p) {
            result.append(pack_mode2_rows(rows_per_pred[p]));
        }
        return result;
    }

    py::dict batch_query_embedding(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& query_vec,
        std::int64_t tau_int,
        const std::string& mode,
        bool compute_k_geo = false,
        int num_threads = 32
    ) const {
        if (mode != "plain" && mode != "sum") {
            throw std::invalid_argument("mode must be 'plain' or 'sum'");
        }
        const py::buffer_info vinfo = query_vec.request();
        if (vinfo.ndim != 1 || static_cast<std::size_t>(vinfo.shape[0]) != emb_dim_ || emb_dim_ == 0) {
            throw std::invalid_argument("query_vec dimension must match tree embedding dimension > 0");
        }
        const auto* vraw = static_cast<const std::int16_t*>(vinfo.ptr);
        std::vector<std::int16_t> qvec_copy(vraw, vraw + emb_dim_);

        const auto qinfo = validate_queries_2d(queries_2d);
        const std::size_t n_q = static_cast<std::size_t>(qinfo.shape[0]);
        const double* qraw = static_cast<const double*>(qinfo.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        const bool use_sketch = (mode == "sum");
        const std::int16_t* qptr = qvec_copy.data();

        // Fast exact single-pass BFS when use_sketch==true and !compute_k_geo (embeddings have no internal witnesses)
        if (use_sketch && !compute_k_geo) {
            std::vector<BatchMode2Row> rows(n_q);
            const int n_thr = std::max(1, std::min<int>(num_threads, static_cast<int>(n_q)));
            {
                py::gil_scoped_release release;
                std::vector<std::thread> threads;
                threads.reserve(static_cast<std::size_t>(n_thr));
                for (int tid = 0; tid < n_thr; ++tid) {
                    threads.emplace_back([&, tid]() {
                        const std::size_t beg = (n_q * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(n_thr);
                        const std::size_t end = (n_q * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(n_thr);
                        std::vector<std::size_t> curr;
                        std::vector<std::size_t> next;
                        curr.reserve(256);
                        next.reserve(256);
                        for (std::size_t i = beg; i < end; ++i) {
                            const Box3& qb = qboxes[i];
                            if (embedding_upper_bound(root_, qptr) < tau_int) {
                                rows[i] = BatchMode2Row{
                                    0ULL, 0ULL, 1ULL, 0ULL,
                                    static_cast<std::uint64_t>(branching_factor_),
                                    0ULL, 0ULL, 0, 0
                                };
                                continue;
                            }
                            curr.clear();
                            curr.push_back(root_);
                            std::uint64_t visited_nodes = 0;
                            std::uint64_t s_internal = 0;
                            while (!curr.empty() && !nodes_[curr.front()].leaf) {
                                visited_nodes += static_cast<std::uint64_t>(curr.size());
                                next.clear();
                                for (std::size_t nid : curr) {
                                    const Node& node = nodes_[nid];
                                    s_internal += static_cast<std::uint64_t>(node.entries.size());
                                    for (const Entry& entry : node.entries) {
                                        if (!entry.valid || !intersects3(entry.box, qb)) continue;
                                        const std::size_t cid = static_cast<std::size_t>(entry.child);
                                        if (embedding_upper_bound(cid, qptr) >= tau_int) {
                                            next.push_back(cid);
                                        }
                                    }
                                }
                                curr.swap(next);
                            }
                            if (curr.empty()) {
                                rows[i] = BatchMode2Row{
                                    0ULL, 0ULL, visited_nodes, 0ULL, s_internal, 0ULL, 0ULL, 0, 0
                                };
                                continue;
                            }
                            visited_nodes += static_cast<std::uint64_t>(curr.size());
                            const std::uint64_t leaf_nodes = static_cast<std::uint64_t>(curr.size());
                            std::uint64_t leaf_weight = 0;
                            std::uint64_t leaf_total_slots = 0;
                            for (std::size_t nid : curr) {
                                leaf_weight += static_cast<std::uint64_t>(nodes_[nid].weight);
                                leaf_total_slots += static_cast<std::uint64_t>(nodes_[nid].entries.size());
                            }
                            std::uint64_t k_geo_vis = 0;
                            std::uint64_t k_s = 0;
                            std::uint64_t leaf_slot = 0;
                            bool found = false;
                            std::uint64_t first_slot = 0;
                            for (std::size_t nid : curr) {
                                const Node& node = nodes_[nid];
                                for (const Entry& entry : node.entries) {
                                    ++leaf_slot;
                                    if (!entry.valid) continue;
                                    const std::size_t item = static_cast<std::size_t>(entry.item);
                                    const auto& seg = segments_[item];
                                    if (!segment_intersects3(seg.start, seg.end, qb)) continue;
                                    ++k_geo_vis;
                                    const std::int16_t* v = &embeddings_[item * emb_dim_];
                                    std::int64_t dot = 0;
                                    for (std::size_t j = 0; j < emb_dim_; ++j) {
                                        dot += static_cast<std::int64_t>(qptr[j]) * static_cast<std::int64_t>(v[j]);
                                    }
                                    if (dot >= tau_int) {
                                        ++k_s;
                                        if (!found) {
                                            found = true;
                                            first_slot = leaf_slot;
                                        }
                                    }
                                }
                            }
                            if (found) {
                                rows[i] = BatchMode2Row{
                                    0ULL, k_s, visited_nodes, k_geo_vis,
                                    s_internal + first_slot,
                                    leaf_nodes, leaf_weight, 1, 0
                                };
                            } else {
                                rows[i] = BatchMode2Row{
                                    0ULL, 0ULL, visited_nodes, k_geo_vis,
                                    s_internal + leaf_total_slots,
                                    0ULL, 0ULL, 0, 0
                                };
                            }
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
            return pack_mode2_rows(rows);
        }

        auto record_pred = [&](std::size_t item) -> bool {
            const std::int16_t* v = &embeddings_[item * emb_dim_];
            std::int64_t dot = 0;
            for (std::size_t j = 0; j < emb_dim_; ++j) {
                dot += static_cast<std::int64_t>(qptr[j]) * static_cast<std::int64_t>(v[j]);
            }
            return dot >= tau_int;
        };
        auto sketch_disjoint = [&](std::size_t node_id) -> bool {
            return embedding_upper_bound(node_id, qptr) < tau_int;
        };
        auto sketch_proves_exists = [&](std::size_t /*node_id*/) -> bool {
            return false;
        };
        auto sketch_all_match = [&](std::size_t /*node_id*/) -> bool {
            return false;
        };

        return run_batch_mode2(
            qboxes, use_sketch, compute_k_geo, num_threads,
            record_pred, sketch_disjoint, sketch_proves_exists, sketch_all_match
        );
    }

    py::list batch_query_embedding_multi_plain(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& query_vecs_2d,
        const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& taus_1d,
        int num_threads = 32
    ) const {
        if (emb_dim_ == 0) {
            throw std::invalid_argument("tree embedding dimension must be > 0");
        }
        const py::buffer_info vinfo = query_vecs_2d.request();
        const py::buffer_info tinfo = taus_1d.request();
        if (vinfo.ndim != 2 || static_cast<std::size_t>(vinfo.shape[1]) != emb_dim_ ||
            tinfo.ndim != 1 || tinfo.shape[0] != vinfo.shape[0] || vinfo.shape[0] <= 0) {
            throw std::invalid_argument("query_vecs_2d must be (P, emb_dim) and taus_1d must be (P,) with P > 0");
        }
        const std::size_t n_p = static_cast<std::size_t>(vinfo.shape[0]);
        const auto* vraw = static_cast<const std::int16_t*>(vinfo.ptr);
        const auto* traw = static_cast<const std::int64_t*>(tinfo.ptr);
        std::vector<std::int16_t> qvecs_copy(vraw, vraw + n_p * emb_dim_);
        std::vector<std::int64_t> taus_copy(traw, traw + n_p);

        const auto qinfo = validate_queries_2d(queries_2d);
        const std::size_t n_q = static_cast<std::size_t>(qinfo.shape[0]);
        const double* qraw = static_cast<const double*>(qinfo.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        std::vector<std::vector<BatchMode2Row>> rows_per_pred(n_p, std::vector<BatchMode2Row>(n_q));
        const int n_thr = std::max(1, std::min<int>(num_threads, static_cast<int>(n_q)));
        {
            py::gil_scoped_release release;
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(n_thr));
            for (int tid = 0; tid < n_thr; ++tid) {
                threads.emplace_back([&, tid]() {
                    const std::size_t beg = (n_q * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(n_thr);
                    const std::size_t end = (n_q * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(n_thr);
                    std::vector<std::size_t> curr;
                    std::vector<std::size_t> next;
                    curr.reserve(256);
                    next.reserve(256);
                    std::vector<std::uint64_t> ks(n_p);
                    std::vector<std::uint8_t> found(n_p);
                    std::vector<std::uint64_t> first_slot(n_p);

                    for (std::size_t i = beg; i < end; ++i) {
                        const Box3& qb = qboxes[i];
                        curr.clear();
                        curr.push_back(root_);
                        std::uint64_t visited_nodes = 0;
                        std::uint64_t s_internal = 0;

                        while (!curr.empty() && !nodes_[curr.front()].leaf) {
                            visited_nodes += static_cast<std::uint64_t>(curr.size());
                            next.clear();
                            for (std::size_t nid : curr) {
                                const Node& node = nodes_[nid];
                                s_internal += static_cast<std::uint64_t>(node.entries.size());
                                for (const Entry& entry : node.entries) {
                                    if (!entry.valid) continue;
                                    if (entry.child >= 0 && intersects3(entry.box, qb)) {
                                        next.push_back(static_cast<std::size_t>(entry.child));
                                    }
                                }
                            }
                            curr.swap(next);
                        }

                        if (curr.empty()) {
                            for (std::size_t p = 0; p < n_p; ++p) {
                                rows_per_pred[p][i] = BatchMode2Row{
                                    0ULL, 0ULL, visited_nodes, 0ULL, s_internal, 0ULL, 0ULL, 0, 0
                                };
                            }
                            continue;
                        }

                        visited_nodes += static_cast<std::uint64_t>(curr.size());
                        const std::uint64_t leaf_nodes = static_cast<std::uint64_t>(curr.size());
                        std::uint64_t leaf_weight = 0;
                        std::uint64_t leaf_total_slots = 0;
                        for (std::size_t nid : curr) {
                            leaf_weight += static_cast<std::uint64_t>(nodes_[nid].weight);
                            leaf_total_slots += static_cast<std::uint64_t>(nodes_[nid].entries.size());
                        }

                        std::fill(ks.begin(), ks.end(), 0ULL);
                        std::fill(found.begin(), found.end(), 0);
                        std::fill(first_slot.begin(), first_slot.end(), 0ULL);
                        std::uint64_t k_geo = 0;
                        std::uint64_t leaf_slot = 0;

                        for (std::size_t nid : curr) {
                            const Node& node = nodes_[nid];
                            for (const Entry& entry : node.entries) {
                                ++leaf_slot;
                                if (!entry.valid) continue;
                                const std::size_t item = static_cast<std::size_t>(entry.item);
                                const auto& seg = segments_[item];
                                if (!segment_intersects3(seg.start, seg.end, qb)) continue;
                                ++k_geo;
                                const std::int16_t* v = &embeddings_[item * emb_dim_];
                                for (std::size_t p = 0; p < n_p; ++p) {
                                    const std::int16_t* qp = &qvecs_copy[p * emb_dim_];
                                    std::int64_t dot = 0;
                                    for (std::size_t j = 0; j < emb_dim_; ++j) {
                                        dot += static_cast<std::int64_t>(qp[j]) * static_cast<std::int64_t>(v[j]);
                                    }
                                    if (dot >= taus_copy[p]) {
                                        ++ks[p];
                                        if (!found[p]) {
                                            found[p] = 1;
                                            first_slot[p] = leaf_slot;
                                        }
                                    }
                                }
                            }
                        }

                        for (std::size_t p = 0; p < n_p; ++p) {
                            if (found[p]) {
                                rows_per_pred[p][i] = BatchMode2Row{
                                    k_geo, ks[p], visited_nodes, k_geo,
                                    s_internal + first_slot[p],
                                    leaf_nodes, leaf_weight, 1, 0
                                };
                            } else {
                                rows_per_pred[p][i] = BatchMode2Row{
                                    k_geo, 0ULL, visited_nodes, k_geo,
                                    s_internal + leaf_total_slots,
                                    0ULL, 0ULL, 0, 0
                                };
                            }
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
        }

        py::list result;
        for (std::size_t p = 0; p < n_p; ++p) {
            result.append(pack_mode2_rows(rows_per_pred[p]));
        }
        return result;
    }

    py::list batch_query_embedding_multi_sum(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& query_vecs_2d,
        const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& taus_1d,
        int num_threads = 32
    ) const {
        if (emb_dim_ == 0) {
            throw std::invalid_argument("tree embedding dimension must be > 0");
        }
        const py::buffer_info vinfo = query_vecs_2d.request();
        const py::buffer_info tinfo = taus_1d.request();
        if (vinfo.ndim != 2 || static_cast<std::size_t>(vinfo.shape[1]) != emb_dim_ ||
            tinfo.ndim != 1 || tinfo.shape[0] != vinfo.shape[0] || vinfo.shape[0] <= 0 || vinfo.shape[0] > 64) {
            throw std::invalid_argument("query_vecs_2d must be (P, emb_dim) and taus_1d must be (P,) with 1 <= P <= 64");
        }
        const std::size_t n_p = static_cast<std::size_t>(vinfo.shape[0]);
        const auto* vraw = static_cast<const std::int16_t*>(vinfo.ptr);
        const auto* traw = static_cast<const std::int64_t*>(tinfo.ptr);
        std::vector<std::int64_t> taus_copy(traw, traw + n_p);

        // Deduplicate identical query vectors so shared (qvec, multi-sigma) predicates compute dot/ub only once
        std::vector<std::int16_t> uniq_qvecs;
        std::vector<std::uint64_t> u_masks;
        for (std::size_t p = 0; p < n_p; ++p) {
            const std::int16_t* qp = &vraw[p * emb_dim_];
            std::size_t found_u = u_masks.size();
            for (std::size_t u = 0; u < u_masks.size(); ++u) {
                if (std::memcmp(&uniq_qvecs[u * emb_dim_], qp, emb_dim_ * sizeof(std::int16_t)) == 0) {
                    found_u = u;
                    break;
                }
            }
            if (found_u == u_masks.size()) {
                uniq_qvecs.insert(uniq_qvecs.end(), qp, qp + emb_dim_);
                u_masks.push_back(1ULL << p);
            } else {
                u_masks[found_u] |= (1ULL << p);
            }
        }
        const std::size_t n_u = u_masks.size();

        const auto qinfo = validate_queries_2d(queries_2d);
        const std::size_t n_q = static_cast<std::size_t>(qinfo.shape[0]);
        const double* qraw = static_cast<const double*>(qinfo.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        // Precompute root upper bounds once across queries
        std::uint64_t root_mask_const = 0ULL;
        for (std::size_t u = 0; u < n_u; ++u) {
            const std::int64_t ub_root = embedding_upper_bound(root_, &uniq_qvecs[u * emb_dim_]);
            std::uint64_t sub = u_masks[u];
            while (sub) {
                const int p = __builtin_ctzll(sub);
                sub &= sub - 1;
                if (ub_root >= taus_copy[p]) {
                    root_mask_const |= (1ULL << p);
                }
            }
        }
        const std::uint64_t root_pruned_const = ((n_p == 64) ? ~0ULL : ((1ULL << n_p) - 1ULL)) & ~root_mask_const;

        std::vector<std::vector<BatchMode2Row>> rows_per_pred(n_p, std::vector<BatchMode2Row>(n_q));
        const int n_thr = std::max(1, std::min<int>(num_threads, static_cast<int>(n_q)));
        const std::uint64_t b_slots = static_cast<std::uint64_t>(branching_factor_);
        {
            py::gil_scoped_release release;
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(n_thr));
            for (int tid = 0; tid < n_thr; ++tid) {
                threads.emplace_back([&, tid]() {
                    const std::size_t beg = (n_q * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(n_thr);
                    const std::size_t end = (n_q * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(n_thr);
                    std::vector<std::pair<std::size_t, std::uint64_t>> curr;
                    std::vector<std::pair<std::size_t, std::uint64_t>> next;
                    curr.reserve(256);
                    next.reserve(256);

                    std::array<std::uint64_t, 64> visited_nodes{};
                    std::array<std::uint64_t, 64> s_internal{};
                    std::array<std::uint64_t, 64> leaf_nodes{};
                    std::array<std::uint64_t, 64> leaf_weight{};
                    std::array<std::uint64_t, 64> leaf_total_slots{};
                    std::array<std::uint64_t, 64> k_geo_vis{};
                    std::array<std::uint64_t, 64> ks{};
                    std::array<std::uint64_t, 64> first_slot{};
                    std::array<std::uint8_t, 64> found{};

                    for (std::size_t i = beg; i < end; ++i) {
                        const Box3& qb = qboxes[i];
                        {
                            std::uint64_t pr = root_pruned_const;
                            while (pr) {
                                const int p = __builtin_ctzll(pr);
                                pr &= pr - 1;
                                rows_per_pred[p][i] = BatchMode2Row{0ULL, 0ULL, 1ULL, 0ULL, b_slots, 0ULL, 0ULL, 0, 0};
                            }
                        }
                        if (!root_mask_const) continue;

                        {
                            std::uint64_t m = root_mask_const;
                            while (m) {
                                const int p = __builtin_ctzll(m);
                                m &= m - 1;
                                visited_nodes[p] = 0ULL;
                                s_internal[p] = 0ULL;
                                leaf_nodes[p] = 0ULL;
                                leaf_weight[p] = 0ULL;
                                leaf_total_slots[p] = 0ULL;
                                k_geo_vis[p] = 0ULL;
                                ks[p] = 0ULL;
                                first_slot[p] = 0ULL;
                                found[p] = 0;
                            }
                        }

                        curr.clear();
                        curr.emplace_back(root_, root_mask_const);
                        while (!curr.empty() && !nodes_[curr.front().first].leaf) {
                            next.clear();
                            for (const auto& item_nm : curr) {
                                const std::size_t nid = item_nm.first;
                                const std::uint64_t node_mask = item_nm.second;
                                const Node& node = nodes_[nid];
                                const std::uint64_t esize = static_cast<std::uint64_t>(node.entries.size());
                                {
                                    std::uint64_t m = node_mask;
                                    while (m) {
                                        const int p = __builtin_ctzll(m);
                                        m &= m - 1;
                                        ++visited_nodes[p];
                                        s_internal[p] += esize;
                                    }
                                }
                                for (const Entry& entry : node.entries) {
                                    if (!entry.valid || !intersects3(entry.box, qb)) continue;
                                    const std::size_t cid = static_cast<std::size_t>(entry.child);
                                    std::uint64_t child_mask = 0ULL;
                                    for (std::size_t u = 0; u < n_u; ++u) {
                                        std::uint64_t sub = u_masks[u] & node_mask;
                                        if (!sub) continue;
                                        const std::int64_t ub = embedding_upper_bound(cid, &uniq_qvecs[u * emb_dim_]);
                                        while (sub) {
                                            const int p = __builtin_ctzll(sub);
                                            sub &= sub - 1;
                                            if (ub >= taus_copy[p]) {
                                                child_mask |= (1ULL << p);
                                            }
                                        }
                                    }
                                    if (child_mask) {
                                        next.emplace_back(cid, child_mask);
                                    }
                                }
                            }
                            curr.swap(next);
                        }

                        if (!curr.empty()) {
                            for (const auto& item_nm : curr) {
                                const std::size_t nid = item_nm.first;
                                const std::uint64_t leaf_mask = item_nm.second;
                                const Node& node = nodes_[nid];
                                const std::uint64_t esize = static_cast<std::uint64_t>(node.entries.size());
                                std::array<std::uint64_t, 64> base_slots{};
                                {
                                    std::uint64_t m = leaf_mask;
                                    while (m) {
                                        const int p = __builtin_ctzll(m);
                                        m &= m - 1;
                                        base_slots[p] = leaf_total_slots[p];
                                        ++visited_nodes[p];
                                        ++leaf_nodes[p];
                                        leaf_weight[p] += static_cast<std::uint64_t>(node.weight);
                                        leaf_total_slots[p] += esize;
                                    }
                                }
                                for (std::size_t e_idx = 0; e_idx < node.entries.size(); ++e_idx) {
                                    const Entry& entry = node.entries[e_idx];
                                    if (!entry.valid) continue;
                                    const std::size_t rec_id = static_cast<std::size_t>(entry.item);
                                    const auto& seg = segments_[rec_id];
                                    if (!segment_intersects3(seg.start, seg.end, qb)) continue;
                                    {
                                        std::uint64_t m = leaf_mask;
                                        while (m) {
                                            const int p = __builtin_ctzll(m);
                                            m &= m - 1;
                                            ++k_geo_vis[p];
                                        }
                                    }
                                    const std::int16_t* v = &embeddings_[rec_id * emb_dim_];
                                    for (std::size_t u = 0; u < n_u; ++u) {
                                        std::uint64_t sub = u_masks[u] & leaf_mask;
                                        if (!sub) continue;
                                        const std::int16_t* qp = &uniq_qvecs[u * emb_dim_];
                                        std::int64_t dot = 0;
                                        for (std::size_t j = 0; j < emb_dim_; ++j) {
                                            dot += static_cast<std::int64_t>(qp[j]) * static_cast<std::int64_t>(v[j]);
                                        }
                                        while (sub) {
                                            const int p = __builtin_ctzll(sub);
                                            sub &= sub - 1;
                                            if (dot >= taus_copy[p]) {
                                                ++ks[p];
                                                if (!found[p]) {
                                                    found[p] = 1;
                                                    first_slot[p] = base_slots[p] + static_cast<std::uint64_t>(e_idx) + 1ULL;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        std::uint64_t m = root_mask_const;
                        while (m) {
                            const int p = __builtin_ctzll(m);
                            m &= m - 1;
                            if (found[p]) {
                                rows_per_pred[p][i] = BatchMode2Row{
                                    0ULL, ks[p], visited_nodes[p], k_geo_vis[p],
                                    s_internal[p] + first_slot[p],
                                    leaf_nodes[p], leaf_weight[p], 1, 0
                                };
                            } else {
                                rows_per_pred[p][i] = BatchMode2Row{
                                    0ULL, 0ULL, visited_nodes[p], k_geo_vis[p],
                                    s_internal[p] + leaf_total_slots[p],
                                    0ULL, 0ULL, 0, 0
                                };
                            }
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
        }

        py::list result;
        for (std::size_t p = 0; p < n_p; ++p) {
            result.append(pack_mode2_rows(rows_per_pred[p]));
        }
        return result;
    }

    double leaf_top_category_purity(
        const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& top_cats_1d
    ) const {
        const py::buffer_info info = top_cats_1d.request();
        if (info.ndim != 1 || static_cast<std::size_t>(info.shape[0]) != segments_.size()) {
            throw std::invalid_argument("top_cats_1d must have shape (N,) matching tree size");
        }
        const auto* tc_ptr = static_cast<const std::int32_t*>(info.ptr);
        double purity_sum = 0.0;
        std::size_t leaf_count = 0;
        std::vector<std::int32_t> local_cats;
        local_cats.reserve(static_cast<std::size_t>(branching_factor_));
        for (const Node& node : nodes_) {
            if (!node.leaf) continue;
            local_cats.clear();
            for (const Entry& entry : node.entries) {
                if (entry.valid && entry.item >= 0) {
                    local_cats.push_back(tc_ptr[static_cast<std::size_t>(entry.item)]);
                }
            }
            if (local_cats.empty()) continue;
            std::sort(local_cats.begin(), local_cats.end());
            std::size_t max_freq = 1;
            std::size_t cur_freq = 1;
            for (std::size_t k = 1; k < local_cats.size(); ++k) {
                if (local_cats[k] == local_cats[k - 1]) {
                    ++cur_freq;
                    if (cur_freq > max_freq) max_freq = cur_freq;
                } else {
                    cur_freq = 1;
                }
            }
            purity_sum += static_cast<double>(max_freq) / static_cast<double>(local_cats.size());
            ++leaf_count;
        }
        return leaf_count > 0 ? (purity_sum / static_cast<double>(leaf_count)) : 0.0;
    }

    py::dict batch_query_hybrid(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& raw_intervals,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& query_vec,
        std::int64_t tau_int,
        const std::string& mode,
        bool compute_k_geo = false,
        int num_threads = 32
    ) const {
        if (mode != "plain" && mode != "sum") {
            throw std::invalid_argument("mode must be 'plain' or 'sum'");
        }
        const py::buffer_info vinfo = query_vec.request();
        if (vinfo.ndim != 1 || static_cast<std::size_t>(vinfo.shape[0]) != emb_dim_ || emb_dim_ == 0) {
            throw std::invalid_argument("query_vec dimension must match tree embedding dimension > 0");
        }
        const auto* vraw = static_cast<const std::int16_t*>(vinfo.ptr);
        std::vector<std::int16_t> qvec_copy(vraw, vraw + emb_dim_);

        const auto qinfo = validate_queries_2d(queries_2d);
        const std::size_t n_q = static_cast<std::size_t>(qinfo.shape[0]);
        const double* qraw = static_cast<const double*>(qinfo.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        const bool use_sketch = (mode == "sum");
        const auto merged_ivs = merge_closed_intervals(raw_intervals);
        const std::vector<std::uint64_t> qmask = build_category_mask(merged_ivs);
        const std::int16_t* qptr = qvec_copy.data();

        auto record_pred = [&](std::size_t item) -> bool {
            if (!cat_in_intervals_or_mask(segments_[item].category, merged_ivs, qmask)) return false;
            const std::int16_t* v = &embeddings_[item * emb_dim_];
            std::int64_t dot = 0;
            for (std::size_t j = 0; j < emb_dim_; ++j) {
                dot += static_cast<std::int64_t>(qptr[j]) * static_cast<std::int64_t>(v[j]);
            }
            return dot >= tau_int;
        };
        auto sketch_disjoint = [&](std::size_t node_id) -> bool {
            if (!node_mask_intersects(node_id, qmask)) return true;
            return embedding_upper_bound(node_id, qptr) < tau_int;
        };
        auto sketch_proves_exists = [&](std::size_t /*node_id*/) -> bool {
            return false;
        };
        auto sketch_all_match = [&](std::size_t /*node_id*/) -> bool {
            return false;
        };

        return run_batch_mode2(
            qboxes, use_sketch, compute_k_geo, num_threads,
            record_pred, sketch_disjoint, sketch_proves_exists, sketch_all_match
        );
    }

    std::size_t size() const { return segments_.size(); }
    std::size_t node_count() const { return nodes_.size(); }
    int height() const { return nodes_.at(root_).height; }
    int branching_factor() const { return branching_factor_; }
    const std::string& tree_type() const { return tree_type_; }

private:
    struct Entry {
        Box3 box{};
        std::ptrdiff_t child{-1};
        std::ptrdiff_t item{-1};
        bool valid{false};
    };

    struct Node {
        std::vector<Entry> entries;
        Box3 box{};
        std::size_t weight{};
        std::size_t subtree_nodes{1};
        int height{1};
        bool leaf{false};
    };

    struct AuditFrontier {
        std::uint64_t scan_slots{};
        std::size_t frontier_nodes{};
        std::size_t frontier_records{};
        int witness_height{};
        int witness_depth{-1};
        std::string witness_kind{"none"};
        std::vector<std::size_t> witness_frontier;
        std::vector<std::size_t> claimed_internal_witnesses;
    };

    std::vector<Segment3> segments_;
    std::vector<std::int16_t> embeddings_;
    std::size_t emb_dim_{0};
    std::int32_t max_category_{0};
    std::size_t cat_words_count_{1};
    bool all_cats_nonneg_{true};

    int branching_factor_;
    TreeKind kind_;
    std::string tree_type_;
    std::vector<Node> nodes_;
    std::size_t root_{};
    std::vector<std::pair<std::size_t, std::size_t>> level_ranges_;
    std::vector<std::uint32_t> subtree_leaves_;

    std::vector<std::uint64_t> node_cat_bits_;
    std::vector<std::int16_t> node_emb_min_;
    std::vector<std::int16_t> node_emb_max_;

    static Box3 make_query(
        double xmin, double xmax, double ymin, double ymax, double tmin, double tmax
    ) {
        if (xmin > xmax || ymin > ymax || tmin > tmax) {
            throw std::invalid_argument("query lower bounds must not exceed upper bounds");
        }
        return Box3{{xmin, ymin, tmin}, {xmax, ymax, tmax}};
    }

    void read_inputs(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& starts,
        const py::array_t<double, py::array::c_style | py::array::forcecast>& ends,
        const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& trajectories,
        const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& categories,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& quant_embeddings
    ) {
        const py::buffer_info start_info = starts.request();
        const py::buffer_info end_info = ends.request();
        const py::buffer_info traj_info = trajectories.request();
        const py::buffer_info cat_info = categories.request();
        const py::buffer_info emb_info = quant_embeddings.request();

        if (start_info.ndim != 2 || start_info.shape[1] != 3 ||
            end_info.ndim != 2 || end_info.shape[1] != 3 ||
            traj_info.ndim != 1 || cat_info.ndim != 1 ||
            start_info.shape[0] == 0 ||
            end_info.shape[0] != start_info.shape[0] ||
            traj_info.shape[0] != start_info.shape[0] ||
            cat_info.shape[0] != start_info.shape[0]) {
            throw std::invalid_argument("starts/ends must be (N,3), trajectories/categories must be (N,), N>0");
        }
        const py::ssize_t n = start_info.shape[0];
        const auto* start_values = static_cast<const double*>(start_info.ptr);
        const auto* end_values = static_cast<const double*>(end_info.ptr);
        const auto* traj_values = static_cast<const std::int64_t*>(traj_info.ptr);
        const auto* cat_values = static_cast<const std::int32_t*>(cat_info.ptr);

        segments_.reserve(static_cast<std::size_t>(n));
        max_category_ = 0;
        all_cats_nonneg_ = true;
        for (py::ssize_t row = 0; row < n; ++row) {
            Segment3 segment;
            for (int axis = 0; axis < 3; ++axis) {
                segment.start[axis] = start_values[row * 3 + axis];
                segment.end[axis] = end_values[row * 3 + axis];
                if (!std::isfinite(segment.start[axis]) || !std::isfinite(segment.end[axis])) {
                    throw std::invalid_argument("segment coordinates must be finite");
                }
                segment.box.lower[axis] = std::min(segment.start[axis], segment.end[axis]);
                segment.box.upper[axis] = std::max(segment.start[axis], segment.end[axis]);
            }
            segment.trajectory = traj_values[row];
            segment.category = cat_values[row];
            if (segment.category < 0) {
                all_cats_nonneg_ = false;
            } else if (segment.category > max_category_) {
                max_category_ = segment.category;
            }
            segments_.push_back(segment);
        }
        cat_words_count_ = static_cast<std::size_t>(max_category_ / 64 + 1);

        if (emb_info.ndim == 2 && emb_info.shape[0] == n && emb_info.shape[1] > 0) {
            emb_dim_ = static_cast<std::size_t>(emb_info.shape[1]);
            const auto* emb_ptr = static_cast<const std::int16_t*>(emb_info.ptr);
            embeddings_.assign(emb_ptr, emb_ptr + static_cast<std::size_t>(n) * emb_dim_);
        } else {
            emb_dim_ = 0;
        }
    }

    // Identical 3D tree construction as trajectory_trees_3d.cpp
    std::vector<std::vector<std::size_t>> spatial_groups(
        std::vector<std::size_t> ids,
        const std::vector<Vec3>& centers
    ) const {
        if (ids.size() <= static_cast<std::size_t>(branching_factor_)) {
            return {std::move(ids)};
        }
        const std::size_t capacity = static_cast<std::size_t>(branching_factor_);
        const std::size_t group_count = (ids.size() + capacity - 1) / capacity;
        const std::size_t x_slices = std::max<std::size_t>(1, static_cast<std::size_t>(
            std::ceil(std::cbrt(static_cast<double>(group_count)))
        ));
        std::stable_sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) {
            return centers[a][0] < centers[b][0];
        });
        const std::size_t x_size = (ids.size() + x_slices - 1) / x_slices;
        std::vector<std::vector<std::size_t>> groups;
        for (std::size_t x = 0; x < ids.size(); x += x_size) {
            const std::size_t x_end = std::min(x + x_size, ids.size());
            std::vector<std::size_t> slice(ids.begin() + x, ids.begin() + x_end);
            const std::size_t slice_groups = (slice.size() + capacity - 1) / capacity;
            const std::size_t y_slices = std::max<std::size_t>(1, static_cast<std::size_t>(
                std::ceil(std::sqrt(static_cast<double>(slice_groups)))
            ));
            std::stable_sort(slice.begin(), slice.end(), [&](std::size_t a, std::size_t b) {
                return centers[a][1] < centers[b][1];
            });
            const std::size_t y_size = (slice.size() + y_slices - 1) / y_slices;
            for (std::size_t y = 0; y < slice.size(); y += y_size) {
                const std::size_t y_end = std::min(y + y_size, slice.size());
                std::vector<std::size_t> slab(slice.begin() + y, slice.begin() + y_end);
                std::stable_sort(slab.begin(), slab.end(), [&](std::size_t a, std::size_t b) {
                    return centers[a][2] < centers[b][2];
                });
                for (std::size_t start = 0; start < slab.size(); start += capacity) {
                    const std::size_t end = std::min(start + capacity, slab.size());
                    groups.emplace_back(slab.begin() + start, slab.begin() + end);
                }
            }
        }
        return groups;
    }

    void kd_order(
        std::vector<std::size_t>& ids,
        std::size_t begin,
        std::size_t end,
        const std::vector<Vec3>& centers
    ) const {
        if (end - begin <= static_cast<std::size_t>(branching_factor_)) {
            return;
        }
        Vec3 low = centers[ids[begin]];
        Vec3 high = low;
        for (std::size_t i = begin + 1; i < end; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                low[axis] = std::min(low[axis], centers[ids[i]][axis]);
                high[axis] = std::max(high[axis], centers[ids[i]][axis]);
            }
        }
        int axis = 0;
        if (high[1] - low[1] > high[axis] - low[axis]) axis = 1;
        if (high[2] - low[2] > high[axis] - low[axis]) axis = 2;
        const std::size_t middle = begin + (end - begin) / 2;
        std::nth_element(
            ids.begin() + begin, ids.begin() + middle, ids.begin() + end,
            [&](std::size_t a, std::size_t b) { return centers[a][axis] < centers[b][axis]; }
        );
        kd_order(ids, begin, middle, centers);
        kd_order(ids, middle, end, centers);
    }

    std::size_t append_leaf(const std::vector<std::size_t>& item_ids) {
        Node node;
        node.entries.resize(static_cast<std::size_t>(branching_factor_));
        node.leaf = true;
        node.weight = item_ids.size();
        node.subtree_nodes = 1;
        node.box = segments_[item_ids.front()].box;
        for (std::size_t i = 0; i < item_ids.size(); ++i) {
            const std::size_t item = item_ids[i];
            node.entries[i] = Entry{
                segments_[item].box, -1, static_cast<std::ptrdiff_t>(item), true
            };
            node.box = union_boxes3(node.box, segments_[item].box);
        }
        nodes_.push_back(std::move(node));
        return nodes_.size() - 1;
    }

    std::size_t append_parent(const std::vector<std::size_t>& children) {
        Node node;
        node.entries.resize(static_cast<std::size_t>(branching_factor_));
        node.box = nodes_[children.front()].box;
        node.height = nodes_[children.front()].height + 1;
        node.subtree_nodes = 1;
        for (std::size_t i = 0; i < children.size(); ++i) {
            const std::size_t child = children[i];
            node.entries[i] = Entry{
                nodes_[child].box, static_cast<std::ptrdiff_t>(child), -1, true
            };
            node.box = union_boxes3(node.box, nodes_[child].box);
            node.weight += nodes_[child].weight;
            node.subtree_nodes += nodes_[child].subtree_nodes;
        }
        nodes_.push_back(std::move(node));
        return nodes_.size() - 1;
    }

    std::vector<std::vector<std::size_t>> group_nodes(
        const std::vector<std::size_t>& level
    ) const {
        std::vector<Vec3> centers(nodes_.size());
        for (std::size_t id : level) centers[id] = center3(nodes_[id].box);
        if (kind_ == TreeKind::KDTree) {
            std::vector<std::size_t> order = level;
            kd_order(order, 0, order.size(), centers);
            std::vector<std::vector<std::size_t>> groups;
            const std::size_t capacity = static_cast<std::size_t>(branching_factor_);
            for (std::size_t i = 0; i < order.size(); i += capacity) {
                groups.emplace_back(order.begin() + i, order.begin() + std::min(i + capacity, order.size()));
            }
            return groups;
        }
        return spatial_groups(level, centers);
    }

    void build() {
        std::vector<std::size_t> ids(segments_.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<std::vector<std::size_t>> leaf_groups;
        if (kind_ == TreeKind::TBTree) {
            std::stable_sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) {
                return segments_[a].trajectory < segments_[b].trajectory;
            });
            std::size_t start = 0;
            while (start < ids.size()) {
                std::size_t end = start + 1;
                while (end < ids.size() &&
                       segments_[ids[end]].trajectory == segments_[ids[start]].trajectory) {
                    ++end;
                }
                for (std::size_t i = start; i < end; i += branching_factor_) {
                    leaf_groups.emplace_back(
                        ids.begin() + i,
                        ids.begin() + std::min(i + static_cast<std::size_t>(branching_factor_), end)
                    );
                }
                start = end;
            }
        } else {
            std::vector<Vec3> centers(segments_.size());
            for (std::size_t i = 0; i < segments_.size(); ++i) centers[i] = center3(segments_[i].box);
            if (kind_ == TreeKind::KDTree) {
                kd_order(ids, 0, ids.size(), centers);
                for (std::size_t i = 0; i < ids.size(); i += branching_factor_) {
                    leaf_groups.emplace_back(
                        ids.begin() + i,
                        ids.begin() + std::min(i + static_cast<std::size_t>(branching_factor_), ids.size())
                    );
                }
            } else {
                leaf_groups = spatial_groups(std::move(ids), centers);
            }
        }
        level_ranges_.clear();
        std::vector<std::size_t> level;
        level.reserve(leaf_groups.size());
        const std::size_t leaf_beg = nodes_.size();
        for (const auto& group : leaf_groups) level.push_back(append_leaf(group));
        level_ranges_.emplace_back(leaf_beg, nodes_.size());
        while (level.size() > 1) {
            std::vector<std::size_t> next;
            next.reserve((level.size() + static_cast<std::size_t>(branching_factor_) - 1) / static_cast<std::size_t>(branching_factor_));
            const std::size_t par_beg = nodes_.size();
            for (const auto& group : group_nodes(level)) next.push_back(append_parent(group));
            level_ranges_.emplace_back(par_beg, nodes_.size());
            level = std::move(next);
        }
        root_ = level.front();

        subtree_leaves_.assign(nodes_.size(), 0U);
        for (std::size_t nid = 0; nid < nodes_.size(); ++nid) {
            const Node& nd = nodes_[nid];
            if (nd.leaf) {
                subtree_leaves_[nid] = 1U;
            } else {
                std::uint32_t sl = 0U;
                for (const Entry& e : nd.entries) {
                    if (e.valid && e.child >= 0) {
                        sl += subtree_leaves_[static_cast<std::size_t>(e.child)];
                    }
                }
                subtree_leaves_[nid] = sl;
            }
        }
    }

    void build_sketches() {
        const std::size_t num_nodes = nodes_.size();
        node_cat_bits_.assign(num_nodes * cat_words_count_, 0ULL);
        if (emb_dim_ > 0) {
            node_emb_min_.assign(num_nodes * emb_dim_, std::numeric_limits<std::int16_t>::max());
            node_emb_max_.assign(num_nodes * emb_dim_, std::numeric_limits<std::int16_t>::min());
        }
        // Nodes are appended bottom-up (leaves first, parents after children)
        for (std::size_t nid = 0; nid < num_nodes; ++nid) {
            const Node& node = nodes_[nid];
            std::uint64_t* bits = &node_cat_bits_[nid * cat_words_count_];
            for (const Entry& entry : node.entries) {
                if (!entry.valid) continue;
                if (entry.child >= 0) {
                    const std::size_t cid = static_cast<std::size_t>(entry.child);
                    const std::uint64_t* cbits = &node_cat_bits_[cid * cat_words_count_];
                    for (std::size_t w = 0; w < cat_words_count_; ++w) {
                        bits[w] |= cbits[w];
                    }
                    if (emb_dim_ > 0) {
                        std::int16_t* nmin = &node_emb_min_[nid * emb_dim_];
                        std::int16_t* nmax = &node_emb_max_[nid * emb_dim_];
                        const std::int16_t* cmin = &node_emb_min_[cid * emb_dim_];
                        const std::int16_t* cmax = &node_emb_max_[cid * emb_dim_];
                        for (std::size_t j = 0; j < emb_dim_; ++j) {
                            if (cmin[j] < nmin[j]) nmin[j] = cmin[j];
                            if (cmax[j] > nmax[j]) nmax[j] = cmax[j];
                        }
                    }
                } else {
                    const std::size_t item = static_cast<std::size_t>(entry.item);
                    const std::int32_t cat = segments_[item].category;
                    if (cat >= 0) {
                        const std::size_t u = static_cast<std::size_t>(cat);
                        bits[u >> 6] |= (1ULL << (u & 63U));
                    }
                    if (emb_dim_ > 0) {
                        std::int16_t* nmin = &node_emb_min_[nid * emb_dim_];
                        std::int16_t* nmax = &node_emb_max_[nid * emb_dim_];
                        const std::int16_t* v = &embeddings_[item * emb_dim_];
                        for (std::size_t j = 0; j < emb_dim_; ++j) {
                            if (v[j] < nmin[j]) nmin[j] = v[j];
                            if (v[j] > nmax[j]) nmax[j] = v[j];
                        }
                    }
                }
            }
        }
    }

    std::vector<std::uint64_t> build_category_mask(
        const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs
    ) const {
        std::vector<std::uint64_t> mask(cat_words_count_, 0ULL);
        for (const auto& iv : merged_ivs) {
            const std::int32_t lo = std::max<std::int32_t>(0, iv.first);
            const std::int32_t hi = std::min<std::int32_t>(max_category_, iv.second);
            for (std::int32_t c = lo; c <= hi; ++c) {
                const std::size_t u = static_cast<std::size_t>(c);
                mask[u >> 6] |= (1ULL << (u & 63U));
            }
        }
        return mask;
    }

    bool node_mask_intersects(std::size_t nid, const std::vector<std::uint64_t>& qmask) const {
        const std::uint64_t* bits = &node_cat_bits_[nid * cat_words_count_];
        for (std::size_t w = 0; w < cat_words_count_; ++w) {
            if ((bits[w] & qmask[w]) != 0ULL) return true;
        }
        return false;
    }

    bool node_mask_subset_of(std::size_t nid, const std::vector<std::uint64_t>& qmask) const {
        const std::uint64_t* bits = &node_cat_bits_[nid * cat_words_count_];
        bool any = false;
        for (std::size_t w = 0; w < cat_words_count_; ++w) {
            if (bits[w] != 0ULL) any = true;
            if ((bits[w] & ~qmask[w]) != 0ULL) return false;
        }
        return any;
    }

    bool cat_in_intervals_or_mask(
        std::int32_t cat,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs,
        const std::vector<std::uint64_t>& qmask
    ) const {
        if (cat >= 0 && cat <= max_category_) {
            const std::size_t u = static_cast<std::size_t>(cat);
            return ((qmask[u >> 6] >> (u & 63U)) & 1ULL) != 0ULL;
        }
        return cat_in_intervals(cat, merged_ivs);
    }

    std::int64_t embedding_upper_bound(std::size_t node_id, const std::int16_t* qptr) const {
        const std::int16_t* nmin = &node_emb_min_[node_id * emb_dim_];
        const std::int16_t* nmax = &node_emb_max_[node_id * emb_dim_];
        std::int64_t ub = 0;
        for (std::size_t j = 0; j < emb_dim_; ++j) {
            const std::int64_t q = static_cast<std::int64_t>(qptr[j]);
            const std::int64_t p1 = q * static_cast<std::int64_t>(nmin[j]);
            const std::int64_t p2 = q * static_cast<std::int64_t>(nmax[j]);
            ub += std::max(p1, p2);
        }
        return ub;
    }

    // Pure spatial helpers (identical to trajectory_trees_3d.cpp, with exact O(1) contains3 shortcut)
    std::uint64_t classical_count_geo(
        std::size_t node_id,
        const Box3& query,
        std::uint64_t& io_count
    ) const {
        ++io_count;
        const Node& node = nodes_[node_id];
        std::uint64_t count = 0;
        for (const Entry& entry : node.entries) {
            if (!entry.valid || !intersects3(entry.box, query)) continue;
            if (entry.child >= 0) {
                const std::size_t cid = static_cast<std::size_t>(entry.child);
                if (contains3(query, entry.box)) {
                    io_count += static_cast<std::uint64_t>(nodes_[cid].subtree_nodes);
                    count += static_cast<std::uint64_t>(nodes_[cid].weight);
                    continue;
                }
                count += classical_count_geo(cid, query, io_count);
            } else {
                const auto& seg = segments_[static_cast<std::size_t>(entry.item)];
                if (segment_intersects3(seg.start, seg.end, query)) {
                    ++count;
                }
            }
        }
        return count;
    }

    void collect_ids_geo(
        std::size_t node_id,
        const Box3& query,
        std::vector<std::size_t>& result
    ) const {
        const Node& node = nodes_[node_id];
        for (const Entry& entry : node.entries) {
            if (!entry.valid || !intersects3(entry.box, query)) continue;
            if (entry.child >= 0) {
                collect_ids_geo(static_cast<std::size_t>(entry.child), query, result);
            } else {
                const auto& seg = segments_[static_cast<std::size_t>(entry.item)];
                if (segment_intersects3(seg.start, seg.end, query)) {
                    result.push_back(static_cast<std::size_t>(entry.item));
                }
            }
        }
    }

    void collect_subtree_ids(
        std::size_t node_id,
        std::vector<std::size_t>& result
    ) const {
        for (const Entry& entry : nodes_[node_id].entries) {
            if (!entry.valid) continue;
            if (entry.child >= 0) {
                collect_subtree_ids(static_cast<std::size_t>(entry.child), result);
            } else {
                result.push_back(static_cast<std::size_t>(entry.item));
            }
        }
    }

    void audit_frontier_geo_iter(
        const Box3& query,
        std::vector<std::size_t>& curr,
        std::vector<std::size_t>& next,
        bool verify_coverage,
        AuditFrontier& audit
    ) const {
        curr.clear();
        curr.push_back(root_);
        int depth = 0;
        while (!curr.empty()) {
            const int height = nodes_[curr.front()].height;
            std::size_t weight = 0;
            for (std::size_t node_id : curr) weight += nodes_[node_id].weight;
            next.clear();
            for (std::size_t node_id : curr) {
                const Node& node = nodes_[node_id];
                for (const Entry& entry : node.entries) {
                    ++audit.scan_slots;
                    if (!entry.valid) continue;
                    bool witness = false;
                    if (entry.child >= 0) {
                        witness = contains3(query, entry.box);
                        if (!witness && intersects3(entry.box, query)) {
                            next.push_back(static_cast<std::size_t>(entry.child));
                        }
                    } else {
                        const auto& seg = segments_[static_cast<std::size_t>(entry.item)];
                        witness = segment_intersects3(seg.start, seg.end, query);
                    }
                    if (witness) {
                        audit.frontier_nodes = curr.size();
                        audit.frontier_records = weight;
                        audit.witness_height = height;
                        audit.witness_depth = depth;
                        audit.witness_kind = entry.child >= 0 ? "contained_subtree" : "leaf_segment";
                        if (verify_coverage) audit.witness_frontier = curr;
                        return;
                    }
                }
            }
            curr.swap(next);
            ++depth;
        }
    }

    void audit_frontier_geo(
        const Box3& query,
        const std::vector<std::size_t>& candidates,
        int /*depth*/,
        bool verify_coverage,
        AuditFrontier& audit
    ) const {
        std::vector<std::size_t> curr = candidates;
        std::vector<std::size_t> next;
        curr.reserve(256);
        next.reserve(256);
        // Delegate from candidate start
        if (curr.size() == 1 && curr[0] == root_) {
            audit_frontier_geo_iter(query, curr, next, verify_coverage, audit);
            return;
        }
        int d = 0;
        while (!curr.empty()) {
            const int height = nodes_[curr.front()].height;
            std::size_t weight = 0;
            for (std::size_t node_id : curr) weight += nodes_[node_id].weight;
            next.clear();
            for (std::size_t node_id : curr) {
                const Node& node = nodes_[node_id];
                for (const Entry& entry : node.entries) {
                    ++audit.scan_slots;
                    if (!entry.valid) continue;
                    bool witness = false;
                    if (entry.child >= 0) {
                        witness = contains3(query, entry.box);
                        if (!witness && intersects3(entry.box, query)) {
                            next.push_back(static_cast<std::size_t>(entry.child));
                        }
                    } else {
                        const auto& seg = segments_[static_cast<std::size_t>(entry.item)];
                        witness = segment_intersects3(seg.start, seg.end, query);
                    }
                    if (witness) {
                        audit.frontier_nodes = curr.size();
                        audit.frontier_records = weight;
                        audit.witness_height = height;
                        audit.witness_depth = d;
                        audit.witness_kind = entry.child >= 0 ? "contained_subtree" : "leaf_segment";
                        if (verify_coverage) audit.witness_frontier = curr;
                        return;
                    }
                }
            }
            curr.swap(next);
            ++d;
        }
    }

    // Mode II Classical & Quantum traversal
    template <typename RecordPred, typename SketchDisjoint, typename SketchAllMatch>
    void classical_traverse_mode2_contained(
        std::size_t node_id,
        bool use_sketch,
        RecordPred&& record_pred,
        SketchDisjoint&& sketch_disjoint,
        SketchAllMatch&& sketch_all_match,
        std::uint64_t& io_count,
        std::uint64_t& sem_tests,
        std::uint64_t& k_geo,
        std::uint64_t& k_S
    ) const {
        ++io_count;
        const Node& node = nodes_[node_id];
        for (const Entry& entry : node.entries) {
            if (!entry.valid) continue;
            if (entry.child >= 0) {
                const std::size_t cid = static_cast<std::size_t>(entry.child);
                if (use_sketch && sketch_disjoint(cid)) {
                    continue;
                }
                if (sketch_all_match(cid)) {
                    io_count += static_cast<std::uint64_t>(nodes_[cid].subtree_nodes);
                    const std::uint64_t wt = static_cast<std::uint64_t>(nodes_[cid].weight);
                    k_geo += wt;
                    sem_tests += wt;
                    k_S += wt;
                    continue;
                }
                classical_traverse_mode2_contained(
                    cid, use_sketch, record_pred, sketch_disjoint, sketch_all_match,
                    io_count, sem_tests, k_geo, k_S
                );
            } else {
                const std::size_t item = static_cast<std::size_t>(entry.item);
                ++k_geo;
                ++sem_tests;
                if (record_pred(item)) {
                    ++k_S;
                }
            }
        }
    }

    template <typename RecordPred, typename SketchDisjoint, typename SketchAllMatch>
    void classical_traverse_mode2(
        std::size_t node_id,
        const Box3& query,
        bool use_sketch,
        RecordPred&& record_pred,
        SketchDisjoint&& sketch_disjoint,
        SketchAllMatch&& sketch_all_match,
        std::uint64_t& io_count,
        std::uint64_t& sem_tests,
        std::uint64_t& k_geo,
        std::uint64_t& k_S,
        std::vector<std::size_t>* matching_ids
    ) const {
        ++io_count;
        const Node& node = nodes_[node_id];
        for (const Entry& entry : node.entries) {
            if (!entry.valid || !intersects3(entry.box, query)) continue;
            if (entry.child >= 0) {
                const std::size_t cid = static_cast<std::size_t>(entry.child);
                if (use_sketch && sketch_disjoint(cid)) {
                    continue;
                }
                if (matching_ids == nullptr && contains3(query, entry.box)) {
                    if (sketch_all_match(cid)) {
                        io_count += static_cast<std::uint64_t>(nodes_[cid].subtree_nodes);
                        const std::uint64_t wt = static_cast<std::uint64_t>(nodes_[cid].weight);
                        k_geo += wt;
                        sem_tests += wt;
                        k_S += wt;
                        continue;
                    }
                    classical_traverse_mode2_contained(
                        cid, use_sketch, record_pred, sketch_disjoint, sketch_all_match,
                        io_count, sem_tests, k_geo, k_S
                    );
                    continue;
                }
                classical_traverse_mode2(
                    cid, query, use_sketch, record_pred, sketch_disjoint, sketch_all_match,
                    io_count, sem_tests, k_geo, k_S, matching_ids
                );
            } else {
                const std::size_t item = static_cast<std::size_t>(entry.item);
                const auto& seg = segments_[item];
                if (segment_intersects3(seg.start, seg.end, query)) {
                    ++k_geo;
                    ++sem_tests;
                    if (record_pred(item)) {
                        ++k_S;
                        if (matching_ids != nullptr) {
                            matching_ids->push_back(item);
                        }
                    }
                }
            }
        }
    }

    template <typename RecordPred, typename SketchDisjoint, typename SketchExists>
    void quantum_bfs_mode2_iter(
        const Box3& query,
        std::vector<std::size_t>& curr,
        std::vector<std::size_t>& next,
        bool use_sketch,
        RecordPred&& record_pred,
        SketchDisjoint&& sketch_disjoint,
        SketchExists&& sketch_proves_exists,
        bool verify,
        AuditFrontier& audit
    ) const {
        curr.clear();
        curr.push_back(root_);
        int depth = 0;
        while (!curr.empty()) {
            const int height = nodes_[curr.front()].height;
            std::size_t weight = 0;
            for (std::size_t node_id : curr) weight += nodes_[node_id].weight;
            next.clear();

            for (std::size_t node_id : curr) {
                const Node& node = nodes_[node_id];
                for (const Entry& entry : node.entries) {
                    ++audit.scan_slots;
                    if (!entry.valid) continue;
                    bool witness = false;
                    if (entry.child >= 0) {
                        const std::size_t cid = static_cast<std::size_t>(entry.child);
                        if (use_sketch && sketch_disjoint(cid)) {
                            continue;
                        }
                        if (use_sketch && contains3(query, entry.box) && sketch_proves_exists(cid)) {
                            witness = true;
                            if (verify) {
                                audit.claimed_internal_witnesses.push_back(cid);
                            }
                        }
                        if (!witness && intersects3(entry.box, query)) {
                            next.push_back(cid);
                        }
                    } else {
                        const std::size_t item = static_cast<std::size_t>(entry.item);
                        const auto& seg = segments_[item];
                        if (segment_intersects3(seg.start, seg.end, query) && record_pred(item)) {
                            witness = true;
                        }
                    }
                    if (witness) {
                        audit.frontier_nodes = curr.size();
                        audit.frontier_records = weight;
                        audit.witness_height = height;
                        audit.witness_depth = depth;
                        audit.witness_kind = entry.child >= 0 ? "contained_subtree" : "leaf_segment";
                        if (verify) {
                            audit.witness_frontier = curr;
                        }
                        return;
                    }
                }
            }
            curr.swap(next);
            ++depth;
        }
    }

    template <typename RecordPred, typename SketchDisjoint, typename SketchExists, typename SketchAllMatch>
    py::dict execute_mode2_query(
        const Box3& query_box,
        bool use_sketch,
        RecordPred&& record_pred,
        SketchDisjoint&& sketch_disjoint,
        SketchExists&& sketch_proves_exists,
        SketchAllMatch&& sketch_all_match,
        bool verify
    ) const {
        std::uint64_t classical_io = 0;
        std::uint64_t sem_tests = 0;
        std::uint64_t k_geo_visited = 0;
        std::uint64_t k_S = 0;
        std::vector<std::size_t> answers;
        std::vector<std::size_t>* ans_ptr = verify ? &answers : nullptr;

        if (use_sketch && sketch_disjoint(root_)) {
            classical_io = 1;
        } else {
            classical_traverse_mode2(
                root_, query_box, use_sketch, record_pred, sketch_disjoint, sketch_all_match,
                classical_io, sem_tests, k_geo_visited, k_S, ans_ptr
            );
        }

        // Exact k_geo (pure spatial count)
        std::uint64_t geo_io_dummy = 0;
        const std::uint64_t k_geo = classical_count_geo(root_, query_box, geo_io_dummy);

        AuditFrontier audit;
        if (use_sketch && sketch_disjoint(root_)) {
            audit.scan_slots = static_cast<std::uint64_t>(branching_factor_);
        } else {
            std::vector<std::size_t> bfs_curr, bfs_next;
            quantum_bfs_mode2_iter(
                query_box, bfs_curr, bfs_next, use_sketch,
                record_pred, sketch_disjoint, sketch_proves_exists, verify, audit
            );
        }

        py::object brute_matches_kS = py::none();
        py::object candidate_covers_answers = py::none();
        py::object witness_subtrees_valid = py::none();

        if (verify) {
            std::vector<std::size_t> brute_ans;
            for (std::size_t i = 0; i < segments_.size(); ++i) {
                if (segment_intersects3(segments_[i].start, segments_[i].end, query_box) && record_pred(i)) {
                    brute_ans.push_back(i);
                }
            }
            std::sort(answers.begin(), answers.end());
            brute_matches_kS = py::bool_(answers == brute_ans && brute_ans.size() == k_S);

            if (k_S > 0) {
                std::vector<std::size_t> candidates;
                candidates.reserve(audit.frontier_records);
                for (std::size_t nid : audit.witness_frontier) {
                    collect_subtree_ids(nid, candidates);
                }
                std::sort(candidates.begin(), candidates.end());
                candidate_covers_answers = py::bool_(std::includes(
                    candidates.begin(), candidates.end(), brute_ans.begin(), brute_ans.end()
                ));
            } else {
                candidate_covers_answers = py::bool_(audit.frontier_records == 0);
            }

            bool all_witnesses_ok = true;
            for (std::size_t wnid : audit.claimed_internal_witnesses) {
                std::vector<std::size_t> sub_items;
                collect_subtree_ids(wnid, sub_items);
                bool found_one = false;
                for (std::size_t item : sub_items) {
                    if (segment_intersects3(segments_[item].start, segments_[item].end, query_box) && record_pred(item)) {
                        found_one = true;
                        break;
                    }
                }
                if (!found_one) {
                    all_witnesses_ok = false;
                    break;
                }
            }
            witness_subtrees_valid = py::bool_(all_witnesses_ok);
        }

        return py::dict(
            "k_geo"_a = k_geo,
            "k_S"_a = k_S,
            "classical_io"_a = classical_io,
            "classical_semantic_tests"_a = sem_tests,
            "scan_slots"_a = audit.scan_slots,
            "frontier_nodes"_a = audit.frontier_nodes,
            "w"_a = audit.frontier_records,
            "h"_a = audit.witness_height,
            "witness_depth"_a = audit.witness_depth,
            "witness_kind"_a = audit.witness_kind,
            "internal_witness"_a = (audit.witness_kind == "contained_subtree"),
            "brute_matches_kS"_a = brute_matches_kS,
            "candidate_covers_answers"_a = candidate_covers_answers,
            "witness_subtrees_valid"_a = witness_subtrees_valid
        );
    }

    static py::buffer_info validate_queries_2d(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d
    ) {
        py::buffer_info info = queries_2d.request();
        if (info.ndim != 2 || info.shape[1] != 6 || info.shape[0] <= 0) {
            throw std::invalid_argument("queries_2d must have shape (M, 6) with M > 0");
        }
        return info;
    }

    static py::dict pack_no_sem_rows(const std::vector<BatchNoSemRow>& rows) {
        const py::ssize_t n = static_cast<py::ssize_t>(rows.size());
        py::array_t<std::uint64_t> a_rc(n), a_cio(n), a_ss(n), a_fn(n), a_fr(n);
        py::array_t<std::int32_t> a_wh(n);
        py::array_t<std::uint8_t> a_iw(n);
        auto* p_rc = a_rc.mutable_data();
        auto* p_cio = a_cio.mutable_data();
        auto* p_ss = a_ss.mutable_data();
        auto* p_fn = a_fn.mutable_data();
        auto* p_fr = a_fr.mutable_data();
        auto* p_wh = a_wh.mutable_data();
        auto* p_iw = a_iw.mutable_data();
        for (py::ssize_t i = 0; i < n; ++i) {
            const auto& r = rows[static_cast<std::size_t>(i)];
            p_rc[i] = r.result_count;
            p_cio[i] = r.classical_io;
            p_ss[i] = r.scan_slots;
            p_fn[i] = r.frontier_nodes;
            p_fr[i] = r.frontier_records;
            p_wh[i] = r.witness_height;
            p_iw[i] = r.internal_witness;
        }
        return py::dict(
            "result_count"_a = a_rc,
            "classical_io"_a = a_cio,
            "scan_slots"_a = a_ss,
            "frontier_nodes"_a = a_fn,
            "frontier_records"_a = a_fr,
            "witness_height"_a = a_wh,
            "internal_witness"_a = a_iw
        );
    }

    static py::dict pack_mode2_rows(const std::vector<BatchMode2Row>& rows) {
        const py::ssize_t n = static_cast<py::ssize_t>(rows.size());
        py::array_t<std::uint64_t> a_kg(n), a_ks(n), a_cio(n), a_st(n), a_ss(n), a_fn(n), a_w(n);
        py::array_t<std::int32_t> a_h(n);
        py::array_t<std::uint8_t> a_iw(n);
        auto* p_kg = a_kg.mutable_data();
        auto* p_ks = a_ks.mutable_data();
        auto* p_cio = a_cio.mutable_data();
        auto* p_st = a_st.mutable_data();
        auto* p_ss = a_ss.mutable_data();
        auto* p_fn = a_fn.mutable_data();
        auto* p_w = a_w.mutable_data();
        auto* p_h = a_h.mutable_data();
        auto* p_iw = a_iw.mutable_data();
        for (py::ssize_t i = 0; i < n; ++i) {
            const auto& r = rows[static_cast<std::size_t>(i)];
            p_kg[i] = r.k_geo;
            p_ks[i] = r.k_S;
            p_cio[i] = r.classical_io;
            p_st[i] = r.sem_tests;
            p_ss[i] = r.scan_slots;
            p_fn[i] = r.frontier_nodes;
            p_w[i] = r.w;
            p_h[i] = r.h;
            p_iw[i] = r.internal_witness;
        }
        return py::dict(
            "k_geo"_a = a_kg,
            "k_S"_a = a_ks,
            "classical_io"_a = a_cio,
            "classical_semantic_tests"_a = a_st,
            "scan_slots"_a = a_ss,
            "frontier_nodes"_a = a_fn,
            "w"_a = a_w,
            "h"_a = a_h,
            "internal_witness"_a = a_iw
        );
    }

    template <typename RecordPred, typename SketchDisjoint, typename SketchExists, typename SketchAllMatch>
    py::dict run_batch_mode2(
        const std::vector<Box3>& qboxes,
        bool use_sketch,
        bool compute_k_geo,
        int num_threads,
        RecordPred&& record_pred,
        SketchDisjoint&& sketch_disjoint,
        SketchExists&& sketch_proves_exists,
        SketchAllMatch&& sketch_all_match
    ) const {
        const std::size_t n_q = qboxes.size();
        std::vector<BatchMode2Row> rows(n_q);
        const int n_thr = std::max(1, std::min<int>(num_threads, static_cast<int>(n_q)));
        {
            py::gil_scoped_release release;
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(n_thr));
            for (int tid = 0; tid < n_thr; ++tid) {
                threads.emplace_back([&, tid]() {
                    const std::size_t beg = (n_q * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(n_thr);
                    const std::size_t end = (n_q * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(n_thr);
                    std::vector<std::size_t> bfs_curr;
                    std::vector<std::size_t> bfs_next;
                    bfs_curr.reserve(256);
                    bfs_next.reserve(256);
                    for (std::size_t i = beg; i < end; ++i) {
                        const Box3& qb = qboxes[i];
                        std::uint64_t cio = 0, st = 0, k_geo_vis = 0, k_s = 0;
                        if (use_sketch && sketch_disjoint(root_)) {
                            cio = 1;
                        } else {
                            classical_traverse_mode2(
                                root_, qb, use_sketch, record_pred, sketch_disjoint, sketch_all_match,
                                cio, st, k_geo_vis, k_s, nullptr
                            );
                        }
                        std::uint64_t k_geo = 0;
                        if (compute_k_geo) {
                            std::uint64_t dummy_io = 0;
                            k_geo = classical_count_geo(root_, qb, dummy_io);
                        }
                        AuditFrontier audit;
                        if (use_sketch && sketch_disjoint(root_)) {
                            audit.scan_slots = static_cast<std::uint64_t>(branching_factor_);
                        } else {
                            quantum_bfs_mode2_iter(
                                qb, bfs_curr, bfs_next, use_sketch,
                                record_pred, sketch_disjoint, sketch_proves_exists, false, audit
                            );
                        }
                        rows[i] = BatchMode2Row{
                            k_geo, k_s, cio, st, audit.scan_slots,
                            static_cast<std::uint64_t>(audit.frontier_nodes),
                            static_cast<std::uint64_t>(audit.frontier_records),
                            static_cast<std::int32_t>(audit.witness_height),
                            static_cast<std::uint8_t>(audit.witness_kind == "contained_subtree" ? 1 : 0)
                        };
                    }
                });
            }
            for (auto& th : threads) th.join();
        }
        return pack_mode2_rows(rows);
    }
};

// ============================================================================
// 2. 4D Spatio-Temporal-Category Tree (Mode I: W-full / C-4D)
// ============================================================================
class SemanticTrajectoryTree4D {
public:
    SemanticTrajectoryTree4D(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& starts,
        const py::array_t<double, py::array::c_style | py::array::forcecast>& ends,
        const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& trajectories,
        const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& categories,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& quant_embeddings,
        int branching_factor,
        const std::string& tree_type
    ) : branching_factor_(branching_factor), kind_(parse_kind(tree_type)), tree_type_(tree_type) {
        if (branching_factor_ < 2 || (branching_factor_ & (branching_factor_ - 1)) != 0) {
            throw std::invalid_argument("branching_factor must be a power of two and at least 2");
        }
        read_inputs(starts, ends, trajectories, categories, quant_embeddings);
        build();
        if (emb_dim_ > 0) {
            build_embedding_sketches();
        }
    }

    // Test (e): Verify 4D tree contains every record 0..N-1 exactly once
    bool verify_contains_all_records_once() const {
        std::vector<std::size_t> all_ids;
        all_ids.reserve(segments_.size());
        collect_subtree_ids(root_, all_ids);
        if (all_ids.size() != segments_.size()) return false;
        std::sort(all_ids.begin(), all_ids.end());
        for (std::size_t i = 0; i < segments_.size(); ++i) {
            if (all_ids[i] != i) return false;
        }
        return true;
    }

    py::dict query_category_4d(
        double xmin, double xmax,
        double ymin, double ymax,
        double tmin, double tmax,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& raw_intervals,
        bool verify = false
    ) const {
        const Box3 query_box = make_query(xmin, xmax, ymin, ymax, tmin, tmax);
        const auto merged_ivs = merge_closed_intervals(raw_intervals);

        std::uint64_t classical_io = 0;
        std::uint64_t sem_tests = 0;
        std::uint64_t k_S = 0;
        std::vector<std::size_t> answers;
        std::vector<std::size_t>* ans_ptr = verify ? &answers : nullptr;

        if (!merged_ivs.empty()) {
            classical_traverse_4d(root_, query_box, merged_ivs, classical_io, sem_tests, k_S, ans_ptr);
        } else {
            classical_io = 1;
        }

        AuditFrontier audit;
        if (!merged_ivs.empty()) {
            std::vector<std::size_t> bfs_curr, bfs_next;
            quantum_bfs_4d_iter(query_box, merged_ivs, bfs_curr, bfs_next, verify, audit);
        } else {
            audit.scan_slots = static_cast<std::uint64_t>(branching_factor_);
        }

        py::object brute_matches_kS = py::none();
        py::object candidate_covers_answers = py::none();
        py::object witness_subtrees_valid = py::none();

        if (verify) {
            std::vector<std::size_t> brute_ans;
            for (std::size_t i = 0; i < segments_.size(); ++i) {
                if (segment_intersects3(segments_[i].start3, segments_[i].end3, query_box) &&
                    cat_in_intervals(segments_[i].category, merged_ivs)) {
                    brute_ans.push_back(i);
                }
            }
            std::sort(answers.begin(), answers.end());
            brute_matches_kS = py::bool_(answers == brute_ans && brute_ans.size() == k_S);

            if (k_S > 0) {
                std::vector<std::size_t> candidates;
                candidates.reserve(audit.frontier_records);
                for (std::size_t nid : audit.witness_frontier) {
                    collect_subtree_ids(nid, candidates);
                }
                std::sort(candidates.begin(), candidates.end());
                candidate_covers_answers = py::bool_(std::includes(
                    candidates.begin(), candidates.end(), brute_ans.begin(), brute_ans.end()
                ));
            } else {
                candidate_covers_answers = py::bool_(audit.frontier_records == 0);
            }

            bool all_witnesses_ok = true;
            for (std::size_t wnid : audit.claimed_internal_witnesses) {
                std::vector<std::size_t> sub_items;
                collect_subtree_ids(wnid, sub_items);
                bool found_one = false;
                for (std::size_t item : sub_items) {
                    if (segment_intersects3(segments_[item].start3, segments_[item].end3, query_box) &&
                        cat_in_intervals(segments_[item].category, merged_ivs)) {
                        found_one = true;
                        break;
                    }
                }
                if (!found_one) {
                    all_witnesses_ok = false;
                    break;
                }
            }
            witness_subtrees_valid = py::bool_(all_witnesses_ok);
        }

        return py::dict(
            "k_S"_a = k_S,
            "classical_io"_a = classical_io,
            "classical_semantic_tests"_a = sem_tests,
            "scan_slots"_a = audit.scan_slots,
            "frontier_nodes"_a = audit.frontier_nodes,
            "w"_a = audit.frontier_records,
            "h"_a = audit.witness_height,
            "witness_depth"_a = audit.witness_depth,
            "witness_kind"_a = audit.witness_kind,
            "internal_witness"_a = (audit.witness_kind == "contained_subtree"),
            "brute_matches_kS"_a = brute_matches_kS,
            "candidate_covers_answers"_a = candidate_covers_answers,
            "witness_subtrees_valid"_a = witness_subtrees_valid
        );
    }

    // Hybrid Mode I (category in 4D) + Mode II (embedding sketch)
    py::dict query_hybrid_4d(
        double xmin, double xmax,
        double ymin, double ymax,
        double tmin, double tmax,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& raw_intervals,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& query_vec,
        std::int64_t tau_int,
        bool verify = false
    ) const {
        const py::buffer_info qinfo = query_vec.request();
        if (qinfo.ndim != 1 || static_cast<std::size_t>(qinfo.shape[0]) != emb_dim_ || emb_dim_ == 0) {
            throw std::invalid_argument("query_vec dimension must match tree embedding dimension > 0");
        }
        const auto* qptr = static_cast<const std::int16_t*>(qinfo.ptr);
        const Box3 query_box = make_query(xmin, xmax, ymin, ymax, tmin, tmax);
        const auto merged_ivs = merge_closed_intervals(raw_intervals);

        std::uint64_t classical_io = 0;
        std::uint64_t sem_tests = 0;
        std::uint64_t k_S = 0;
        std::vector<std::size_t> answers;
        std::vector<std::size_t>* ans_ptr = verify ? &answers : nullptr;

        if (!merged_ivs.empty() && embedding_upper_bound(root_, qptr) >= tau_int) {
            classical_traverse_hybrid_4d(root_, query_box, merged_ivs, qptr, tau_int, classical_io, sem_tests, k_S, ans_ptr);
        } else {
            classical_io = 1;
        }

        AuditFrontier audit;
        if (!merged_ivs.empty() && embedding_upper_bound(root_, qptr) >= tau_int) {
            quantum_bfs_hybrid_4d(query_box, merged_ivs, qptr, tau_int, std::vector<std::size_t>{root_}, 0, verify, audit);
        } else {
            audit.scan_slots = static_cast<std::uint64_t>(branching_factor_);
        }

        py::object brute_matches_kS = py::none();
        py::object candidate_covers_answers = py::none();

        if (verify) {
            std::vector<std::size_t> brute_ans;
            for (std::size_t i = 0; i < segments_.size(); ++i) {
                if (segment_intersects3(segments_[i].start3, segments_[i].end3, query_box) &&
                    cat_in_intervals(segments_[i].category, merged_ivs) &&
                    record_emb_matches(i, qptr, tau_int)) {
                    brute_ans.push_back(i);
                }
            }
            std::sort(answers.begin(), answers.end());
            brute_matches_kS = py::bool_(answers == brute_ans && brute_ans.size() == k_S);

            if (k_S > 0) {
                std::vector<std::size_t> candidates;
                candidates.reserve(audit.frontier_records);
                for (std::size_t nid : audit.witness_frontier) {
                    collect_subtree_ids(nid, candidates);
                }
                std::sort(candidates.begin(), candidates.end());
                candidate_covers_answers = py::bool_(std::includes(
                    candidates.begin(), candidates.end(), brute_ans.begin(), brute_ans.end()
                ));
            } else {
                candidate_covers_answers = py::bool_(audit.frontier_records == 0);
            }
        }

        return py::dict(
            "k_S"_a = k_S,
            "classical_io"_a = classical_io,
            "classical_semantic_tests"_a = sem_tests,
            "scan_slots"_a = audit.scan_slots,
            "frontier_nodes"_a = audit.frontier_nodes,
            "w"_a = audit.frontier_records,
            "h"_a = audit.witness_height,
            "witness_depth"_a = audit.witness_depth,
            "witness_kind"_a = audit.witness_kind,
            "internal_witness"_a = (audit.witness_kind == "contained_subtree"),
            "brute_matches_kS"_a = brute_matches_kS,
            "candidate_covers_answers"_a = candidate_covers_answers
        );
    }

    py::dict batch_query_category_4d(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& raw_intervals,
        int num_threads = 32
    ) const {
        const py::buffer_info info = queries_2d.request();
        if (info.ndim != 2 || info.shape[1] != 6 || info.shape[0] <= 0) {
            throw std::invalid_argument("queries_2d must have shape (M, 6) with M > 0");
        }
        const std::size_t n_q = static_cast<std::size_t>(info.shape[0]);
        const double* qraw = static_cast<const double*>(info.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }
        const auto merged_ivs = merge_closed_intervals(raw_intervals);

        std::vector<Batch4DRow> rows(n_q);
        const int n_thr = std::max(1, std::min<int>(num_threads, static_cast<int>(n_q)));
        {
            py::gil_scoped_release release;
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(n_thr));
            for (int tid = 0; tid < n_thr; ++tid) {
                threads.emplace_back([&, tid]() {
                    const std::size_t beg = (n_q * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(n_thr);
                    const std::size_t end = (n_q * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(n_thr);
                    std::vector<std::size_t> bfs_curr;
                    std::vector<std::size_t> bfs_next;
                    bfs_curr.reserve(256);
                    bfs_next.reserve(256);
                    for (std::size_t i = beg; i < end; ++i) {
                        const Box3& qb = qboxes[i];
                        std::uint64_t cio = 0, st = 0, ks = 0;
                        if (!merged_ivs.empty()) {
                            classical_traverse_4d(root_, qb, merged_ivs, cio, st, ks, nullptr);
                        } else {
                            cio = 1;
                        }
                        AuditFrontier audit;
                        if (!merged_ivs.empty()) {
                            quantum_bfs_4d_iter(qb, merged_ivs, bfs_curr, bfs_next, false, audit);
                        } else {
                            audit.scan_slots = static_cast<std::uint64_t>(branching_factor_);
                        }
                        rows[i] = Batch4DRow{
                            ks, cio, st, audit.scan_slots,
                            static_cast<std::uint64_t>(audit.frontier_nodes),
                            static_cast<std::uint64_t>(audit.frontier_records),
                            static_cast<std::int32_t>(audit.witness_height),
                            static_cast<std::uint8_t>(audit.witness_kind == "contained_subtree" ? 1 : 0)
                        };
                    }
                });
            }
            for (auto& th : threads) th.join();
        }
        return pack_4d_rows(rows);
    }

    py::list batch_query_category_multi_4d(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>>& list_of_raw_intervals,
        int num_threads = 32
    ) const {
        const py::buffer_info info = queries_2d.request();
        if (info.ndim != 2 || info.shape[1] != 6 || info.shape[0] <= 0) {
            throw std::invalid_argument("queries_2d must have shape (M, 6) with M > 0");
        }
        const std::size_t n_q = static_cast<std::size_t>(info.shape[0]);
        const double* qraw = static_cast<const double*>(info.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }

        const std::size_t n_p = list_of_raw_intervals.size();
        if (n_p == 0) {
            return py::list();
        }
        const std::size_t num_nodes = nodes_.size();
        if (num_nodes >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
            segments_.size() >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::overflow_error("tree size exceeds uint32 DP limit");
        }

        std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> merged_list(n_p);
        for (std::size_t p = 0; p < n_p; ++p) {
            merged_list[p] = merge_closed_intervals(list_of_raw_intervals[p]);
        }

        std::vector<std::vector<Batch4DRow>> rows_per_pred(n_p, std::vector<Batch4DRow>(n_q));
        const int n_thr = std::max(1, std::min<int>(num_threads, 256));
        const int q_thr = std::max(1, std::min<int>(n_thr, static_cast<int>(n_q)));
        const std::uint64_t b_slots = static_cast<std::uint64_t>(branching_factor_);
        const bool use_lut = (all_cats_nonneg_ && max_category_ < 65536);

        constexpr std::size_t MAX_DP_BYTES = 16ULL << 30;
        const std::size_t chunk_cap = std::max<std::size_t>(
            1ULL, std::min<std::size_t>(64ULL, MAX_DP_BYTES / std::max<std::size_t>(1ULL, num_nodes * 3ULL * sizeof(std::uint32_t)))
        );

        for (std::size_t p0 = 0; p0 < n_p; p0 += chunk_cap) {
            const std::size_t m = std::min(chunk_cap, n_p - p0);
            const std::uint64_t chunk_all_mask = (m == 64) ? ~0ULL : ((1ULL << m) - 1ULL);
            std::uint64_t nonempty_mask = 0ULL;
            for (std::size_t j = 0; j < m; ++j) {
                if (!merged_list[p0 + j].empty()) {
                    nonempty_mask |= (1ULL << j);
                }
            }
            const std::uint64_t empty_mask = chunk_all_mask & ~nonempty_mask;

            std::vector<std::uint64_t> cat_lut;
            if (use_lut) {
                cat_lut.assign(static_cast<std::size_t>(max_category_) + 1ULL, 0ULL);
                for (std::size_t j = 0; j < m; ++j) {
                    const std::uint64_t bit = (1ULL << j);
                    for (const auto& iv : merged_list[p0 + j]) {
                        const std::int32_t lo = std::max<std::int32_t>(0, iv.first);
                        const std::int32_t hi = std::min<std::int32_t>(max_category_, iv.second);
                        for (std::int32_t c = lo; c <= hi; ++c) {
                            cat_lut[static_cast<std::size_t>(c)] |= bit;
                        }
                    }
                }
            }
            auto pred_chunk_mask = [&](std::int32_t cat) -> std::uint64_t {
                if (use_lut) {
                    return cat_lut[static_cast<std::size_t>(cat)];
                }
                std::uint64_t cm = 0ULL;
                for (std::size_t j = 0; j < m; ++j) {
                    if (cat_in_intervals(cat, merged_list[p0 + j])) {
                        cm |= (1ULL << j);
                    }
                }
                return cm;
            };

            std::vector<std::uint32_t> dp_io(num_nodes * m, 0U);
            std::vector<std::uint32_t> dp_st(num_nodes * m, 0U);
            std::vector<std::uint32_t> dp_kS(num_nodes * m, 0U);

            if (nonempty_mask) {
                for (const auto& lr : level_ranges_) {
                    const std::size_t l_beg = lr.first;
                    const std::size_t l_end = lr.second;
                    const std::size_t l_cnt = l_end - l_beg;
                    const int l_thr = (l_cnt < 1024ULL) ? 1 : std::min<int>(n_thr, static_cast<int>(l_cnt));
                    auto run_range = [&](std::size_t rb, std::size_t re) {
                        for (std::size_t nid = rb; nid < re; ++nid) {
                            const Node4& nd = nodes_[nid];
                            std::uint32_t* o_io = &dp_io[nid * m];
                            std::uint32_t* o_st = &dp_st[nid * m];
                            std::uint32_t* o_ks = &dp_kS[nid * m];
                            const double c_lo = nd.box4.lower[3];
                            const double c_hi = nd.box4.upper[3];
                            std::uint64_t mixed_mask = 0ULL;
                            std::uint64_t ne = nonempty_mask;
                            while (ne) {
                                const int j = __builtin_ctzll(ne);
                                ne &= ne - 1;
                                const auto& ivs = merged_list[p0 + static_cast<std::size_t>(j)];
                                if (!range_intersects_intervals(c_lo, c_hi, ivs)) continue;
                                if (range_contained_in_intervals(c_lo, c_hi, ivs)) {
                                    o_io[j] = static_cast<std::uint32_t>(nd.subtree_nodes);
                                    o_st[j] = static_cast<std::uint32_t>(nd.weight);
                                    o_ks[j] = static_cast<std::uint32_t>(nd.weight);
                                } else {
                                    mixed_mask |= (1ULL << j);
                                }
                            }
                            if (!mixed_mask) continue;
                            if (nd.leaf) {
                                std::uint64_t mm = mixed_mask;
                                while (mm) {
                                    const int j = __builtin_ctzll(mm);
                                    mm &= mm - 1;
                                    o_io[j] = 1U;
                                }
                                for (const Entry4& e : nd.entries) {
                                    if (!e.valid) continue;
                                    std::uint64_t hm = pred_chunk_mask(segments_[static_cast<std::size_t>(e.item)].category) & mixed_mask;
                                    while (hm) {
                                        const int j = __builtin_ctzll(hm);
                                        hm &= hm - 1;
                                        ++o_st[j];
                                        ++o_ks[j];
                                    }
                                }
                            } else {
                                std::uint64_t mm = mixed_mask;
                                while (mm) {
                                    const int j = __builtin_ctzll(mm);
                                    mm &= mm - 1;
                                    o_io[j] = 1U;
                                }
                                for (const Entry4& e : nd.entries) {
                                    if (!e.valid || e.child < 0) continue;
                                    const std::size_t cid = static_cast<std::size_t>(e.child);
                                    const std::uint32_t* c_io = &dp_io[cid * m];
                                    const std::uint32_t* c_st = &dp_st[cid * m];
                                    const std::uint32_t* c_ks = &dp_kS[cid * m];
                                    mm = mixed_mask;
                                    while (mm) {
                                        const int j = __builtin_ctzll(mm);
                                        mm &= mm - 1;
                                        o_io[j] += c_io[j];
                                        o_st[j] += c_st[j];
                                        o_ks[j] += c_ks[j];
                                    }
                                }
                            }
                        }
                    };
                    if (l_thr == 1) {
                        run_range(l_beg, l_end);
                    } else {
                        py::gil_scoped_release release;
                        std::vector<std::thread> threads;
                        threads.reserve(static_cast<std::size_t>(l_thr));
                        for (int tid = 0; tid < l_thr; ++tid) {
                            const std::size_t rb = l_beg + (l_cnt * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(l_thr);
                            const std::size_t re = l_beg + (l_cnt * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(l_thr);
                            threads.emplace_back(run_range, rb, re);
                        }
                        for (auto& th : threads) th.join();
                    }
                }
            }

            {
                py::gil_scoped_release release;
                std::atomic<std::size_t> next_q{0};
                std::vector<std::thread> threads;
                threads.reserve(static_cast<std::size_t>(q_thr));
                for (int tid = 0; tid < q_thr; ++tid) {
                    threads.emplace_back([&]() {
                        std::vector<std::size_t> bfs_curr;
                        std::vector<std::size_t> bfs_next;
                        bfs_curr.reserve(256);
                        bfs_next.reserve(256);
                        std::array<std::uint64_t, 64> cio{};
                        std::array<std::uint64_t, 64> st{};
                        std::array<std::uint64_t, 64> ks{};

                        for (;;) {
                            const std::size_t i0 = next_q.fetch_add(static_cast<std::size_t>(16), std::memory_order_relaxed);
                            if (i0 >= n_q) break;
                            const std::size_t i1 = std::min<std::size_t>(i0 + static_cast<std::size_t>(16), n_q);
                            for (std::size_t i = i0; i < i1; ++i) {
                                const Box3& qb = qboxes[i];
                                {
                                    std::uint64_t em = empty_mask;
                                    while (em) {
                                        const int j = __builtin_ctzll(em);
                                        em &= em - 1;
                                        rows_per_pred[p0 + static_cast<std::size_t>(j)][i] = Batch4DRow{
                                            0ULL, 1ULL, 0ULL, b_slots, 0ULL, 0ULL, 0, 0
                                        };
                                    }
                                }
                                if (!nonempty_mask) continue;

                                {
                                    std::uint64_t nem = nonempty_mask;
                                    while (nem) {
                                        const int j = __builtin_ctzll(nem);
                                        nem &= nem - 1;
                                        cio[j] = 0ULL;
                                        st[j] = 0ULL;
                                        ks[j] = 0ULL;
                                    }
                                }

                                auto dfs_4d = [&](auto& self, std::size_t nid, std::uint64_t active_mask) -> void {
                                    {
                                        std::uint64_t a = active_mask;
                                        while (a) {
                                            const int j = __builtin_ctzll(a);
                                            a &= a - 1;
                                            ++cio[j];
                                        }
                                    }
                                    const Node4& node = nodes_[nid];
                                    for (const Entry4& entry : node.entries) {
                                        if (!entry.valid || !intersects3(entry.box3, qb)) continue;
                                        if (entry.child >= 0) {
                                            const std::size_t cid = static_cast<std::size_t>(entry.child);
                                            const std::uint32_t* c_io = &dp_io[cid * m];
                                            std::uint64_t child_mask = 0ULL;
                                            std::uint64_t a = active_mask;
                                            while (a) {
                                                const int j = __builtin_ctzll(a);
                                                a &= a - 1;
                                                if (c_io[j] != 0U) child_mask |= (1ULL << j);
                                            }
                                            if (!child_mask) continue;
                                            if (contains3(qb, entry.box3)) {
                                                const std::uint32_t* c_st = &dp_st[cid * m];
                                                const std::uint32_t* c_ks = &dp_kS[cid * m];
                                                while (child_mask) {
                                                    const int j = __builtin_ctzll(child_mask);
                                                    child_mask &= child_mask - 1;
                                                    cio[j] += static_cast<std::uint64_t>(c_io[j]);
                                                    st[j] += static_cast<std::uint64_t>(c_st[j]);
                                                    ks[j] += static_cast<std::uint64_t>(c_ks[j]);
                                                }
                                                continue;
                                            }
                                            self(self, cid, child_mask);
                                        } else {
                                            const std::size_t item = static_cast<std::size_t>(entry.item);
                                            const auto& seg = segments_[item];
                                            std::uint64_t hit_mask = pred_chunk_mask(seg.category) & active_mask;
                                            if (hit_mask && segment_intersects3(seg.start3, seg.end3, qb)) {
                                                while (hit_mask) {
                                                    const int j = __builtin_ctzll(hit_mask);
                                                    hit_mask &= hit_mask - 1;
                                                    ++st[j];
                                                    ++ks[j];
                                                }
                                            }
                                        }
                                    }
                                };

                                dfs_4d(dfs_4d, root_, nonempty_mask);

                                std::uint64_t nem = nonempty_mask;
                                while (nem) {
                                    const int j = __builtin_ctzll(nem);
                                    nem &= nem - 1;
                                    AuditFrontier audit;
                                    quantum_bfs_4d_iter(qb, merged_list[p0 + static_cast<std::size_t>(j)], bfs_curr, bfs_next, false, audit);
                                    rows_per_pred[p0 + static_cast<std::size_t>(j)][i] = Batch4DRow{
                                        ks[j], cio[j], st[j], audit.scan_slots,
                                        static_cast<std::uint64_t>(audit.frontier_nodes),
                                        static_cast<std::uint64_t>(audit.frontier_records),
                                        static_cast<std::int32_t>(audit.witness_height),
                                        static_cast<std::uint8_t>(audit.witness_kind == "contained_subtree" ? 1 : 0)
                                    };
                                }
                            }
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
        }

        py::list result;
        for (std::size_t p = 0; p < n_p; ++p) {
            result.append(pack_4d_rows(rows_per_pred[p]));
        }
        return result;
    }

    py::dict batch_query_hybrid_4d(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& queries_2d,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& raw_intervals,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& query_vec,
        std::int64_t tau_int,
        int num_threads = 32
    ) const {
        const py::buffer_info vinfo = query_vec.request();
        if (vinfo.ndim != 1 || static_cast<std::size_t>(vinfo.shape[0]) != emb_dim_ || emb_dim_ == 0) {
            throw std::invalid_argument("query_vec dimension must match tree embedding dimension > 0");
        }
        const auto* vraw = static_cast<const std::int16_t*>(vinfo.ptr);
        std::vector<std::int16_t> qvec_copy(vraw, vraw + emb_dim_);
        const std::int16_t* qptr = qvec_copy.data();

        const py::buffer_info info = queries_2d.request();
        if (info.ndim != 2 || info.shape[1] != 6 || info.shape[0] <= 0) {
            throw std::invalid_argument("queries_2d must have shape (M, 6) with M > 0");
        }
        const std::size_t n_q = static_cast<std::size_t>(info.shape[0]);
        const double* qraw = static_cast<const double*>(info.ptr);
        std::vector<Box3> qboxes(n_q);
        for (std::size_t i = 0; i < n_q; ++i) {
            qboxes[i] = make_query(qraw[i * 6 + 0], qraw[i * 6 + 1], qraw[i * 6 + 2], qraw[i * 6 + 3], qraw[i * 6 + 4], qraw[i * 6 + 5]);
        }
        const auto merged_ivs = merge_closed_intervals(raw_intervals);
        const bool root_possible = (!merged_ivs.empty() && embedding_upper_bound(root_, qptr) >= tau_int);

        struct RowH4D {
            std::uint64_t k_S, cio, st, ss, fn, w;
            std::int32_t h;
            std::uint8_t iw;
        };
        std::vector<RowH4D> rows(n_q);
        const int n_thr = std::max(1, std::min<int>(num_threads, static_cast<int>(n_q)));
        {
            py::gil_scoped_release release;
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(n_thr));
            for (int tid = 0; tid < n_thr; ++tid) {
                threads.emplace_back([&, tid]() {
                    const std::size_t beg = (n_q * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(n_thr);
                    const std::size_t end = (n_q * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(n_thr);
                    for (std::size_t i = beg; i < end; ++i) {
                        const Box3& qb = qboxes[i];
                        std::uint64_t cio = 0, st = 0, ks = 0;
                        if (root_possible) {
                            classical_traverse_hybrid_4d(root_, qb, merged_ivs, qptr, tau_int, cio, st, ks, nullptr);
                        } else {
                            cio = 1;
                        }
                        AuditFrontier audit;
                        if (root_possible) {
                            quantum_bfs_hybrid_4d(qb, merged_ivs, qptr, tau_int, std::vector<std::size_t>{root_}, 0, false, audit);
                        } else {
                            audit.scan_slots = static_cast<std::uint64_t>(branching_factor_);
                        }
                        rows[i] = RowH4D{
                            ks, cio, st, audit.scan_slots,
                            static_cast<std::uint64_t>(audit.frontier_nodes),
                            static_cast<std::uint64_t>(audit.frontier_records),
                            static_cast<std::int32_t>(audit.witness_height),
                            static_cast<std::uint8_t>(audit.witness_kind == "contained_subtree" ? 1 : 0)
                        };
                    }
                });
            }
            for (auto& th : threads) th.join();
        }
        const py::ssize_t n = static_cast<py::ssize_t>(n_q);
        py::array_t<std::uint64_t> a_ks(n), a_cio(n), a_st(n), a_ss(n), a_fn(n), a_w(n);
        py::array_t<std::int32_t> a_h(n);
        py::array_t<std::uint8_t> a_iw(n);
        auto* p_ks = a_ks.mutable_data();
        auto* p_cio = a_cio.mutable_data();
        auto* p_st = a_st.mutable_data();
        auto* p_ss = a_ss.mutable_data();
        auto* p_fn = a_fn.mutable_data();
        auto* p_w = a_w.mutable_data();
        auto* p_h = a_h.mutable_data();
        auto* p_iw = a_iw.mutable_data();
        for (py::ssize_t i = 0; i < n; ++i) {
            const auto& r = rows[static_cast<std::size_t>(i)];
            p_ks[i] = r.k_S; p_cio[i] = r.cio; p_st[i] = r.st; p_ss[i] = r.ss;
            p_fn[i] = r.fn; p_w[i] = r.w; p_h[i] = r.h; p_iw[i] = r.iw;
        }
        return py::dict(
            "k_S"_a = a_ks,
            "classical_io"_a = a_cio,
            "classical_semantic_tests"_a = a_st,
            "scan_slots"_a = a_ss,
            "frontier_nodes"_a = a_fn,
            "w"_a = a_w,
            "h"_a = a_h,
            "internal_witness"_a = a_iw
        );
    }

    std::size_t size() const { return segments_.size(); }
    std::size_t node_count() const { return nodes_.size(); }
    int height() const { return nodes_.at(root_).height; }
    int branching_factor() const { return branching_factor_; }
    const std::string& tree_type() const { return tree_type_; }

private:
    struct Entry4 {
        Box3 box3{};
        Box4 box4{};
        std::ptrdiff_t child{-1};
        std::ptrdiff_t item{-1};
        bool valid{false};
    };

    struct Node4 {
        std::vector<Entry4> entries;
        Box3 box3{};
        Box4 box4{};
        std::size_t weight{};
        std::size_t subtree_nodes{1};
        int height{1};
        bool leaf{false};
    };

    struct AuditFrontier {
        std::uint64_t scan_slots{};
        std::size_t frontier_nodes{};
        std::size_t frontier_records{};
        int witness_height{};
        int witness_depth{-1};
        std::string witness_kind{"none"};
        std::vector<std::size_t> witness_frontier;
        std::vector<std::size_t> claimed_internal_witnesses;
    };

    std::vector<Segment4> segments_;
    std::vector<std::int16_t> embeddings_;
    std::size_t emb_dim_{0};

    int branching_factor_;
    TreeKind kind_;
    std::string tree_type_;
    struct Batch4DRow {
        std::uint64_t k_S, cio, st, ss, fn, w;
        std::int32_t h;
        std::uint8_t iw;
    };

    static py::dict pack_4d_rows(const std::vector<Batch4DRow>& rows) {
        const py::ssize_t n = static_cast<py::ssize_t>(rows.size());
        py::array_t<std::uint64_t> a_ks(n), a_cio(n), a_st(n), a_ss(n), a_fn(n), a_w(n);
        py::array_t<std::int32_t> a_h(n);
        py::array_t<std::uint8_t> a_iw(n);
        auto* p_ks = a_ks.mutable_data();
        auto* p_cio = a_cio.mutable_data();
        auto* p_st = a_st.mutable_data();
        auto* p_ss = a_ss.mutable_data();
        auto* p_fn = a_fn.mutable_data();
        auto* p_w = a_w.mutable_data();
        auto* p_h = a_h.mutable_data();
        auto* p_iw = a_iw.mutable_data();
        for (py::ssize_t i = 0; i < n; ++i) {
            const auto& r = rows[static_cast<std::size_t>(i)];
            p_ks[i] = r.k_S; p_cio[i] = r.cio; p_st[i] = r.st; p_ss[i] = r.ss;
            p_fn[i] = r.fn; p_w[i] = r.w; p_h[i] = r.h; p_iw[i] = r.iw;
        }
        return py::dict(
            "k_S"_a = a_ks,
            "classical_io"_a = a_cio,
            "classical_semantic_tests"_a = a_st,
            "scan_slots"_a = a_ss,
            "frontier_nodes"_a = a_fn,
            "w"_a = a_w,
            "h"_a = a_h,
            "internal_witness"_a = a_iw
        );
    }

    std::vector<Node4> nodes_;
    std::size_t root_{};
    std::int32_t max_category_{0};
    bool all_cats_nonneg_{true};
    std::vector<std::pair<std::size_t, std::size_t>> level_ranges_;

    std::vector<std::int16_t> node_emb_min_;
    std::vector<std::int16_t> node_emb_max_;

    static Box3 make_query(
        double xmin, double xmax, double ymin, double ymax, double tmin, double tmax
    ) {
        if (xmin > xmax || ymin > ymax || tmin > tmax) {
            throw std::invalid_argument("query lower bounds must not exceed upper bounds");
        }
        return Box3{{xmin, ymin, tmin}, {xmax, ymax, tmax}};
    }

    void read_inputs(
        const py::array_t<double, py::array::c_style | py::array::forcecast>& starts,
        const py::array_t<double, py::array::c_style | py::array::forcecast>& ends,
        const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& trajectories,
        const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& categories,
        const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>& quant_embeddings
    ) {
        const py::buffer_info start_info = starts.request();
        const py::buffer_info end_info = ends.request();
        const py::buffer_info traj_info = trajectories.request();
        const py::buffer_info cat_info = categories.request();
        const py::buffer_info emb_info = quant_embeddings.request();

        if (start_info.ndim != 2 || start_info.shape[1] != 3 ||
            end_info.ndim != 2 || end_info.shape[1] != 3 ||
            traj_info.ndim != 1 || cat_info.ndim != 1 ||
            start_info.shape[0] == 0 ||
            end_info.shape[0] != start_info.shape[0] ||
            traj_info.shape[0] != start_info.shape[0] ||
            cat_info.shape[0] != start_info.shape[0]) {
            throw std::invalid_argument("starts/ends must be (N,3), trajectories/categories must be (N,), N>0");
        }
        const py::ssize_t n = start_info.shape[0];
        const auto* start_values = static_cast<const double*>(start_info.ptr);
        const auto* end_values = static_cast<const double*>(end_info.ptr);
        const auto* traj_values = static_cast<const std::int64_t*>(traj_info.ptr);
        const auto* cat_values = static_cast<const std::int32_t*>(cat_info.ptr);

        segments_.reserve(static_cast<std::size_t>(n));
        max_category_ = 0;
        all_cats_nonneg_ = true;
        for (py::ssize_t row = 0; row < n; ++row) {
            Segment4 seg;
            for (int axis = 0; axis < 3; ++axis) {
                seg.start3[axis] = start_values[row * 3 + axis];
                seg.end3[axis] = end_values[row * 3 + axis];
                if (!std::isfinite(seg.start3[axis]) || !std::isfinite(seg.end3[axis])) {
                    throw std::invalid_argument("segment coordinates must be finite");
                }
                seg.box3.lower[axis] = std::min(seg.start3[axis], seg.end3[axis]);
                seg.box3.upper[axis] = std::max(seg.start3[axis], seg.end3[axis]);
                seg.box4.lower[axis] = seg.box3.lower[axis];
                seg.box4.upper[axis] = seg.box3.upper[axis];
            }
            seg.trajectory = traj_values[row];
            seg.category = cat_values[row];
            if (seg.category < 0) {
                all_cats_nonneg_ = false;
            } else if (seg.category > max_category_) {
                max_category_ = seg.category;
            }
            const double cval = static_cast<double>(seg.category);
            seg.box4.lower[3] = cval;
            seg.box4.upper[3] = cval;
            segments_.push_back(seg);
        }

        if (emb_info.ndim == 2 && emb_info.shape[0] == n && emb_info.shape[1] > 0) {
            emb_dim_ = static_cast<std::size_t>(emb_info.shape[1]);
            const auto* emb_ptr = static_cast<const std::int16_t*>(emb_info.ptr);
            embeddings_.assign(emb_ptr, emb_ptr + static_cast<std::size_t>(n) * emb_dim_);
        } else {
            emb_dim_ = 0;
        }
    }

    std::vector<std::vector<std::size_t>> spatial_groups_4d(
        std::vector<std::size_t> ids,
        const std::vector<Vec4>& centers
    ) const {
        if (ids.size() <= static_cast<std::size_t>(branching_factor_)) {
            return {std::move(ids)};
        }
        const std::size_t capacity = static_cast<std::size_t>(branching_factor_);
        const std::size_t group_count = (ids.size() + capacity - 1) / capacity;
        const std::size_t x_slices = std::max<std::size_t>(1, static_cast<std::size_t>(
            std::ceil(std::pow(static_cast<double>(group_count), 0.25))
        ));
        std::stable_sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) {
            return centers[a][0] < centers[b][0];
        });
        const std::size_t x_size = (ids.size() + x_slices - 1) / x_slices;
        std::vector<std::vector<std::size_t>> groups;
        for (std::size_t x = 0; x < ids.size(); x += x_size) {
            const std::size_t x_end = std::min(x + x_size, ids.size());
            std::vector<std::size_t> slice_x(ids.begin() + x, ids.begin() + x_end);
            const std::size_t rem_x = (slice_x.size() + capacity - 1) / capacity;
            const std::size_t y_slices = std::max<std::size_t>(1, static_cast<std::size_t>(
                std::ceil(std::cbrt(static_cast<double>(rem_x)))
            ));
            std::stable_sort(slice_x.begin(), slice_x.end(), [&](std::size_t a, std::size_t b) {
                return centers[a][1] < centers[b][1];
            });
            const std::size_t y_size = (slice_x.size() + y_slices - 1) / y_slices;
            for (std::size_t y = 0; y < slice_x.size(); y += y_size) {
                const std::size_t y_end = std::min(y + y_size, slice_x.size());
                std::vector<std::size_t> slice_y(slice_x.begin() + y, slice_x.begin() + y_end);
                const std::size_t rem_y = (slice_y.size() + capacity - 1) / capacity;
                const std::size_t t_slices = std::max<std::size_t>(1, static_cast<std::size_t>(
                    std::ceil(std::sqrt(static_cast<double>(rem_y)))
                ));
                std::stable_sort(slice_y.begin(), slice_y.end(), [&](std::size_t a, std::size_t b) {
                    return centers[a][2] < centers[b][2];
                });
                const std::size_t t_size = (slice_y.size() + t_slices - 1) / t_slices;
                for (std::size_t t = 0; t < slice_y.size(); t += t_size) {
                    const std::size_t t_end = std::min(t + t_size, slice_y.size());
                    std::vector<std::size_t> slab(slice_y.begin() + t, slice_y.begin() + t_end);
                    std::stable_sort(slab.begin(), slab.end(), [&](std::size_t a, std::size_t b) {
                        return centers[a][3] < centers[b][3];
                    });
                    for (std::size_t start = 0; start < slab.size(); start += capacity) {
                        const std::size_t end = std::min(start + capacity, slab.size());
                        groups.emplace_back(slab.begin() + start, slab.begin() + end);
                    }
                }
            }
        }
        return groups;
    }

    void kd_order_4d(
        std::vector<std::size_t>& ids,
        std::size_t begin,
        std::size_t end,
        const std::vector<Vec4>& centers
    ) const {
        if (end - begin <= static_cast<std::size_t>(branching_factor_)) {
            return;
        }
        Vec4 low = centers[ids[begin]];
        Vec4 high = low;
        for (std::size_t i = begin + 1; i < end; ++i) {
            for (int axis = 0; axis < 4; ++axis) {
                low[axis] = std::min(low[axis], centers[ids[i]][axis]);
                high[axis] = std::max(high[axis], centers[ids[i]][axis]);
            }
        }
        int axis = 0;
        for (int a = 1; a < 4; ++a) {
            if (high[a] - low[a] > high[axis] - low[axis]) axis = a;
        }
        const std::size_t middle = begin + (end - begin) / 2;
        std::nth_element(
            ids.begin() + begin, ids.begin() + middle, ids.begin() + end,
            [&](std::size_t a, std::size_t b) { return centers[a][axis] < centers[b][axis]; }
        );
        kd_order_4d(ids, begin, middle, centers);
        kd_order_4d(ids, middle, end, centers);
    }

    std::size_t append_leaf(const std::vector<std::size_t>& item_ids) {
        Node4 node;
        node.entries.resize(static_cast<std::size_t>(branching_factor_));
        node.leaf = true;
        node.weight = item_ids.size();
        node.subtree_nodes = 1;
        node.box3 = segments_[item_ids.front()].box3;
        node.box4 = segments_[item_ids.front()].box4;
        for (std::size_t i = 0; i < item_ids.size(); ++i) {
            const std::size_t item = item_ids[i];
            node.entries[i] = Entry4{
                segments_[item].box3, segments_[item].box4, -1, static_cast<std::ptrdiff_t>(item), true
            };
            node.box3 = union_boxes3(node.box3, segments_[item].box3);
            node.box4 = union_boxes4(node.box4, segments_[item].box4);
        }
        nodes_.push_back(std::move(node));
        return nodes_.size() - 1;
    }

    std::size_t append_parent(const std::vector<std::size_t>& children) {
        Node4 node;
        node.entries.resize(static_cast<std::size_t>(branching_factor_));
        node.box3 = nodes_[children.front()].box3;
        node.box4 = nodes_[children.front()].box4;
        node.height = nodes_[children.front()].height + 1;
        node.subtree_nodes = 1;
        for (std::size_t i = 0; i < children.size(); ++i) {
            const std::size_t child = children[i];
            node.entries[i] = Entry4{
                nodes_[child].box3, nodes_[child].box4, static_cast<std::ptrdiff_t>(child), -1, true
            };
            node.box3 = union_boxes3(node.box3, nodes_[child].box3);
            node.box4 = union_boxes4(node.box4, nodes_[child].box4);
            node.weight += nodes_[child].weight;
            node.subtree_nodes += nodes_[child].subtree_nodes;
        }
        nodes_.push_back(std::move(node));
        return nodes_.size() - 1;
    }

    std::vector<std::vector<std::size_t>> group_nodes(
        const std::vector<std::size_t>& level
    ) const {
        std::vector<Vec4> centers(nodes_.size());
        for (std::size_t id : level) centers[id] = center4(nodes_[id].box4);
        if (kind_ == TreeKind::KDTree) {
            std::vector<std::size_t> order = level;
            kd_order_4d(order, 0, order.size(), centers);
            std::vector<std::vector<std::size_t>> groups;
            const std::size_t capacity = static_cast<std::size_t>(branching_factor_);
            for (std::size_t i = 0; i < order.size(); i += capacity) {
                groups.emplace_back(order.begin() + i, order.begin() + std::min(i + capacity, order.size()));
            }
            return groups;
        }
        return spatial_groups_4d(level, centers);
    }

    void build() {
        std::vector<std::size_t> ids(segments_.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<std::vector<std::size_t>> leaf_groups;
        if (kind_ == TreeKind::TBTree) {
            std::stable_sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) {
                return segments_[a].trajectory < segments_[b].trajectory;
            });
            std::size_t start = 0;
            while (start < ids.size()) {
                std::size_t end = start + 1;
                while (end < ids.size() &&
                       segments_[ids[end]].trajectory == segments_[ids[start]].trajectory) {
                    ++end;
                }
                for (std::size_t i = start; i < end; i += branching_factor_) {
                    leaf_groups.emplace_back(
                        ids.begin() + i,
                        ids.begin() + std::min(i + static_cast<std::size_t>(branching_factor_), end)
                    );
                }
                start = end;
            }
        } else {
            std::vector<Vec4> centers(segments_.size());
            for (std::size_t i = 0; i < segments_.size(); ++i) centers[i] = center4(segments_[i].box4);
            if (kind_ == TreeKind::KDTree) {
                kd_order_4d(ids, 0, ids.size(), centers);
                for (std::size_t i = 0; i < ids.size(); i += branching_factor_) {
                    leaf_groups.emplace_back(
                        ids.begin() + i,
                        ids.begin() + std::min(i + static_cast<std::size_t>(branching_factor_), ids.size())
                    );
                }
            } else {
                leaf_groups = spatial_groups_4d(std::move(ids), centers);
            }
        }
        level_ranges_.clear();
        std::vector<std::size_t> level;
        level.reserve(leaf_groups.size());
        const std::size_t leaf_beg = nodes_.size();
        for (const auto& group : leaf_groups) level.push_back(append_leaf(group));
        level_ranges_.emplace_back(leaf_beg, nodes_.size());
        while (level.size() > 1) {
            std::vector<std::size_t> next;
            next.reserve((level.size() + static_cast<std::size_t>(branching_factor_) - 1) / static_cast<std::size_t>(branching_factor_));
            const std::size_t par_beg = nodes_.size();
            for (const auto& group : group_nodes(level)) next.push_back(append_parent(group));
            level_ranges_.emplace_back(par_beg, nodes_.size());
            level = std::move(next);
        }
        root_ = level.front();
    }

    void build_embedding_sketches() {
        const std::size_t num_nodes = nodes_.size();
        node_emb_min_.assign(num_nodes * emb_dim_, std::numeric_limits<std::int16_t>::max());
        node_emb_max_.assign(num_nodes * emb_dim_, std::numeric_limits<std::int16_t>::min());
        for (std::size_t nid = 0; nid < num_nodes; ++nid) {
            const Node4& node = nodes_[nid];
            std::int16_t* nmin = &node_emb_min_[nid * emb_dim_];
            std::int16_t* nmax = &node_emb_max_[nid * emb_dim_];
            for (const Entry4& entry : node.entries) {
                if (!entry.valid) continue;
                if (entry.child >= 0) {
                    const std::size_t cid = static_cast<std::size_t>(entry.child);
                    const std::int16_t* cmin = &node_emb_min_[cid * emb_dim_];
                    const std::int16_t* cmax = &node_emb_max_[cid * emb_dim_];
                    for (std::size_t j = 0; j < emb_dim_; ++j) {
                        if (cmin[j] < nmin[j]) nmin[j] = cmin[j];
                        if (cmax[j] > nmax[j]) nmax[j] = cmax[j];
                    }
                } else {
                    const std::size_t item = static_cast<std::size_t>(entry.item);
                    const std::int16_t* v = &embeddings_[item * emb_dim_];
                    for (std::size_t j = 0; j < emb_dim_; ++j) {
                        if (v[j] < nmin[j]) nmin[j] = v[j];
                        if (v[j] > nmax[j]) nmax[j] = v[j];
                    }
                }
            }
        }
    }

    std::int64_t embedding_upper_bound(std::size_t node_id, const std::int16_t* qptr) const {
        const std::int16_t* nmin = &node_emb_min_[node_id * emb_dim_];
        const std::int16_t* nmax = &node_emb_max_[node_id * emb_dim_];
        std::int64_t ub = 0;
        for (std::size_t j = 0; j < emb_dim_; ++j) {
            const std::int64_t q = static_cast<std::int64_t>(qptr[j]);
            const std::int64_t p1 = q * static_cast<std::int64_t>(nmin[j]);
            const std::int64_t p2 = q * static_cast<std::int64_t>(nmax[j]);
            ub += std::max(p1, p2);
        }
        return ub;
    }

    bool record_emb_matches(std::size_t item, const std::int16_t* qptr, std::int64_t tau_int) const {
        const std::int16_t* v = &embeddings_[item * emb_dim_];
        std::int64_t dot = 0;
        for (std::size_t j = 0; j < emb_dim_; ++j) {
            dot += static_cast<std::int64_t>(qptr[j]) * static_cast<std::int64_t>(v[j]);
        }
        return dot >= tau_int;
    }

    void collect_subtree_ids(std::size_t node_id, std::vector<std::size_t>& result) const {
        for (const Entry4& entry : nodes_[node_id].entries) {
            if (!entry.valid) continue;
            if (entry.child >= 0) {
                collect_subtree_ids(static_cast<std::size_t>(entry.child), result);
            } else {
                result.push_back(static_cast<std::size_t>(entry.item));
            }
        }
    }

    void classical_traverse_4d_contained(
        std::size_t node_id,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs,
        std::uint64_t& io_count,
        std::uint64_t& sem_tests,
        std::uint64_t& k_S
    ) const {
        ++io_count;
        const Node4& node = nodes_[node_id];
        for (const Entry4& entry : node.entries) {
            if (!entry.valid) continue;
            if (!range_intersects_intervals(entry.box4.lower[3], entry.box4.upper[3], merged_ivs)) continue;
            if (entry.child >= 0) {
                const std::size_t cid = static_cast<std::size_t>(entry.child);
                if (range_contained_in_intervals(entry.box4.lower[3], entry.box4.upper[3], merged_ivs)) {
                    io_count += static_cast<std::uint64_t>(nodes_[cid].subtree_nodes);
                    const std::uint64_t wt = static_cast<std::uint64_t>(nodes_[cid].weight);
                    sem_tests += wt;
                    k_S += wt;
                    continue;
                }
                classical_traverse_4d_contained(cid, merged_ivs, io_count, sem_tests, k_S);
            } else {
                const std::size_t item = static_cast<std::size_t>(entry.item);
                ++sem_tests;
                if (cat_in_intervals(segments_[item].category, merged_ivs)) {
                    ++k_S;
                }
            }
        }
    }

    void classical_traverse_4d(
        std::size_t node_id,
        const Box3& query,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs,
        std::uint64_t& io_count,
        std::uint64_t& sem_tests,
        std::uint64_t& k_S,
        std::vector<std::size_t>* matching_ids
    ) const {
        ++io_count;
        const Node4& node = nodes_[node_id];
        for (const Entry4& entry : node.entries) {
            if (!entry.valid) continue;
            if (!intersects3(entry.box3, query)) continue;
            if (!range_intersects_intervals(entry.box4.lower[3], entry.box4.upper[3], merged_ivs)) continue;
            if (entry.child >= 0) {
                const std::size_t cid = static_cast<std::size_t>(entry.child);
                if (matching_ids == nullptr && contains3(query, entry.box3)) {
                    if (range_contained_in_intervals(entry.box4.lower[3], entry.box4.upper[3], merged_ivs)) {
                        io_count += static_cast<std::uint64_t>(nodes_[cid].subtree_nodes);
                        const std::uint64_t wt = static_cast<std::uint64_t>(nodes_[cid].weight);
                        sem_tests += wt;
                        k_S += wt;
                        continue;
                    }
                    classical_traverse_4d_contained(cid, merged_ivs, io_count, sem_tests, k_S);
                    continue;
                }
                classical_traverse_4d(
                    cid, query, merged_ivs,
                    io_count, sem_tests, k_S, matching_ids
                );
            } else {
                const std::size_t item = static_cast<std::size_t>(entry.item);
                const auto& seg = segments_[item];
                if (segment_intersects3(seg.start3, seg.end3, query)) {
                    ++sem_tests;
                    if (cat_in_intervals(seg.category, merged_ivs)) {
                        ++k_S;
                        if (matching_ids != nullptr) {
                            matching_ids->push_back(item);
                        }
                    }
                }
            }
        }
    }

    void quantum_bfs_4d_iter(
        const Box3& query,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs,
        std::vector<std::size_t>& curr,
        std::vector<std::size_t>& next,
        bool verify,
        AuditFrontier& audit
    ) const {
        curr.clear();
        curr.push_back(root_);
        int depth = 0;
        while (!curr.empty()) {
            const int height = nodes_[curr.front()].height;
            std::size_t weight = 0;
            for (std::size_t node_id : curr) weight += nodes_[node_id].weight;
            next.clear();

            for (std::size_t node_id : curr) {
                const Node4& node = nodes_[node_id];
                for (const Entry4& entry : node.entries) {
                    ++audit.scan_slots;
                    if (!entry.valid) continue;
                    bool witness = false;
                    if (entry.child >= 0) {
                        const bool box_in = contains3(query, entry.box3) &&
                            range_contained_in_intervals(entry.box4.lower[3], entry.box4.upper[3], merged_ivs);
                        if (box_in) {
                            witness = true;
                            if (verify) {
                                audit.claimed_internal_witnesses.push_back(static_cast<std::size_t>(entry.child));
                            }
                        } else if (intersects3(entry.box3, query) &&
                                   range_intersects_intervals(entry.box4.lower[3], entry.box4.upper[3], merged_ivs)) {
                            next.push_back(static_cast<std::size_t>(entry.child));
                        }
                    } else {
                        const std::size_t item = static_cast<std::size_t>(entry.item);
                        const auto& seg = segments_[item];
                        if (segment_intersects3(seg.start3, seg.end3, query) &&
                            cat_in_intervals(seg.category, merged_ivs)) {
                            witness = true;
                        }
                    }
                    if (witness) {
                        audit.frontier_nodes = curr.size();
                        audit.frontier_records = weight;
                        audit.witness_height = height;
                        audit.witness_depth = depth;
                        audit.witness_kind = entry.child >= 0 ? "contained_subtree" : "leaf_segment";
                        if (verify) {
                            audit.witness_frontier = curr;
                        }
                        return;
                    }
                }
            }
            curr.swap(next);
            ++depth;
        }
    }

    void classical_traverse_hybrid_4d(
        std::size_t node_id,
        const Box3& query,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs,
        const std::int16_t* qptr,
        std::int64_t tau_int,
        std::uint64_t& io_count,
        std::uint64_t& sem_tests,
        std::uint64_t& k_S,
        std::vector<std::size_t>* matching_ids
    ) const {
        ++io_count;
        const Node4& node = nodes_[node_id];
        for (const Entry4& entry : node.entries) {
            if (!entry.valid) continue;
            if (!intersects3(entry.box3, query)) continue;
            if (!range_intersects_intervals(entry.box4.lower[3], entry.box4.upper[3], merged_ivs)) continue;
            if (entry.child >= 0) {
                const std::size_t cid = static_cast<std::size_t>(entry.child);
                if (embedding_upper_bound(cid, qptr) < tau_int) continue;
                classical_traverse_hybrid_4d(cid, query, merged_ivs, qptr, tau_int, io_count, sem_tests, k_S, matching_ids);
            } else {
                const std::size_t item = static_cast<std::size_t>(entry.item);
                const auto& seg = segments_[item];
                if (segment_intersects3(seg.start3, seg.end3, query)) {
                    ++sem_tests;
                    if (cat_in_intervals(seg.category, merged_ivs) && record_emb_matches(item, qptr, tau_int)) {
                        ++k_S;
                        if (matching_ids != nullptr) {
                            matching_ids->push_back(item);
                        }
                    }
                }
            }
        }
    }

    void quantum_bfs_hybrid_4d(
        const Box3& query,
        const std::vector<std::pair<std::int32_t, std::int32_t>>& merged_ivs,
        const std::int16_t* qptr,
        std::int64_t tau_int,
        const std::vector<std::size_t>& candidates,
        int depth,
        bool verify,
        AuditFrontier& audit
    ) const {
        if (candidates.empty()) return;
        const int height = nodes_[candidates.front()].height;
        std::size_t weight = 0;
        for (std::size_t node_id : candidates) weight += nodes_[node_id].weight;
        std::vector<std::size_t> next;

        for (std::size_t node_id : candidates) {
            const Node4& node = nodes_[node_id];
            for (const Entry4& entry : node.entries) {
                ++audit.scan_slots;
                if (!entry.valid) continue;
                bool witness = false;
                if (entry.child >= 0) {
                    const std::size_t cid = static_cast<std::size_t>(entry.child);
                    if (!range_intersects_intervals(entry.box4.lower[3], entry.box4.upper[3], merged_ivs)) continue;
                    if (embedding_upper_bound(cid, qptr) < tau_int) continue;
                    if (intersects3(entry.box3, query)) {
                        next.push_back(cid);
                    }
                } else {
                    const std::size_t item = static_cast<std::size_t>(entry.item);
                    const auto& seg = segments_[item];
                    if (segment_intersects3(seg.start3, seg.end3, query) &&
                        cat_in_intervals(seg.category, merged_ivs) &&
                        record_emb_matches(item, qptr, tau_int)) {
                        witness = true;
                    }
                }
                if (witness) {
                    audit.frontier_nodes = candidates.size();
                    audit.frontier_records = weight;
                    audit.witness_height = height;
                    audit.witness_depth = depth;
                    audit.witness_kind = "leaf_segment";
                    if (verify) {
                        audit.witness_frontier = candidates;
                    }
                    return;
                }
            }
        }
        quantum_bfs_hybrid_4d(query, merged_ivs, qptr, tau_int, next, depth + 1, verify, audit);
    }
};

PYBIND11_MODULE(_qrq_semantic, module) {
    py::class_<SemanticTrajectoryTree3D>(module, "SemanticTrajectoryTree3D", py::module_local())
        .def(
            py::init<
                const py::array_t<double, py::array::c_style | py::array::forcecast>&,
                const py::array_t<double, py::array::c_style | py::array::forcecast>&,
                const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>&,
                const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>&,
                const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>&,
                int,
                const std::string&
            >(),
            py::arg("starts"), py::arg("ends"), py::arg("trajectory_ids"),
            py::arg("categories"), py::arg("quant_embeddings"),
            py::arg("branching_factor") = 4,
            py::arg("tree_type") = "packed_rtree"
        )
        .def(
            "audit_query_no_semantic", &SemanticTrajectoryTree3D::audit_query_no_semantic,
            py::arg("xmin"), py::arg("xmax"),
            py::arg("ymin"), py::arg("ymax"),
            py::arg("tmin"), py::arg("tmax"),
            py::arg("verify_coverage") = false
        )
        .def(
            "query_category", &SemanticTrajectoryTree3D::query_category,
            py::arg("xmin"), py::arg("xmax"),
            py::arg("ymin"), py::arg("ymax"),
            py::arg("tmin"), py::arg("tmax"),
            py::arg("intervals"),
            py::arg("mode") = "sum",
            py::arg("verify") = false
        )
        .def(
            "query_embedding", &SemanticTrajectoryTree3D::query_embedding,
            py::arg("xmin"), py::arg("xmax"),
            py::arg("ymin"), py::arg("ymax"),
            py::arg("tmin"), py::arg("tmax"),
            py::arg("query_vec"),
            py::arg("tau_int"),
            py::arg("mode") = "sum",
            py::arg("verify") = false
        )
        .def(
            "query_hybrid", &SemanticTrajectoryTree3D::query_hybrid,
            py::arg("xmin"), py::arg("xmax"),
            py::arg("ymin"), py::arg("ymax"),
            py::arg("tmin"), py::arg("tmax"),
            py::arg("intervals"),
            py::arg("query_vec"),
            py::arg("tau_int"),
            py::arg("mode") = "sum",
            py::arg("verify") = false
        )
        .def(
            "batch_audit_no_semantic", &SemanticTrajectoryTree3D::batch_audit_no_semantic,
            py::arg("queries_2d"),
            py::arg("num_threads") = 32
        )
        .def(
            "batch_query_category", &SemanticTrajectoryTree3D::batch_query_category,
            py::arg("queries_2d"),
            py::arg("intervals"),
            py::arg("mode") = "sum",
            py::arg("compute_k_geo") = false,
            py::arg("num_threads") = 32
        )
        .def(
            "batch_query_category_multi_plain", &SemanticTrajectoryTree3D::batch_query_category_multi_plain,
            py::arg("queries_2d"),
            py::arg("list_of_raw_intervals"),
            py::arg("num_threads") = 32
        )
        .def(
            "batch_query_category_multi_sum", &SemanticTrajectoryTree3D::batch_query_category_multi_sum,
            py::arg("queries_2d"),
            py::arg("list_of_raw_intervals"),
            py::arg("num_threads") = 32
        )
        .def(
            "batch_query_embedding", &SemanticTrajectoryTree3D::batch_query_embedding,
            py::arg("queries_2d"),
            py::arg("query_vec"),
            py::arg("tau_int"),
            py::arg("mode") = "sum",
            py::arg("compute_k_geo") = false,
            py::arg("num_threads") = 32
        )
        .def(
            "batch_query_embedding_multi_plain", &SemanticTrajectoryTree3D::batch_query_embedding_multi_plain,
            py::arg("queries_2d"),
            py::arg("query_vecs_2d"),
            py::arg("taus_1d"),
            py::arg("num_threads") = 32
        )
        .def(
            "batch_query_embedding_multi_sum", &SemanticTrajectoryTree3D::batch_query_embedding_multi_sum,
            py::arg("queries_2d"),
            py::arg("query_vecs_2d"),
            py::arg("taus_1d"),
            py::arg("num_threads") = 32
        )
        .def(
            "leaf_top_category_purity", &SemanticTrajectoryTree3D::leaf_top_category_purity,
            py::arg("top_cats_1d")
        )
        .def(
            "batch_query_hybrid", &SemanticTrajectoryTree3D::batch_query_hybrid,
            py::arg("queries_2d"),
            py::arg("intervals"),
            py::arg("query_vec"),
            py::arg("tau_int"),
            py::arg("mode") = "sum",
            py::arg("compute_k_geo") = false,
            py::arg("num_threads") = 32
        )
        .def_property_readonly("size", &SemanticTrajectoryTree3D::size)
        .def_property_readonly("node_count", &SemanticTrajectoryTree3D::node_count)
        .def_property_readonly("height", &SemanticTrajectoryTree3D::height)
        .def_property_readonly("branching_factor", &SemanticTrajectoryTree3D::branching_factor)
        .def_property_readonly("tree_type", &SemanticTrajectoryTree3D::tree_type);

    py::class_<SemanticTrajectoryTree4D>(module, "SemanticTrajectoryTree4D", py::module_local())
        .def(
            py::init<
                const py::array_t<double, py::array::c_style | py::array::forcecast>&,
                const py::array_t<double, py::array::c_style | py::array::forcecast>&,
                const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>&,
                const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>&,
                const py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>&,
                int,
                const std::string&
            >(),
            py::arg("starts"), py::arg("ends"), py::arg("trajectory_ids"),
            py::arg("categories"), py::arg("quant_embeddings"),
            py::arg("branching_factor") = 4,
            py::arg("tree_type") = "packed_rtree"
        )
        .def("verify_contains_all_records_once", &SemanticTrajectoryTree4D::verify_contains_all_records_once)
        .def(
            "query_category_4d", &SemanticTrajectoryTree4D::query_category_4d,
            py::arg("xmin"), py::arg("xmax"),
            py::arg("ymin"), py::arg("ymax"),
            py::arg("tmin"), py::arg("tmax"),
            py::arg("intervals"),
            py::arg("verify") = false
        )
        .def(
            "query_hybrid_4d", &SemanticTrajectoryTree4D::query_hybrid_4d,
            py::arg("xmin"), py::arg("xmax"),
            py::arg("ymin"), py::arg("ymax"),
            py::arg("tmin"), py::arg("tmax"),
            py::arg("intervals"),
            py::arg("query_vec"),
            py::arg("tau_int"),
            py::arg("verify") = false
        )
        .def(
            "batch_query_category_4d", &SemanticTrajectoryTree4D::batch_query_category_4d,
            py::arg("queries_2d"),
            py::arg("intervals"),
            py::arg("num_threads") = 32
        )
        .def(
            "batch_query_category_multi_4d", &SemanticTrajectoryTree4D::batch_query_category_multi_4d,
            py::arg("queries_2d"),
            py::arg("list_of_raw_intervals"),
            py::arg("num_threads") = 32
        )
        .def(
            "batch_query_hybrid_4d", &SemanticTrajectoryTree4D::batch_query_hybrid_4d,
            py::arg("queries_2d"),
            py::arg("intervals"),
            py::arg("query_vec"),
            py::arg("tau_int"),
            py::arg("num_threads") = 32
        )
        .def_property_readonly("size", &SemanticTrajectoryTree4D::size)
        .def_property_readonly("node_count", &SemanticTrajectoryTree4D::node_count)
        .def_property_readonly("height", &SemanticTrajectoryTree4D::height)
        .def_property_readonly("branching_factor", &SemanticTrajectoryTree4D::branching_factor)
        .def_property_readonly("tree_type", &SemanticTrajectoryTree4D::tree_type);
}
