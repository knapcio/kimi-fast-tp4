#include "tp4_packer_core.hpp"
#include "tp4_rank_ordered_packer.hpp"

#include <cstdio>
#include <iostream>
#include <string>

using namespace kimi_tp4;

static const char* section_kind_name(uint32_t kind) {
    switch (kind) {
        case kSecVocab:    return "SEC_VOCAB";
        case kSecDense:    return "SEC_DENSE";
        case kSecSharedK2: return "SEC_SHARED_K2";
        case kSecMoeK1p5:  return "SEC_MOE_K1P5";
        case kSecDspark:   return "SEC_DSPARK";
        case kSecEmbed:    return "SEC_EMBED";
        case kSecVision:   return "SEC_VISION";
        default:           return "SEC_UNKNOWN";
    }
}

static void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --in-prefix <path_prefix> [--out-prefix <path_prefix>]"
              << " [--rank 0..3|all] [--boot-meta <path>]"
              << " [--rank-order <tp4_hotset.bin>] [--disk-order-out <file>]"
              << " [--sharded-embed] [--dry-run-manifest] [--verbose]\n"
              << "  Reads 6 TP6 packs: <in-prefix>0.kimi .. <in-prefix>5.kimi\n"
              << "  Writes 4 TP4 packs: <out-prefix>0.kimi .. <out-prefix>3.kimi (zero dequantization, bit-exact!)\n"
              << "  Supports BOTH layout==4 (Full TP6, 1,056,768 B/expert) AND layout==6 (CS TP6, 1,035,520 B + 4 KiB tail).\n"
              << "  Streams directly to disk with incremental XXH64 (< 64 MiB peak RAM on 92 GiB x 6 packs!).\n"
              << "  With --dry-run-manifest: opens & verifies all 6 manifests, classifies & validates ALL tensors,\n"
              << "  prints exact per-section and total TP4 output size per rank, and exits 0/1 in < 1 second.\n"
              << "  With --sharded-embed: row-shards replicated vocab.embed_tokens [V,H] -> [V/4,H] per TP4 rank.\n"
              << "  With --rank-order <tp4_hotset.bin> (KTP4HOT1 or KTP4ORD1): emits contiguous rank-ordered\n"
              << "  MoE cold-tail layout and writes manifest-fingerprinted KTP4ORD1 sidecar(s).\n";
}

static std::string derive_rank_disk_order_path(const std::string& base_path,
                                               uint32_t rank,
                                               size_t num_ranks)
{
    if (num_ranks == 1u) return base_path;
    const size_t dot = base_path.find_last_of('.');
    const size_t sep = base_path.find_last_of('/');
    if (dot != std::string::npos && (sep == std::string::npos || dot > sep)) {
        return base_path.substr(0u, dot) + "_r" + std::to_string(rank) + base_path.substr(dot);
    }
    return base_path + "_r" + std::to_string(rank);
}

int main(int argc, char** argv) {
    std::string in_prefix;
    std::string out_prefix;
    std::string boot_meta;
    std::string rank_order_in;
    std::string disk_order_out;
    std::string rank_arg = "all";
    bool sharded_embed = false;
    bool dry_run_manifest = false;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--in-prefix" && i + 1 < argc) in_prefix = argv[++i];
        else if (a == "--out-prefix" && i + 1 < argc) out_prefix = argv[++i];
        else if (a == "--boot-meta" && i + 1 < argc) boot_meta = argv[++i];
        else if (a == "--rank-order" && i + 1 < argc) rank_order_in = argv[++i];
        else if (a == "--disk-order-out" && i + 1 < argc) disk_order_out = argv[++i];
        else if (a == "--rank" && i + 1 < argc) rank_arg = argv[++i];
        else if (a == "--sharded-embed") sharded_embed = true;
        else if (a == "--dry-run-manifest") dry_run_manifest = true;
        else if (a == "--verbose" || a == "-v") verbose = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown arg: " << a << "\n"; print_usage(argv[0]); return 2; }
    }

    if (in_prefix.empty() || (!dry_run_manifest && out_prefix.empty())) {
        print_usage(argv[0]);
        return 2;
    }
    if (!disk_order_out.empty() && rank_order_in.empty()) {
        std::cerr << "ERROR: --disk-order-out requires --rank-order <tp4_hotset.bin>\n";
        return 2;
    }

    std::array<std::string, 6> in_paths;
    for (uint32_t r = 0u; r < 6u; ++r) {
        in_paths[r] = in_prefix + std::to_string(r) + ".kimi";
    }

    if (dry_run_manifest) {
        DryRunReport rep{};
        std::string err;
        const bool ok = dry_run_manifest_tp6_to_tp4(in_paths, sharded_embed, rep, &err);
        if (!err.empty()) {
            std::fprintf(stderr, "[dry-run-manifest] ERROR: %s\n", err.c_str());
            return 1;
        }
        constexpr double kGiB = double(1ull << 30);
        constexpr double kMiB = double(1ull << 20);
        std::printf("[dry-run-manifest] Verified 6 TP6 packs: %u sections, %u layers, %u tensors\n",
                    rep.num_sections, rep.num_layers, rep.num_tensors);
        std::printf("[dry-run-manifest] Rule breakdown:\n");
        for (size_t ri = 0; ri < 10u; ++ri) {
            if (rep.rule_counts[ri] > 0u) {
                std::printf("  %-18s : %u tensors\n",
                            reshard_rule_name(static_cast<ReshardRule>(ri)), rep.rule_counts[ri]);
            }
        }
        std::printf("[dry-run-manifest] Per-section TP4 output size (per rank):\n");
        for (const auto& ss : rep.sections) {
            std::printf("  %-14s : %4u tensors | TP6 r0 = %9.2f MiB -> TP4/rank = %9.2f MiB (file %9.2f MiB)\n",
                        section_kind_name(ss.kind), ss.tensor_count,
                        double(ss.tp6_rank0_bytes) / kMiB,
                        double(ss.tp4_logical_bytes) / kMiB,
                        double(ss.tp4_file_bytes) / kMiB);
        }
        std::printf("[dry-run-manifest] Total file size: TP6 r0 = %.3f GiB -> TP4/rank = %.3f GiB (%llu B)\n",
                    double(rep.tp6_rank0_file_bytes) / kGiB,
                    double(rep.tp4_predicted_file_bytes) / kGiB,
                    static_cast<unsigned long long>(rep.tp4_predicted_file_bytes));

        if (!rep.failures.empty()) {
            std::fprintf(stderr, "[dry-run-manifest] FAIL: %zu unclassified/failing tensor(s):\n",
                         rep.failures.size());
            for (const auto& f : rep.failures) {
                std::fprintf(stderr, "  FAIL %s: %s\n", f.tensor_name.c_str(), f.reason.c_str());
            }
            return 1;
        }
        std::printf("[dry-run-manifest] PASS: all %u tensors classified & validated cleanly!\n", rep.num_tensors);
        return ok ? 0 : 1;
    }

    std::vector<uint32_t> ranks;
    if (rank_arg == "all") {
        ranks = {0u, 1u, 2u, 3u};
    } else {
        uint32_t r = static_cast<uint32_t>(std::stoul(rank_arg));
        if (r >= kWorldSize) {
            std::cerr << "Invalid --rank (must be 0..3 or all)\n";
            return 2;
        }
        ranks = {r};
    }

    for (uint32_t r4 : ranks) {
        ReshardOptions opts;
        opts.in_tp6_paths = in_paths;
        opts.out_tp4_path = out_prefix + std::to_string(r4) + ".kimi";
        if (r4 == ranks[0] && !boot_meta.empty()) {
            opts.boot_meta_out_path = boot_meta;
        }
        opts.tp4_rank = r4;
        opts.sharded_embed = sharded_embed;
        opts.verbose = verbose;
        std::string err;

        if (!rank_order_in.empty()) {
            RankOrderedReshardOptions ro_opts;
            ro_opts.base = opts;
            ro_opts.rank_order_in_path = rank_order_in;
            ro_opts.disk_order_out_path = disk_order_out.empty()
                ? (opts.out_tp4_path + ".ord")
                : derive_rank_disk_order_path(disk_order_out, r4, ranks.size());

            std::printf("[tp6_to_tp4_packer] Building rank-ordered TP4 rank %u -> %s (order -> %s) ...\n",
                        r4, opts.out_tp4_path.c_str(), ro_opts.disk_order_out_path.c_str());
            if (!reshard_tp6_to_tp4_rank_ordered(ro_opts, nullptr, &err)) {
                std::fprintf(stderr, "[tp6_to_tp4_packer] ERROR rank %u: %s\n", r4, err.c_str());
                return 1;
            }
        } else {
            std::printf("[tp6_to_tp4_packer] Building TP4 rank %u -> %s ...\n", r4, opts.out_tp4_path.c_str());
            if (!reshard_tp6_to_tp4_rank(opts, &err)) {
                std::fprintf(stderr, "[tp6_to_tp4_packer] ERROR rank %u: %s\n", r4, err.c_str());
                return 1;
            }
        }
    }

    std::printf("[tp6_to_tp4_packer] DONE.\n");
    return 0;
}
