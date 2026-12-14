// CPU test of the actual addressing helpers used in both CUDA waves.
#include "../src/slab18.h"
#include <cassert>
#include <cstdio>
#include <vector>

using namespace kimi::slab18;
static_assert(half_cols == 14u * 128u && half_cols % 256u == 0u);
static_assert(vote == (1u << 30));

int main() {
    unsigned group_cases = 0, wire_cases = 0;
    for (unsigned rows : {4u, 6u, 8u}) {
        const unsigned capacity = rows * 16;
        // Test even the empty dispatch, dense routing, and every possible
        // padded grid. Each 128-column block must be loaded exactly once.
        for (unsigned groups = 0; groups <= capacity; ++groups) {
            std::vector<unsigned> seen(groups * 28, 0);
            for (unsigned phase : {0u, 1u}) {
                for (unsigned local = 0; local < capacity * 14; ++local) {
                    const unsigned original = task(local, phase);
                    const bool padded = local / 14 >= groups;
                    assert((original >= groups * 28) == padded);
                    if (padded) continue;
                    assert(original / 28 == local / 14);
                    assert(original % 28 == phase * 14 + local % 14);
                    assert(++seen.at(original) == 1);
                }
            }
            for (unsigned hits : seen) assert(hits == 1);
            ++group_cases;
        }

        for (unsigned active = 0; active <= rows; ++active) {
            constexpr unsigned width = 3584;
            constexpr unsigned poison = ~0u;
            std::vector<unsigned> fold(rows * width, poison), sum(rows * width, poison);
            for (unsigned phase : {0u, 1u}) {
                for (unsigned row = 0; row < rows; ++row)
                    for (unsigned col = phase * 1792; col < (phase + 1) * 1792; col += 4) {
                        const unsigned offset = index(rows, row, col);
                        assert(offset % 4 == 0 && offset / (rows * 1792) == phase);
                        for (unsigned k = 0; k < 4; ++k) {
                            assert(fold.at(offset + k) == poison);
                            fold[offset + k] = row < active ? row * width + col + k + 1 : 0;
                        }
                    }
                // Synthetic TP6: each rank contributed the same integer marker.
                for (unsigned i = phase * rows * 1792; i < (phase + 1) * rows * 1792; ++i) {
                    assert(fold[i] != poison && sum[i] == poison);
                    sum[i] = 6 * fold[i];
                }
            }
            for (unsigned row = 0; row < rows; ++row)
                for (unsigned tid = 0; tid < 256; ++tid)
                    for (unsigned i = 0; i < 14; ++i) {
                        const unsigned col = i * 256 + tid;
                        const unsigned expected = row < active ? 6 * (row * width + col + 1) : 0;
                        assert(sum.at(index(rows, row, col)) == expected);
                    }
            ++wire_cases;
        }
    }
    std::printf("slab18 mapping passed: %u group counts and %u padded row cases\n", group_cases, wire_cases);
}
