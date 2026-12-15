// src/kernels/ple_raw_direct_test.cpp - PleTable::gather_raw_iq4nl under --ple-io direct, on a real IQ4_NL PLE shard:
//
//   - direct mode returns the raw rows (the prompt path's compact upload engages without a mapping);
//   - each raw row decodes (iq4nl_dequant_row, which ple_iq4nl_dequant matches bit for bit) to the floats direct
//     gather_batch writes for it, bitwise, rows past the table included (-0.0f there);
//   - the raw bytes of every row inside the table equal the mapped table's (Mmap mode's gather_raw_iq4nl).
//
// The shard: --gguf F or $STRATA_PLE_GGUF.  Exit 77 when it is missing or not IQ4_NL.
#include "strata/kernels/ngram.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;

std::unique_ptr<PleTable> open_table(const std::string& gguf, PleIo mode) {
    auto t = std::make_unique<PleTable>();
    PleIoOptions io;
    io.mode = mode;
    std::string err;
    if (!t->open(gguf, err, io)) {
        std::printf("cannot open %s (%s): %s\n", gguf.c_str(), mode == PleIo::Direct ? "direct" : "mmap", err.c_str());
        return nullptr;
    }
    return t;
}
}  // namespace

int main(int argc, char** argv) {
    std::string gguf = std::getenv("STRATA_PLE_GGUF") ? std::getenv("STRATA_PLE_GGUF") : "";
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) gguf = argv[++i];
    if (gguf.empty()) { std::printf("no PLE shard (--gguf or STRATA_PLE_GGUF): skipped\n"); return 77; }

    constexpr size_t kTokens = 700;   // 11,200 rows: the reader's batch path (above its 64-row stack path)
    const size_t n = kTokens * (size_t) PLE_N_HEADS;
    std::vector<uint32_t> rows(n);
    uint64_t n_rows = 0;
    std::vector<uint8_t> raw_d(n * PLE_ROW_BYTES, 0x5a);
    std::vector<float> f_d(n * PLE_HEAD_DIM);
    int bad = 0;
    {
        auto t = open_table(gguf, PleIo::Direct);
        if (!t) return 77;
        n_rows = t->rows();
        std::mt19937 rng(20261215u);
        for (size_t i = 0; i < n; ++i) rows[i] = (uint32_t) (rng() % n_rows);
        for (size_t i = 0; i < n; i += 97) rows[i] = rows[(i * 7) % n];   // repeated rows (one page, two uses)
        rows[5] = (uint32_t) n_rows;                                     // past the table
        rows[n - 1] = 0xFFFFFFFFu;
        if (!t->gather_raw_iq4nl(rows.data(), kTokens, raw_d.data())) {
            std::printf("  *** direct gather_raw_iq4nl returned false (not IQ4_NL, or the raw path is off)\n");
            std::printf("ple_raw_direct_test: FAILED\n");
            return 1;
        }
        std::string err;
        if (!t->gather_batch(rows.data(), kTokens, f_d.data(), err)) { std::printf("direct gather_batch: %s\n", err.c_str()); return 1; }
    }
    long long diff = 0;
    std::vector<float> dec(PLE_HEAD_DIM);
    for (size_t i = 0; i < n; ++i) {
        iq4nl_dequant_row(raw_d.data() + i * PLE_ROW_BYTES, dec.data());
        if (std::memcmp(dec.data(), f_d.data() + i * PLE_HEAD_DIM, PLE_HEAD_DIM * sizeof(float)) != 0) {
            if (diff == 0) std::printf("      first row that differs: %zu (table row %u)\n", i, rows[i]);
            ++diff;
        }
    }
    std::printf("  %-56s %zu rows: %s\n", "direct raw rows decoded vs direct gather_batch", n, diff ? "*** DIFFERS ***" : "bitwise equal");
    bad += diff != 0;

    std::vector<uint8_t> raw_m(n * PLE_ROW_BYTES, 0xa5);
    {
        auto t = open_table(gguf, PleIo::Mmap);   // after the direct table is closed: never both on one file
        if (!t || !t->gather_raw_iq4nl(rows.data(), kTokens, raw_m.data())) { std::printf("mmap gather_raw_iq4nl failed\n"); return 1; }
    }
    diff = 0;
    for (size_t i = 0; i < n; ++i)
        if (rows[i] < n_rows && std::memcmp(raw_d.data() + i * PLE_ROW_BYTES, raw_m.data() + i * PLE_ROW_BYTES, PLE_ROW_BYTES) != 0) ++diff;
    std::printf("  %-56s %zu rows: %s\n", "direct raw bytes vs the mapped table's", n, diff ? "*** DIFFERS ***" : "equal");
    bad += diff != 0;
    std::printf("ple_raw_direct_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
