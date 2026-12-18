#include "brute_force.hpp"
#include "wal.hpp"

#include <gtest/gtest.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <system_error> // [CHANGED] Added for non-throwing error_code cleanup on Windows
#include <vector>

namespace fs = std::filesystem;
using namespace vectordb;

// Helper: Reads a trivially copyable value from a raw byte offset
template <typename T>
static T read_value(const std::vector<uint8_t>& buf, std::size_t& offset) {
    T val;
    std::memcpy(&val, buf.data() + offset, sizeof(T));
    offset += sizeof(T);
    return val;
}

TEST(WALTest, CRC32KnownVector) {
    // Standard CRC32 check value: CRC32("123456789") == 0xCBF43926
    const std::string input = "123456789";
    std::span<const uint8_t> bytes(
        reinterpret_cast<const uint8_t*>(input.data()), input.size());
    EXPECT_EQ(compute_crc32(bytes), 0xCBF43926u);
}

TEST(WALTest, ExactDiskSizeChecksumsAndSequentialLSNs) {
    const std::string wal_path = "test_mp4_100x128.wal";
    std::error_code ec; // [CHANGED] Reuse error_code for safe filesystem operations
    fs::remove(wal_path, ec); // [CHANGED] Start clean without throwing on pre-existing lock

    constexpr std::size_t NUM_VECTORS = 100;
    constexpr std::size_t DIM = 128;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::vector<float>> expected_vecs(NUM_VECTORS, std::vector<float>(DIM));

    // 1. Insert 100 vectors via BruteForceIndex with WAL enabled
    {
        BruteForceIndex index(DIM, Metric::L2, wal_path);
        for (std::size_t i = 0; i < NUM_VECTORS; ++i) {
            for (std::size_t d = 0; d < DIM; ++d) {
                expected_vecs[i][d] = dist(rng);
            }
            index.insert(1000 + i, expected_vecs[i]);
        }
        EXPECT_EQ(index.size(), NUM_VECTORS);
    }

    // 2. Verify exact deterministic byte size on disk
    //    Each record = 25B header + (128 * 4B) = 537B -> 100 records = 53,700B
    const std::size_t expected_record_size = WAL_HEADER_SIZE + (DIM * sizeof(float));
    const std::size_t expected_file_size = NUM_VECTORS * expected_record_size;
    ASSERT_TRUE(fs::exists(wal_path));
    EXPECT_EQ(fs::file_size(wal_path), expected_file_size);

    // 3. Read raw binary file back and validate every record's CRC32, LSN, and payload
    { // [CHANGED] Scoped reader so std::ifstream closes before fs::remove() on Windows
        std::ifstream in(wal_path, std::ios::binary);
        ASSERT_TRUE(in.is_open()); // [CHANGED] Guard against failed open

        std::vector<uint8_t> raw_file(expected_file_size);
        in.read(reinterpret_cast<char*>(raw_file.data()),
                static_cast<std::streamsize>(raw_file.size()));
        ASSERT_EQ(in.gcount(), static_cast<std::streamsize>(expected_file_size)); // [CHANGED] Verify full read

        std::size_t offset = 0;
        for (std::size_t i = 0; i < NUM_VECTORS; ++i) {
            uint32_t stored_crc = read_value<uint32_t>(raw_file, offset);

            // Compute CRC32 over the remaining bytes of this record
            std::size_t payload_len = expected_record_size - sizeof(uint32_t);
            std::span<const uint8_t> payload_span(raw_file.data() + offset, payload_len);
            EXPECT_EQ(stored_crc, compute_crc32(payload_span));

            uint64_t lsn = read_value<uint64_t>(raw_file, offset);
            uint8_t op = read_value<uint8_t>(raw_file, offset);
            uint64_t vec_id = read_value<uint64_t>(raw_file, offset);
            uint32_t dim = read_value<uint32_t>(raw_file, offset);

            EXPECT_EQ(lsn, i + 1); // Monotonic sequential LSN: 1, 2, ..., 100
            EXPECT_EQ(op, static_cast<uint8_t>(WALOpType::INSERT));
            EXPECT_EQ(vec_id, 1000 + i);
            EXPECT_EQ(dim, DIM);

            // Spot-check first and last float values
            std::vector<float> stored_vec(DIM);
            std::memcpy(stored_vec.data(), raw_file.data() + offset, DIM * sizeof(float));
            offset += DIM * sizeof(float);

            EXPECT_FLOAT_EQ(stored_vec.front(), expected_vecs[i].front());
            EXPECT_FLOAT_EQ(stored_vec.back(), expected_vecs[i].back());
        }

        EXPECT_EQ(offset, expected_file_size);
    } // [CHANGED] `in` destructor runs here, releasing the Windows file handle

    ec.clear(); // [CHANGED] Clear any prior error state before final cleanup
    fs::remove(wal_path, ec); // [CHANGED] Non-throwing cleanup with explicit assertion
    EXPECT_FALSE(ec) << "Failed to remove WAL file: " << ec.message(); // [CHANGED]
}
