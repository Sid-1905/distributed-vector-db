#pragma once 

#include <cstdint>
#include <fstream>
#include <span>
#include <string>

namespace vectordb {

enum class WALOpType : uint8_t {
    INSERT = 1,
    DELETE = 2
};

constexpr std::size_t WAL_HEADER_SIZE = 25;

uint32_t compute_crc32(std::span<const uint8_t> data);

class WALWriter {
public: 

    explicit WALWriter(const std::string& file_path, uint64_t starting_lsn = 1);
    ~WALWriter();

    uint64_t append_insert(uint64_t vector_id, std::span<const float> vec);

    void flush_and_sync();

    uint64_t current_lsn() const { return next_lsn_ - 1; }
    const std::string& file_path() const { return file_path_; }

private: 
    std::string file_path_;
    std::ofstream file_;
    uint64_t next_lsn_;
};

}