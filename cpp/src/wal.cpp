#include "wal.hpp"
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace vectordb {

template <typename T>
static void append_bytes(std::vector<uint8_t>& buf, const T& value) {
    const auto* raw = reinterpret_cast<const uint8_t*>(&value);
    buf.insert(buf.end(), raw, raw + sizeof(T));
}

uint32_t compute_crc32(std::span<const uint8_t> data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (uint8_t byte : data) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            if (crc & 1u) {
                crc = (crc >> 1) ^ 0xEDB88320u;
            } else {
                crc >>= 1;
            }
        }
    }
    return ~crc;
}

WALWriter::WALWriter(const std::string& file_path, uint64_t starting_lsn)
    : file_path_(file_path), next_lsn_(starting_lsn) {
    file_.open(file_path_, std::ios::binary | std::ios::app);
    if (!file_.is_open()) {
        throw std::runtime_error("Failed to open WAL file: " + file_path_);
    }
}

WALWriter::~WALWriter() {
    if (file_.is_open()) {
        file_.flush();
        file_.close();
    }
}

uint64_t WALWriter::append_insert(uint64_t vector_id, std::span<const float>vec) {
    uint64_t lsn = next_lsn_++;
    uint8_t op = static_cast<uint8_t>(WALOpType::INSERT);
    uint32_t dim = static_cast<uint32_t>(vec.size());

    std::vector<uint8_t> payload;
    payload.reserve((WAL_HEADER_SIZE - sizeof(uint32_t)) + vec.size_bytes());

    append_bytes(payload, lsn);
    append_bytes(payload, op);
    append_bytes(payload, vector_id);
    append_bytes(payload, dim);

    const auto* float_bytes = reinterpret_cast<const uint8_t*>(vec.data());
    payload.insert(payload.end(), float_bytes, float_bytes + vec.size_bytes());

    uint32_t crc = compute_crc32(payload);

    file_.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
    file_.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));

    if (!file_.good()) {
        throw std::runtime_error("Failed to write record to WAL file");
    }

    flush_and_sync();
    return lsn;
}

void WALWriter::flush_and_sync() {
    file_.flush();

#ifdef _WIN32
    int fd = _open(file_path_.c_str(), _O_RDONLY | _O_BINARY);
    if (fd != -1) {
        _commit(fd);
        _close(fd);
    }
#else
    int fd = ::open(file_path_.c_str(), O_RDONLY);
    if (fd != -1) {
        ::fsync(fd);
        ::close(fd);
    }
#endif
}
}