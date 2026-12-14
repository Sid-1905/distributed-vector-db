#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vectordb {

class VectorStorage {
public: 
    explicit VectorStorage(std::size_t dim) : dim_(dim){
        if (dim_ == 0) {
            throw std::invalid_argument("Vector dimension must be greater than 0");
        }
    }

    std::size_t insert(uint64_t id, std::span<const float> vec) {
        if (vec.size() != dim_){
            throw std::invalid_argument("Vector dimension mismatch on insert");
        }
        if (id_to_offset_.contains(id)) {
            throw std::invalid_argument("Duplicate vector ID");
        }

        std::size_t slot = ids_.size();
        std::size_t offset = data_.size();

        data_.insert(data_.end(), vec.begin(), vec.end());
        ids_.push_back(id);
        id_to_offset_[id] = offset;

        return slot;
    }

    std::span<const float> get(uint64_t id) const {
        auto it = id_to_offset_.find(id);
        if (it == id_to_offset_.end()) {
            throw std::out_of_range("Vector ID not found");
        }
        return std::span<const float>(data_.data() + it->second, dim_);
    }

    std::span<const float> get_by_slot(std::size_t slot) const {
        if (slot >= ids_.size()) {
            throw std::out_of_range("Slot index out of range");
        }
        return std::span<const float>(data_.data() + (slot * dim_), dim_);
    }

    uint64_t get_id(std::size_t slot) const {
        if (slot >= ids_.size()) {
            throw std::out_of_range("Slot index out of range");
        }
        return ids_[slot];
    }

    bool contains(uint64_t id) const {
        return id_to_offset_.contains(id);
    }

    void reserve(std::size_t num_vectors) {
        data_.reserve(num_vectors * dim_);
        ids_.reserve(num_vectors);
        id_to_offset_.reserve(num_vectors);
    }

    std::size_t size() const { return ids_.size(); }
    std::size_t dim() const { return dim_; }
    const float* raw_data() const { return data_.data(); }

private:
    std::size_t dim_;
    std::vector<float> data_;
    std::vector<uint64_t> ids_;
    std::unordered_map<uint64_t, std::size_t> id_to_offset_;
};
}