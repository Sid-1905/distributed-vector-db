#include "distance.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>


namespace vectordb {

float l2_distance_sq(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimensions must match for L2 distance");
    }
    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

float cosine_distance(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimensions must match for Cosine distance");
    }

    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 1.0f;
    }

    float similarity = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
    similarity = std::clamp(similarity, -1.0f, 1.0f);

    return 1.0f - similarity;
}

}