#pragma once
#include <cstddef>
#include <span>

namespace vectordb {

enum class Metric {
    L2,
    COSINE
};

float l2_distance_sq(std::span<const float> a, std::span<const float> b);
float cosine_distance(std::span<const float> a, std::span<const float> b);
}

