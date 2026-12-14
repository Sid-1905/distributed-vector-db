// [CHANGED] Refactored from manual main()/assert() in test_hnsw.cpp to GoogleTest
#include "brute_force.hpp"
#include "distance.hpp"
#include "vector_storage.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <random>
#include <vector>

using namespace vectordb;

// --- Distance Math Tests ---

TEST(DistanceTest, L2DistanceExact) {
    std::vector<float> a = {1.0f, 2.0f, 3.0f};
    std::vector<float> b = {4.0f, 5.0f, 6.0f};
    EXPECT_NEAR(l2_distance_sq(a, b), 27.0f, 1e-5f);
    EXPECT_NEAR(l2_distance_sq(a, a), 0.0f, 1e-5f);
}

TEST(DistanceTest, CosineDistanceExact) {
    std::vector<float> a = {1.0f, 2.0f, 3.0f};
    std::vector<float> neg_a = {-1.0f, -2.0f, -3.0f};
    std::vector<float> ortho1 = {1.0f, 0.0f};
    std::vector<float> ortho2 = {0.0f, 1.0f};
    std::vector<float> zero = {0.0f, 0.0f, 0.0f};

    EXPECT_NEAR(cosine_distance(ortho1, ortho2), 1.0f, 1e-5f);
    EXPECT_NEAR(cosine_distance(a, a), 0.0f, 1e-5f);
    EXPECT_NEAR(cosine_distance(a, neg_a), 2.0f, 1e-5f);
    EXPECT_NEAR(cosine_distance(a, zero), 1.0f, 1e-5f);
}

TEST(DistanceTest, DimensionMismatchThrows) {
    std::vector<float> a = {1.0f, 2.0f};
    std::vector<float> b = {1.0f, 2.0f, 3.0f};
    EXPECT_THROW(l2_distance_sq(a, b), std::invalid_argument);
    EXPECT_THROW(cosine_distance(a, b), std::invalid_argument);
}

// --- [ADDED] VectorStorage Tests ---

TEST(VectorStorageTest, InsertAndRetrieveById) {
    VectorStorage storage(3);
    std::vector<float> v1 = {1.0f, 2.0f, 3.0f};
    std::vector<float> v2 = {4.0f, 5.0f, 6.0f};

    storage.insert(1001, v1);
    storage.insert(2002, v2);

    EXPECT_EQ(storage.size(), 2u);
    EXPECT_TRUE(storage.contains(1001));
    EXPECT_FALSE(storage.contains(9999));

    auto fetched = storage.get(2002);
    ASSERT_EQ(fetched.size(), 3u);
    EXPECT_FLOAT_EQ(fetched[0], 4.0f);
    EXPECT_FLOAT_EQ(fetched[1], 5.0f);
    EXPECT_FLOAT_EQ(fetched[2], 6.0f);

    // Verify contiguous memory layout
    EXPECT_EQ(storage.get(2002).data() - storage.get(1001).data(), 3);
}

TEST(VectorStorageTest, RejectsInvalidInputs) {
    EXPECT_THROW(VectorStorage(0), std::invalid_argument);

    VectorStorage storage(3);
    std::vector<float> valid = {1.0f, 2.0f, 3.0f};
    std::vector<float> wrong_dim = {1.0f, 2.0f};

    storage.insert(10, valid);
    EXPECT_THROW(storage.insert(10, valid), std::invalid_argument);      // Duplicate ID
    EXPECT_THROW(storage.insert(11, wrong_dim), std::invalid_argument);  // Wrong dim
    EXPECT_THROW(storage.get(999), std::out_of_range);                   // Missing ID
}

// --- [ADDED] BruteForceIndex Exact Top-K Verification Tests ---

TEST(BruteForceTest, ExactTopKL2On1000Vectors) {
    constexpr std::size_t NUM_VECTORS = 1000;
    constexpr std::size_t DIM = 64;
    constexpr std::size_t K = 10;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    BruteForceIndex index(DIM, Metric::L2);
    std::vector<std::vector<float>> dataset(NUM_VECTORS, std::vector<float>(DIM));

    for (std::size_t i = 0; i < NUM_VECTORS; ++i) {
        for (std::size_t d = 0; d < DIM; ++d) {
            dataset[i][d] = dist(rng);
        }
        // Use non-sequential external IDs to verify ID mapping
        index.insert(10000 + i, dataset[i]);
    }

    std::vector<float> query(DIM);
    for (std::size_t d = 0; d < DIM; ++d) {
        query[d] = dist(rng);
    }

    // Compute ground truth via full sort
    std::vector<SearchResult> ground_truth;
    ground_truth.reserve(NUM_VECTORS);
    for (std::size_t i = 0; i < NUM_VECTORS; ++i) {
        ground_truth.push_back({10000 + i, l2_distance_sq(query, dataset[i])});
    }
    std::sort(ground_truth.begin(), ground_truth.end(),
              [](const SearchResult& a, const SearchResult& b) {
                  return a.distance < b.distance;
              });

    auto results = index.search(query, K);
    ASSERT_EQ(results.size(), K);

    for (std::size_t i = 0; i < K; ++i) {
        EXPECT_EQ(results[i].id, ground_truth[i].id);
        EXPECT_NEAR(results[i].distance, ground_truth[i].distance, 1e-5f);
    }
}

TEST(BruteForceTest, ExactTopKCosineOn1000Vectors) {
    constexpr std::size_t NUM_VECTORS = 1000;
    constexpr std::size_t DIM = 64;
    constexpr std::size_t K = 10;

    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    BruteForceIndex index(DIM, Metric::COSINE);
    std::vector<std::vector<float>> dataset(NUM_VECTORS, std::vector<float>(DIM));

    for (std::size_t i = 0; i < NUM_VECTORS; ++i) {
        for (std::size_t d = 0; d < DIM; ++d) {
            dataset[i][d] = dist(rng);
        }
        index.insert(5000 + i, dataset[i]);
    }

    std::vector<float> query(DIM);
    for (std::size_t d = 0; d < DIM; ++d) {
        query[d] = dist(rng);
    }

    std::vector<SearchResult> ground_truth;
    ground_truth.reserve(NUM_VECTORS);
    for (std::size_t i = 0; i < NUM_VECTORS; ++i) {
        ground_truth.push_back({5000 + i, cosine_distance(query, dataset[i])});
    }
    std::sort(ground_truth.begin(), ground_truth.end(),
              [](const SearchResult& a, const SearchResult& b) {
                  return a.distance < b.distance;
              });

    auto results = index.search(query, K);
    ASSERT_EQ(results.size(), K);

    for (std::size_t i = 0; i < K; ++i) {
        EXPECT_EQ(results[i].id, ground_truth[i].id);
        EXPECT_NEAR(results[i].distance, ground_truth[i].distance, 1e-5f);
    }
}

TEST(BruteForceTest, EdgeCases) {
    BruteForceIndex index(3, Metric::L2);
    std::vector<float> q = {1.0f, 0.0f, 0.0f};

    EXPECT_TRUE(index.search(q, 5).empty());
    index.insert(1, q);
    EXPECT_TRUE(index.search(q, 0).empty());
    EXPECT_EQ(index.search(q, 10).size(), 1u); // k > size()
}