#include "brute_force.hpp"
#include "distance.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <span>
#include <stdexcept>
#include <string>

#ifdef __MINGW32__
template std::__cxx11::basic_string<char>::basic_string(std::__cxx11::basic_string<char>&&);
#endif

namespace nb = nanobind;
using namespace vectordb;

static std::span<const float> to_float_span(const nb::ndarray<nb::device::cpu>& arr) {
    if (arr.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("Expected a float32 NumPy array");
    }
    if (arr.ndim() != 1) {
        throw std::invalid_argument("Expected a 1D NumPy array");
    }
    if (arr.shape(0) > 1 && arr.stride(0) != 1) {
        throw std::invalid_argument("Array must be contiguous (use np.ascontiguousarray)");
    }

    const float* raw_ptr = static_cast<const float*>(arr.data());
    return std::span<const float>(raw_ptr, arr.shape(0));
}

NB_MODULE(_vectordb_core, m) {
    m.doc() = "C++20 vector database core bindings";

    nb::enum_<Metric>(m, "Metric")
        .value("L2", Metric::L2)
        .value("COSINE", Metric::COSINE);

    nb::class_<SearchResult>(m, "SearchResult")
        .def_ro("id", &SearchResult::id)
        .def_ro("distance", &SearchResult::distance)
        .def("__repr__", [](const SearchResult& r) {
            return "SearchResult(id=" + std::to_string(r.id) +
                   ", distance=" + std::to_string(r.distance) + ")";
        });

    nb::class_<BruteForceIndex>(m, "BruteForceIndex")
        .def(nb::init<std::size_t, Metric>(),
             nb::arg("dim"),
             nb::arg("metric") = Metric::L2)
        .def("insert", [](BruteForceIndex& self, uint64_t id, nb::ndarray<nb::device::cpu> vec) {
            std::span<const float> span = to_float_span(vec);
            nb::gil_scoped_release release;
            self.insert(id, span);
        }, nb::arg("id"), nb::arg("vec"))
        .def("search", [](const BruteForceIndex& self, nb::ndarray<nb::device::cpu> query, std::size_t k) {
            std::span<const float> span = to_float_span(query);
            nb::gil_scoped_release release;
            return self.search(span, k);
        }, nb::arg("query"), nb::arg("k"))
        .def("size", &BruteForceIndex::size)
        .def("__len__", &BruteForceIndex::size);
}