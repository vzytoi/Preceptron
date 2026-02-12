#pragma once

#include <pybind11/pybind11.h>
#include "Vec.h"

template<int N>
pybind11::list from_vec(const Vec<N>& v) {
    pybind11::list out;
    for (int i = 0; i < N; ++i) {
        out.append(v[i]);
    }
    return out;
}
