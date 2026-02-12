#pragma once

#include <array>

template<int N>
struct Vec {
    std::array<double, N> d{};

    double& operator[](int i) {return d[i];}
    double operator[](int i) const {return d[i];}

    double operator*(const Vec<N>& u) {
        double r = 0.0;
        for(int i = 0; i < N; ++i) 
            r += u[i] * d[i];

        return r;
    }

    Vec<N> operator+(const Vec<N>& u) {
        Vec<N> r;
        for(int i = 0; i < N; i++)
            r[i] = d[i] + u[i];

        return r;
    }

    bool operator==(const Vec<N>& u) {
        for(int i = 0; i < N; i++) {
            if (d[i] != u[i]) {
                return false;
            }
        }

        return true;
    }

    bool operator!=(const Vec<N>& u) {
        return !(*this == u);
    }
};

template<int N>
Vec<N> operator*(double x, const Vec<N> &v) {
    Vec<N> r;       

    for(int i = 0; i < N; i++) 
        r[i] = v[i] * x;

    return r;
}