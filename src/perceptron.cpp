#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "Vec.h"
#include <array>
#include <cmath>
#include <vector>

constexpr int N = 2;

template<int N>
struct PData {
    Vec<N> W;
    double b;
};

template<int N>
struct Perceptron {
    Vec<N> W;
    double theta = 0.0;
    double b;
    double eta = 1.0;

    /*
        Paramètres
            theta_: défini le seuil d'activation
            eta_: taux d'apprentissage
            W_init: valeur par défaut des poids. si non précisé alors ceux-ci sont initialisés à 0.
            ceci peut être utilie pour reprendre un entrainement déjà commencé.
            b_init: cf W_init mais avec le biais
    */
    Perceptron(double theta_, double eta_, const Vec<N>& W_init = Vec<N>{}, double b_init = 0.0)
        : W(W_init), theta(theta_), b(b_init), eta(eta_) {}

    /*
        Fonction d'activation
    */
    inline double H(double z) {
        return std::tanh(z);
    }

    /*
        Entrainement du perceptron
    */
    PData<N> fit_(const std::vector<Vec<N>>& X, const std::vector<int>& y, int epochs = 10) {
        while(epochs--) {
            for(int i = 0; i < static_cast<int>(X.size()); i++) {
                int yp = H((W * X[i] + b) - theta) >= 0.0 ? 1 : 0;
                if (yp != y[i]) {
                    int err = y[i] - yp; // -1, 0, +1
                    W = W + (err * eta) * X[i];
                    b = b + err * eta;
                }
            }
        }

        return {W, b};
    }
};

pybind11::dict fit(pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast> X_arr,
                   pybind11::array_t<int, pybind11::array::c_style | pybind11::array::forcecast> y_arr,
                   int epochs = 10,
                   pybind11::object W_init = pybind11::none(),
                   double b_init = 0.0) {
    auto X_view = X_arr.unchecked<2>();
    auto yv = y_arr.unchecked<1>();
    std::vector<Vec<N>> X_data;
    X_data.reserve(X_arr.shape(0));
    for (pybind11::ssize_t i = 0; i < X_arr.shape(0); ++i) {
        Vec<N> x;
        for (int j = 0; j < N; ++j)
            x[j] = X_view(i, j);
        X_data.push_back(x);
    }

    std::vector<int> y;
    y.reserve(y_arr.shape(0));
    for (pybind11::ssize_t i = 0; i < y_arr.shape(0); ++i)
        y.push_back(yv(i));

    Vec<N> W0;
    if (!W_init.is_none()) {
        auto w_seq = pybind11::cast<pybind11::sequence>(W_init);
        for (int i = 0; i < N; ++i)
            W0[i] = pybind11::cast<double>(w_seq[i]);
    }
    Perceptron<N> model(0.0, 1.0, W0, b_init);

    PData<N> result = model.fit_(X_data, y, epochs);

    pybind11::list w;
    for (int i = 0; i < N; ++i)
        w.append(result.W[i]);

    pybind11::dict out;
    out["W"] = w;
    out["b"] = result.b;
    return out;
}

PYBIND11_MODULE(perceptron, m) {
    m.doc() = "Perceptron module in C++";
    m.def("fit", &fit,
          pybind11::arg("X"),
          pybind11::arg("y"),
          pybind11::arg("epochs") = 10,
          pybind11::arg("W_init") = pybind11::none(),
          pybind11::arg("b_init") = 0.0,
          "Returns perceptron weights W and bias b");
}
