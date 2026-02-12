import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
import perceptron

X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    class_sep=1.4,
    flip_y=0.02
)

perceptron_results = perceptron.fit(X, y, 10)

W = perceptron_results["W"]
b = perceptron_results["b"]

perceptron_results_training_more = perceptron.fit(X, y, 10, W, b)

W_2 = perceptron_results_training_more["W"]
b_2 = perceptron_results_training_more["b"]