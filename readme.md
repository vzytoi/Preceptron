# Perceptron

The perceptron is the ancestor of modern neural networks. It is a linear classifier that separates data into two classes by learning a weight vector W and a bias b.

The perception compute a linear combination of the input features: f(x) = W.x + b
Then applies a threshold function y=1 if f(x)>=0 otherwise 0

This correspond to a linear decision boundary: a line in 2d, a plane in 3d and more generally a hyperplane in higher dimensions.

Here is a simple usage of the library

```python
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
```

<div align="center">
      <img src="docs/images/classif.png" height="350px" />
</div>
