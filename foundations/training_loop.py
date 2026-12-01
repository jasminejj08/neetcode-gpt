import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))
        
        n_samples, n_features = X.shape
        print('x shape: ', X.shape)
        print('n_samples: ', n_samples, 'n_features: ', n_features)

        w = np.zeros(n_features)
        print('w: ', w, 'w.shape: ', w.shape)
        b = 0.0

        while epochs > 0:

            y_hat = X @ w + b

            n = n_samples


            L = (1/n) * np.sum((y_hat - y)**2)


            ## calculate gradients

            w_grad = (2/n) * X.T @ (y_hat - y)

            b_grad = (2/n) * np.sum(y_hat - y)

            ## update weights and bias
            w = w - lr * w_grad
            b = b - lr * b_grad
            

            epochs -= 1

        return (np.round(w, 5), np.round(b, 5))
