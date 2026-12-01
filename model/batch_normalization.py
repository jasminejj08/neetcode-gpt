import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        

        ## transform lists into numpy arrays
        x_arr = np.array(x, dtype=float)
        gamma_arr = np.array(gamma, dtype=float)
        beta_arr = np.array(beta, dtype=float)
        running_mean_arr = np.array(running_mean, dtype=float)
        running_var_arr = np.array(running_var, dtype=float)

        print('x shape: ', x_arr.shape, 'x: ', x_arr)

        
        if training == True:
                    ## calculate batch mean and batch var
            batch_mean = np.mean(x_arr, axis=0)
            batch_var = np.mean((x_arr - batch_mean)**2, axis=0)

            x_hat = (x_arr - batch_mean) / (np.sqrt(batch_var + eps))

            ## update running_mean and running_var
            running_mean_arr = (1 - momentum) * running_mean_arr + momentum * batch_mean

            running_var_arr = (1 - momentum) * running_var_arr + momentum * batch_var


        else:
            # training == False
            ## do NOT update running values
            x_hat = (x_arr - running_mean_arr) / (np.sqrt(running_var_arr + eps))

        y = gamma_arr * x_hat + beta_arr

        return (np.round(y, 4).tolist(), np.round(running_mean_arr, 4).tolist(), np.round(running_var_arr, 4).tolist())
        # return []


        

        
