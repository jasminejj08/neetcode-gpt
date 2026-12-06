import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.

        stats = []
        # layer_n = 0

        # with torch.no_grad():
        #     ## go through each layer (a module in pytorch) in the network and pass input through it 
        #     for module in model.children():
        #         x = module(x)

        #         ## if that layer is a linear layer (nn.Linear), then get the stats and append them
        #         if isinstance(module, nn.Linear):
        #             ## get mean, std, dead_fraction
        #             mean = round(x.mean().item(), 4)
        #             std = round(x.std().item(), 4)

        #             ## for dead_fraction
        #             ## edge case for if we have a batch (x.dim() = 2, (batch,features)) or just a sample (x.shape = (features,))

        #             ## for batching
        #             if x.dim() >= 2:
        #                 ## get the number of neurons (cols) that output 1/0 = T/F
        #                 zero_neurons = (x <= 0).all(dim=0)
        #                 ## convert into float, take the mean and extract the python number from the tensor obj
        #                 zero_neurons = zero_neurons.float().mean().item()

        #                 ## round and return
        #                 dead_fraction = round(zero_neurons, 4)
                    
        #             else:
        #                 ## for a single sample
        #                 dead_fraction = round((x <= 0).float().mean().item(), 4)                    

        #             stats.append({'mean': mean, 'std': std, 'dead_fraction': dead_fraction})

        
        ## forward hook version

        def hook(module, input, output):
            print(type(module).__name__, output.shape)
            
            if isinstance(module, nn.Linear):
                mean = round(output.mean().item(), 4)
                std = round(output.std().item(), 4)

                if output.dim() >= 2:
                    dead_frac = round((output <= 0).all(dim=0).float().mean().item(), 4)
                else:
                    dead_frac = round((output <= 0).float().mean().item(), 4)
                
                stats.append({'mean': mean, 'std': std, 'dead_fraction': dead_frac})

        
        handles = []

        for m in model.children():
            handles.append(m.register_forward_hook(hook))
        
        with torch.no_grad():
            model(x)

        for h in handles:
            h.remove()
        


        return stats

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.

        model.zero_grad() ## resetting gradients
        
        ## forward pass
        output = model(x)

        ## calculate loss
        loss = nn.MSELoss()(output, y)

        ## backpropagate
        loss.backward()

        results = []
        
        ## calculate stats during backprop
        for module in model.children():
            if isinstance(module, nn.Linear):
                grad = module.weight.grad
                mean = round(grad.mean().item(), 4)
                std = round(grad.std().item(), 4)
                ## newer version
                norm = round(grad.norm().item(), 4)

                results.append({'mean' : mean, 'std': std, 'norm': norm})
        
        return results



        ## return list of dicts, one per Linear layer

        pass

    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)

        if any(layer['dead_fraction'] > 0.5 for layer in activation_stats):
            return 'dead_neurons'
        if any(layer['norm'] > 1000 for layer in gradient_stats):
            return 'exploding_gradients'
        if gradient_stats[-1]['norm'] < 1e-5:
            return 'vanishing_gradients'
        if any(layer['std'] > 10.0 for layer in activation_stats):
            return 'exploding_gradients'
        if any(layer['std'] < 0.1 for layer in activation_stats):
            return 'vanishing_gradients'


        return 'healthy'
