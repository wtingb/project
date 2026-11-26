# problem_evox.py (new or modified)
import torch
import evox
from evox.core import Problem

import MO.losses as losses

class AdversarialProblemEvox(Problem):
    def __init__(self, original_image, surrogate_model, true_class, device='cuda', epsilon=16/255):
        super().__init__()
        # Ensure data is on the GPU.
        self.original_image = original_image
        self.surrogate_model = surrogate_model
        self.true_class = true_class
        self.epsilon = epsilon
        self.device = device
        
        # [Key fix 1] Parse C, H, and W correctly while ignoring the batch dimension.
        # original_image is usually (1, 3, 224, 224).
        if self.original_image.ndim == 4:
             _, self.C, self.H, self.W = self.original_image.shape
        else:
             self.C, self.H, self.W = self.original_image.shape

    def evaluate(self, X: torch.Tensor):
        # X: (Pop_Size, Num_Variables)
        # Note: StdWorkflow/the algorithm may maintain population X on the CPU;
        # explicitly move it to the same device as original_image here.

        # Get the population size N.
        N = X.shape[0]

        # Force the shape to (N, C, H, W).
        noise_batch = X.view(N, self.C, self.H, self.W)

        # Generate adversarial samples: (1, 3, 224, 224) + (N, 3, 224, 224) -> (N, 3, 224, 224).
        adv_batch = self.original_image + noise_batch
        
        # Apply the physical constraint.
        adv_batch = torch.clamp(adv_batch, 0.0, 1.0)

        # Compute losses for the batch.
        with torch.no_grad():
            # Ensure losses returns a one-dimensional tensor of shape (N,).
            cam_losses = losses.get_mse_loss(adv_batch, self.original_image)
            # print(cam_losses.shape)
            adv_losses = losses.get_batch_adversarial_loss(adv_batch, self.surrogate_model, self.true_class)
        
        # Stack results -> (N, 2).
        # Use flatten() to ensure one-dimensional inputs and avoid potential dimension issues.
        fitness = torch.stack([cam_losses.flatten(), adv_losses.flatten()], dim=1)
        # print(f'fitness shape{fitness.shape}')
        
        return fitness
