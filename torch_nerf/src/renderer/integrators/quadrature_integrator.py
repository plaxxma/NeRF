"""
Integrator implementing quadrature rule.
"""

from typing import Tuple
from typeguard import typechecked

from jaxtyping import Float, jaxtyped
import torch
from torch_nerf.src.renderer.integrators.integrator_base import IntegratorBase


class QuadratureIntegrator(IntegratorBase):
    """
    Numerical integrator which approximates integral using quadrature.
    """

    @jaxtyped
    @typechecked
    def integrate_along_rays(
        self,
        sigma: Float[torch.Tensor, "num_ray num_sample"],
        radiance: Float[torch.Tensor, "num_ray num_sample 3"],
        delta: Float[torch.Tensor, "num_ray num_sample"],
    ) -> Tuple[Float[torch.Tensor, "num_ray 3"], Float[torch.Tensor, "num_ray num_sample"]]:
        """
        Computes quadrature rule to approximate integral involving in volume rendering.
        Pixel colors are computed as weighted sums of radiance values collected along rays.

        For details on the quadrature rule, refer to 'Optical models for
        direct volume rendering (IEEE Transactions on Visualization and Computer Graphics 1995)'.

        Args:
            sigma: Density values sampled along rays.
            radiance: Radiance values sampled along rays.
            delta: Distance between adjacent samples along rays.

        Returns:
            rgbs: Pixel colors computed by evaluating the volume rendering equation.
            weights: Weights used to determine the contribution of each sample to the final pixel color.
                A weight at a sample point is defined as a product of transmittance and opacity,
                where opacity (alpha) is defined as 1 - exp(-sigma * delta).
        """
        # TODO
        # HINT: Look up the documentation of 'torch.cumsum'.
        # Task 3: Implement volume rendering equation
        # C(r) = sum_i T_i * (1 - exp(-sigma_i * delta_i)) * c_i
        # where T_i = exp(-sum_{j<i} sigma_j * delta_j)
        
        # Step 1: Compute alpha (opacity) = 1 - exp(-sigma * delta)
        # alpha_i = 1 - exp(-sigma_i * delta_i)
        alpha = 1.0 - torch.exp(-sigma * delta)  # [num_ray, num_sample]
        
        # Step 2: Compute transmittance T_i = exp(-sum_{j<i} sigma_j * delta_j)
        # We need EXCLUSIVE cumsum (T_1 = 1, not including current sample)
        # cumsum gives inclusive sum, so we need to shift by 1
        
        # Compute cumulative sum: sum_{j<=i} sigma_j * delta_j
        cumsum_sigma_delta = torch.cumsum(sigma * delta, dim=1)  # [num_ray, num_sample]
        
        # Shift to get exclusive cumsum: prepend 0 and remove last element
        # T_i = exp(-sum_{j<i} sigma_j * delta_j)
        zeros = torch.zeros_like(cumsum_sigma_delta[:, :1])  # [num_ray, 1]
        cumsum_exclusive = torch.cat([zeros, cumsum_sigma_delta[:, :-1]], dim=1)  # [num_ray, num_sample]
        
        T = torch.exp(-cumsum_exclusive)  # [num_ray, num_sample]
        
        # Step 3: Compute weights = T_i * alpha_i
        weights = T * alpha  # [num_ray, num_sample]
        
        # Step 4: Compute final RGB as weighted sum
        # C(r) = sum_i weights_i * c_i
        # weights: [num_ray, num_sample] -> [num_ray, num_sample, 1] for broadcasting
        # radiance: [num_ray, num_sample, 3]
        rgbs = torch.sum(weights[..., None] * radiance, dim=1)  # [num_ray, 3]
        
        return rgbs, weights
