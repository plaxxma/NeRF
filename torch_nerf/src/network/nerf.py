"""
Pytorch implementation of MLP used in NeRF (ECCV 2020).
"""

from typing import Tuple
from typeguard import typechecked

from jaxtyping import Float, jaxtyped
import torch
import torch.nn as nn


class NeRF(nn.Module):
    """
    A multi-layer perceptron (MLP) used for learning neural radiance fields.

    For architecture details, please refer to 'NeRF: Representing Scenes as
    Neural Radiance Fields for View Synthesis (ECCV 2020, Best paper honorable mention)'.

    Attributes:
        pos_dim (int): Dimensionality of coordinate vectors of sample points.
        view_dir_dim (int): Dimensionality of view direction vectors.
        feat_dim (int): Dimensionality of feature vector within forward propagation.
    """

    def __init__(
        self,
        pos_dim: int,
        view_dir_dim: int,
        feat_dim: int = 256,
    ) -> None:
        """
        Constructor of class 'NeRF'.
        """
        super().__init__()

        # TODO
        # Task 1: Implement NeRF MLP architecture
        # Network structure from paper:
        # - 8 FC layers for position encoding (with skip connection at layer 4)
        # - 1 FC layer for density (sigma) head
        # - Additional layers for view direction and RGB output
        
        self.pos_dim = pos_dim
        self.view_dir_dim = view_dir_dim
        self.feat_dim = feat_dim
        
        # Position encoding branch (8 layers with skip at layer 4)
        # Layer 0: input -> feat_dim
        self.fc_pos_0 = nn.Linear(pos_dim, feat_dim)
        
        # Layers 1-3: feat_dim -> feat_dim
        self.fc_pos_1 = nn.Linear(feat_dim, feat_dim)
        self.fc_pos_2 = nn.Linear(feat_dim, feat_dim)
        self.fc_pos_3 = nn.Linear(feat_dim, feat_dim)
        
        # Layer 4: feat_dim + pos_dim (skip connection) -> feat_dim
        self.fc_pos_4 = nn.Linear(feat_dim + pos_dim, feat_dim)
        
        # Layers 5-7: feat_dim -> feat_dim
        self.fc_pos_5 = nn.Linear(feat_dim, feat_dim)
        self.fc_pos_6 = nn.Linear(feat_dim, feat_dim)
        self.fc_pos_7 = nn.Linear(feat_dim, feat_dim)
        
        # Density head (sigma) - position only, no view direction
        self.fc_sigma = nn.Linear(feat_dim, 1)
        
        # Feature layer before combining with view direction
        self.fc_feat = nn.Linear(feat_dim, feat_dim)
        
        # View direction branch
        # Combine feature with view direction encoding
        self.fc_view = nn.Linear(feat_dim + view_dir_dim, feat_dim // 2)
        
        # RGB head
        self.fc_rgb = nn.Linear(feat_dim // 2, 3)
        
        # Activation functions
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    @jaxtyped
    @typechecked
    def forward(
        self,
        pos: Float[torch.Tensor, "num_sample pos_dim"],
        view_dir: Float[torch.Tensor, "num_sample view_dir_dim"],
    ) -> Tuple[Float[torch.Tensor, "num_sample 1"], Float[torch.Tensor, "num_sample 3"]]:
        """
        Predicts color and density.

        Given sample point coordinates and view directions,
        predict the corresponding radiance (RGB) and density (sigma).

        Args:
            pos: The positional encodings of sample points coordinates on rays.
            view_dir: The positional encodings of ray directions.

        Returns:
            sigma: The density predictions evaluated at the given sample points.
            radiance: The radiance predictions evaluated at the given sample points.
        """

        # TODO
        # Task 1: Implement forward pass
        # Position encoding branch (8 layers with skip connection at layer 4)
        
        # Layers 0-3
        h = self.relu(self.fc_pos_0(pos))
        h = self.relu(self.fc_pos_1(h))
        h = self.relu(self.fc_pos_2(h))
        h = self.relu(self.fc_pos_3(h))
        
        # Layer 4 with skip connection: concatenate original position encoding
        h = torch.cat([h, pos], dim=-1)
        h = self.relu(self.fc_pos_4(h))
        
        # Layers 5-7
        h = self.relu(self.fc_pos_5(h))
        h = self.relu(self.fc_pos_6(h))
        h = self.relu(self.fc_pos_7(h))
        
        # Density head (sigma) - ReLU activation to ensure sigma >= 0
        sigma = self.relu(self.fc_sigma(h))  # [num_sample, 1]
        
        # Feature for RGB prediction
        feat = self.fc_feat(h)
        
        # Combine feature with view direction encoding
        h_view = torch.cat([feat, view_dir], dim=-1)
        h_view = self.relu(self.fc_view(h_view))
        
        # RGB head - sigmoid activation to ensure RGB in [0, 1]
        radiance = self.sigmoid(self.fc_rgb(h_view))  # [num_sample, 3]
        
        return sigma, radiance
