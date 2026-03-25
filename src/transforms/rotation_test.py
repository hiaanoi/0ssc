import torch
import numpy as np
from typing import List, Union, Optional, Tuple
from src.data import NAG
from src.transforms import Transform
from src.utils.geometry import rodrigues_rotation_matrix


__all__ = [
    'FixedAxisRotation', 'RotationRobustnessTester'
]


class FixedAxisRotation(Transform):
    """
    Apply a fixed rotation around a specified axis to test rotation robustness.
    
    :param axis: str or list
        Axis to rotate around. Can be 'x', 'y', 'z' or a 3D vector.
    :param angle: float
        Rotation angle in degrees.
    """
    
    _IN_TYPE = NAG
    _OUT_TYPE = NAG
    
    def __init__(self, axis: Union[str, List[float]], angle: float):
        if isinstance(axis, str):
            if axis.lower() == 'x':
                self.axis = torch.tensor([1.0, 0.0, 0.0])
            elif axis.lower() == 'y':
                self.axis = torch.tensor([0.0, 1.0, 0.0])
            elif axis.lower() == 'z':
                self.axis = torch.tensor([0.0, 0.0, 1.0])
            else:
                raise ValueError(f"Unknown axis: {axis}. Use 'x', 'y', 'z' or provide a vector.")
        else:
            self.axis = torch.tensor(axis, dtype=torch.float32)
            self.axis = self.axis / self.axis.norm()
        
        self.angle = float(angle)
    
    def _process(self, nag):
        device = nag.device
        axis = self.axis.to(device)
        angle_rad = torch.tensor(self.angle * np.pi / 180.0, device=device)
        
        # Compute rotation matrix
        R = rodrigues_rotation_matrix(axis, angle_rad)
        
        # Apply rotation to all levels
        for i_level in range(nag.num_levels):
            nag[i_level].pos = nag[i_level].pos @ R.T
            
            # Rotate normals if they exist
            for k in ['normal', 'mean_normal']:
                if getattr(nag[i_level], k, None) is not None:
                    nag[i_level][k] = self._rotate_normal(nag[i_level][k], R)
            
            # Update edge attributes if they exist
            if getattr(nag[i_level], 'edge_attr', None) is not None:
                edge_attr = nag[i_level].edge_attr
                # Handle edge features that depend on positions
                if edge_attr.shape[1] >= 3:  # Assuming first 3 features are position-related
                    edge_attr[:, :3] = (edge_attr[:, :3].float() @ R.T).to(edge_attr.dtype)
                nag[i_level].edge_attr = edge_attr
        
        return nag
    
    @staticmethod
    def _rotate_normal(normal, R):
        dtype = normal.dtype
        normal = (normal.float() @ R.T).to(dtype)
        normal[normal[:, 2] < 0] *= -1
        return normal


class RotationRobustnessTester:
    """
    Utility class to perform rotation robustness testing.
    This class helps apply multiple rotations to the same data and collect
    metrics for comparison.
    """
    
    def __init__(
        self, 
        axes: List[str] = ['z'],
        angles: List[float] = [0, 30, 60, 90, 120, 150, 180],
        device: str = 'cuda'
    ):
        self.axes = axes
        self.angles = angles
        self.device = device
        self.rotation_transforms = []
        
        # Generate all rotation combinations
        for axis in axes:
            for angle in angles:
                self.rotation_transforms.append(FixedAxisRotation(axis, angle))
    
    def get_rotation_configs(self) -> List[Tuple[str, float]]:
        """Get all rotation configurations for reporting."""
        configs = [('none', 0)]
        
        for axis in self.axes:
            for angle in self.angles:
                configs.append((axis, angle))
        
        return configs
    
    def apply_rotation(self, data: NAG, axis: str = 'none', angle: float = 0) -> NAG:
        """Apply a specific rotation to the data."""
        if axis == 'none' or angle == 0:
            return data.clone()
        
        transform = FixedAxisRotation(axis, angle)
        return transform(data.clone())
    
    def apply_all_rotations(self, original_data: NAG) -> List[Tuple[str, float, NAG]]:
        """
        Apply all rotations to original data.
        
        :param original_data: NAG
            Original (unrotated) data
        :return: List of tuples (axis, angle, rotated_data)
        """
        rotated_versions = []
        
        # Add original (unrotated) version
        rotated_versions.append(('none', 0, original_data.clone()))
        
        # Apply all rotations
        for axis in self.axes:
            for angle in self.angles:
                rotated_data = self.apply_rotation(original_data, axis, angle)
                rotated_versions.append((axis, angle, rotated_data))
        
        return rotated_versions