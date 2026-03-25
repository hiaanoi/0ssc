"""Validation transforms for data preprocessing pipeline."""

import torch
import logging
from src.utils.tensor_validation import TensorValidator, sanitize_tensor

log = logging.getLogger(__name__)


class ValidateData:
    """Transform to validate Data/NAG objects for numerical issues."""
    
    def __init__(
        self,
        step_name: str = "unknown",
        check_nan: bool = True,
        check_inf: bool = True,
        check_range: bool = False,
        min_val: float = None,
        max_val: float = None,
        warn_only: bool = True,
        check_pos: bool = True,
        check_x: bool = True,
        check_y: bool = True,
        verbose: bool = True
    ):
        """
        Initialize validation transform.
        
        Args:
            step_name: Name of the processing step (for logging)
            check_nan: Check for NaN values
            check_inf: Check for Inf values
            check_range: Check if values are within expected range
            min_val: Minimum expected value
            max_val: Maximum expected value
            warn_only: If True, only log warnings instead of raising errors
            check_pos: Check 'pos' attribute
            check_x: Check 'x' attribute
            check_y: Check 'y' attribute
            verbose: Print detailed information
        """
        self.step_name = step_name
        self.check_pos = check_pos
        self.check_x = check_x
        self.check_y = check_y
        
        self.validator = TensorValidator(
            check_nan=check_nan,
            check_inf=check_inf,
            check_range=check_range,
            min_val=min_val,
            max_val=max_val,
            warn_only=warn_only,
            verbose=verbose
        )
    
    def __call__(self, data):
        """Validate data object."""
        # Check pos (coordinates)
        if self.check_pos and hasattr(data, 'pos') and data.pos is not None:
            self.validator(data.pos, name='pos', step=self.step_name)
        
        # Check x (features)
        if self.check_x and hasattr(data, 'x') and data.x is not None:
            self.validator(data.x, name='x', step=self.step_name)
        
        # Check y (labels)
        if self.check_y and hasattr(data, 'y') and data.y is not None:
            if data.y.dtype in [torch.float32, torch.float64, torch.float16]:
                self.validator(data.y, name='y', step=self.step_name)
        
        return data
    
    def __repr__(self):
        return f'{self.__class__.__name__}(step_name={self.step_name})'


class SanitizeData:
    """Transform to sanitize Data/NAG objects by fixing numerical issues."""
    
    def __init__(
        self,
        step_name: str = "sanitize",
        replace_nan: float = 0.0,
        replace_inf: float = None,
        clamp_min: float = None,
        clamp_max: float = None,
        sanitize_pos: bool = True,
        sanitize_x: bool = True,
        sanitize_y: bool = False
    ):
        """
        Initialize sanitization transform.
        
        Args:
            step_name: Name of the processing step (for logging)
            replace_nan: Value to replace NaN with (None to skip)
            replace_inf: Value to replace Inf with (None to skip)
            clamp_min: Minimum value to clamp to
            clamp_max: Maximum value to clamp to
            sanitize_pos: Sanitize 'pos' attribute
            sanitize_x: Sanitize 'x' attribute
            sanitize_y: Sanitize 'y' attribute
        """
        self.step_name = step_name
        self.replace_nan = replace_nan
        self.replace_inf = replace_inf
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.sanitize_pos = sanitize_pos
        self.sanitize_x = sanitize_x
        self.sanitize_y = sanitize_y
    
    def __call__(self, data):
        """Sanitize data object."""
        # Sanitize pos
        if self.sanitize_pos and hasattr(data, 'pos') and data.pos is not None:
            data.pos = sanitize_tensor(
                data.pos,
                replace_nan=self.replace_nan,
                replace_inf=self.replace_inf,
                clamp_min=self.clamp_min,
                clamp_max=self.clamp_max,
                name='pos',
                step=self.step_name
            )
        
        # Sanitize x
        if self.sanitize_x and hasattr(data, 'x') and data.x is not None:
            data.x = sanitize_tensor(
                data.x,
                replace_nan=self.replace_nan,
                replace_inf=self.replace_inf,
                clamp_min=self.clamp_min,
                clamp_max=self.clamp_max,
                name='x',
                step=self.step_name
            )
        
        # Sanitize y (only if float type)
        if self.sanitize_y and hasattr(data, 'y') and data.y is not None:
            if data.y.dtype in [torch.float32, torch.float64, torch.float16]:
                data.y = sanitize_tensor(
                    data.y,
                    replace_nan=self.replace_nan,
                    replace_inf=self.replace_inf,
                    clamp_min=self.clamp_min,
                    clamp_max=self.clamp_max,
                    name='y',
                    step=self.step_name
                )
        
        return data
    
    def __repr__(self):
        return f'{self.__class__.__name__}(step_name={self.step_name})'


class ValidateNAG:
    """Transform to validate NAG (Nested Adjacency Graph) objects."""
    
    def __init__(
        self,
        step_name: str = "unknown",
        check_nan: bool = True,
        check_inf: bool = True,
        warn_only: bool = True,
        check_all_levels: bool = True,
        verbose: bool = True
    ):
        """
        Initialize NAG validation transform.
        
        Args:
            step_name: Name of the processing step
            check_nan: Check for NaN values
            check_inf: Check for Inf values
            warn_only: If True, only log warnings
            check_all_levels: Check all hierarchy levels
            verbose: Print detailed information
        """
        self.step_name = step_name
        self.check_all_levels = check_all_levels
        
        self.validator = TensorValidator(
            check_nan=check_nan,
            check_inf=check_inf,
            check_range=False,
            warn_only=warn_only,
            verbose=verbose
        )
    
    def __call__(self, nag):
        """Validate NAG object."""
        # Check if it's a NAG or regular Data
        if hasattr(nag, 'num_levels'):
            # It's a NAG - check all levels
            for level in range(nag.num_levels):
                level_data = nag[level]
                self._validate_data(level_data, level)
        else:
            # It's regular Data
            self._validate_data(nag, level=0)
        
        return nag
    
    def _validate_data(self, data, level):
        """Validate a single Data object."""
        level_name = f"level_{level}"
        
        # Check pos
        if hasattr(data, 'pos') and data.pos is not None:
            self.validator(data.pos, name=f'{level_name}.pos', step=self.step_name)
        
        # Check x
        if hasattr(data, 'x') and data.x is not None:
            self.validator(data.x, name=f'{level_name}.x', step=self.step_name)
        
        # Check y
        if hasattr(data, 'y') and data.y is not None:
            if data.y.dtype in [torch.float32, torch.float64, torch.float16]:
                self.validator(data.y, name=f'{level_name}.y', step=self.step_name)
    
    def __repr__(self):
        return f'{self.__class__.__name__}(step_name={self.step_name})'
