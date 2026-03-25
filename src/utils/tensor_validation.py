"""Tensor validation utilities for detecting numerical issues (NaN, Inf, abnormal ranges)."""

import torch
import logging
from typing import Optional, Union, Tuple

log = logging.getLogger(__name__)


class TensorValidator:
    """Utility class for validating tensor values during data processing and training."""
    
    def __init__(
        self,
        check_nan: bool = True,
        check_inf: bool = True,
        check_range: bool = True,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        warn_only: bool = False,
        verbose: bool = True
    ):
        """
        Initialize tensor validator.
        
        Args:
            check_nan: Check for NaN values
            check_inf: Check for Inf values
            check_range: Check if values are within expected range
            min_val: Minimum expected value (if check_range=True)
            max_val: Maximum expected value (if check_range=True)
            warn_only: If True, only log warnings instead of raising errors
            verbose: If True, print detailed information about issues
        """
        self.check_nan = check_nan
        self.check_inf = check_inf
        self.check_range = check_range
        self.min_val = min_val
        self.max_val = max_val
        self.warn_only = warn_only
        self.verbose = verbose
    
    def validate(
        self,
        tensor: torch.Tensor,
        name: str = "tensor",
        step: str = "unknown"
    ) -> Tuple[bool, str]:
        """
        Validate a tensor for numerical issues.
        
        Args:
            tensor: Tensor to validate
            name: Name of the tensor (for logging)
            step: Processing step name (for logging)
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if tensor is None:
            return True, ""
        
        issues = []
        
        # Check for NaN
        if self.check_nan:
            nan_mask = torch.isnan(tensor)
            if nan_mask.any():
                nan_count = nan_mask.sum().item()
                nan_ratio = nan_count / tensor.numel()
                issues.append(
                    f"NaN detected: {nan_count}/{tensor.numel()} "
                    f"({nan_ratio*100:.2f}%) values are NaN"
                )
        
        # Check for Inf
        if self.check_inf:
            inf_mask = torch.isinf(tensor)
            if inf_mask.any():
                inf_count = inf_mask.sum().item()
                inf_ratio = inf_count / tensor.numel()
                pos_inf = torch.isposinf(tensor).sum().item()
                neg_inf = torch.isneginf(tensor).sum().item()
                issues.append(
                    f"Inf detected: {inf_count}/{tensor.numel()} "
                    f"({inf_ratio*100:.2f}%) values are Inf "
                    f"(+Inf: {pos_inf}, -Inf: {neg_inf})"
                )
        
        # Check range
        if self.check_range and (self.min_val is not None or self.max_val is not None):
            # Only check finite values
            finite_mask = torch.isfinite(tensor)
            if finite_mask.any():
                finite_vals = tensor[finite_mask]
                actual_min = finite_vals.min().item()
                actual_max = finite_vals.max().item()
                
                if self.min_val is not None and actual_min < self.min_val:
                    issues.append(
                        f"Range violation: min value {actual_min:.6f} < "
                        f"expected min {self.min_val}"
                    )
                
                if self.max_val is not None and actual_max > self.max_val:
                    issues.append(
                        f"Range violation: max value {actual_max:.6f} > "
                        f"expected max {self.max_val}"
                    )
        
        # Report issues
        if issues:
            error_msg = (
                f"\n{'='*60}\n"
                f"[TENSOR VALIDATION] Issues found in '{name}' at step '{step}'\n"
                f"Tensor shape: {tensor.shape}, dtype: {tensor.dtype}\n"
            )
            
            if self.verbose:
                # Add statistics
                finite_mask = torch.isfinite(tensor)
                if finite_mask.any():
                    finite_vals = tensor[finite_mask]
                    error_msg += (
                        f"Statistics (finite values only):\n"
                        f"  - Min: {finite_vals.min().item():.6f}\n"
                        f"  - Max: {finite_vals.max().item():.6f}\n"
                        f"  - Mean: {finite_vals.mean().item():.6f}\n"
                        f"  - Std: {finite_vals.std().item():.6f}\n"
                    )
            
            error_msg += "Issues:\n"
            for issue in issues:
                error_msg += f"  - {issue}\n"
            error_msg += f"{'='*60}"
            
            if self.warn_only:
                log.warning(error_msg)
                return True, error_msg
            else:
                log.error(error_msg)
                return False, error_msg
        
        return True, ""
    
    def __call__(
        self,
        tensor: torch.Tensor,
        name: str = "tensor",
        step: str = "unknown"
    ) -> torch.Tensor:
        """
        Validate tensor and return it (for use in pipelines).
        
        Args:
            tensor: Tensor to validate
            name: Name of the tensor
            step: Processing step name
            
        Returns:
            The input tensor (unchanged)
            
        Raises:
            ValueError: If validation fails and warn_only=False
        """
        is_valid, error_msg = self.validate(tensor, name, step)
        
        if not is_valid:
            raise ValueError(error_msg)
        
        return tensor


def validate_tensor(
    tensor: torch.Tensor,
    name: str = "tensor",
    step: str = "unknown",
    check_nan: bool = True,
    check_inf: bool = True,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    warn_only: bool = False
) -> bool:
    """
    Quick validation function for tensors.
    
    Args:
        tensor: Tensor to validate
        name: Name of the tensor
        step: Processing step name
        check_nan: Check for NaN values
        check_inf: Check for Inf values
        min_val: Minimum expected value
        max_val: Maximum expected value
        warn_only: If True, only log warnings instead of raising errors
        
    Returns:
        True if validation passes, False otherwise
    """
    validator = TensorValidator(
        check_nan=check_nan,
        check_inf=check_inf,
        check_range=(min_val is not None or max_val is not None),
        min_val=min_val,
        max_val=max_val,
        warn_only=warn_only
    )
    
    is_valid, _ = validator.validate(tensor, name, step)
    return is_valid


def sanitize_tensor(
    tensor: torch.Tensor,
    replace_nan: Optional[float] = 0.0,
    replace_inf: Optional[float] = None,
    clamp_min: Optional[float] = None,
    clamp_max: Optional[float] = None,
    name: str = "tensor",
    step: str = "unknown"
) -> torch.Tensor:
    """
    Sanitize tensor by replacing NaN/Inf and clamping values.
    
    Args:
        tensor: Tensor to sanitize
        replace_nan: Value to replace NaN with (None to skip)
        replace_inf: Value to replace Inf with (None to skip)
        clamp_min: Minimum value to clamp to
        clamp_max: Maximum value to clamp to
        name: Name of the tensor (for logging)
        step: Processing step name (for logging)
        
    Returns:
        Sanitized tensor
    """
    result = tensor.clone()
    modified = False
    
    # Replace NaN
    if replace_nan is not None:
        nan_mask = torch.isnan(result)
        if nan_mask.any():
            nan_count = nan_mask.sum().item()
            result[nan_mask] = replace_nan
            log.warning(
                f"[SANITIZE] Replaced {nan_count} NaN values with {replace_nan} "
                f"in '{name}' at step '{step}'"
            )
            modified = True
    
    # Replace Inf
    if replace_inf is not None:
        inf_mask = torch.isinf(result)
        if inf_mask.any():
            inf_count = inf_mask.sum().item()
            result[inf_mask] = replace_inf
            log.warning(
                f"[SANITIZE] Replaced {inf_count} Inf values with {replace_inf} "
                f"in '{name}' at step '{step}'"
            )
            modified = True
    
    # Clamp values
    if clamp_min is not None or clamp_max is not None:
        original_min = result[torch.isfinite(result)].min().item() if torch.isfinite(result).any() else float('nan')
        original_max = result[torch.isfinite(result)].max().item() if torch.isfinite(result).any() else float('nan')
        
        result = torch.clamp(result, min=clamp_min, max=clamp_max)
        
        new_min = result.min().item()
        new_max = result.max().item()
        
        if original_min != new_min or original_max != new_max:
            log.warning(
                f"[SANITIZE] Clamped values in '{name}' at step '{step}': "
                f"[{original_min:.6f}, {original_max:.6f}] -> [{new_min:.6f}, {new_max:.6f}]"
            )
            modified = True
    
    if not modified:
        log.debug(f"[SANITIZE] No modifications needed for '{name}' at step '{step}'")
    
    return result
