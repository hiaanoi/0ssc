"""Diagnostic version of PointFeatures that validates data at each computation step."""

import torch
import numpy as np
import pgeof
import logging
from src.utils import rgb2hsv, rgb2lab, sizes_to_pointers, to_float_rgb, \
    POINT_FEATURES, sanitize_keys
from src.transforms.point import PointFeatures
from src.utils.tensor_validation import TensorValidator

log = logging.getLogger(__name__)


class PointFeaturesDiagnostic(PointFeatures):
    """Diagnostic version of PointFeatures that validates data at each step.
    
    This class extends PointFeatures to add detailed validation at each
    computation step, helping identify exactly where inf/nan values are
    introduced during feature computation.
    
    Additional parameters:
        enable_validation: bool
            Enable step-by-step validation
        warn_only: bool
            If True, only log warnings. If False, raise errors on issues
        verbose: bool
            Print detailed statistics at each step
        check_inputs: bool
            Validate input data before processing
        check_intermediate: bool
            Validate intermediate results
        check_outputs: bool
            Validate final outputs
    """
    
    def __init__(
            self,
            keys=None,
            k_min=5,
            k_step=-1,
            k_min_search=25,
            overwrite=True,
            enable_validation=True,
            warn_only=True,
            verbose=True,
            check_inputs=True,
            check_intermediate=True,
            check_outputs=True):
        super().__init__(keys, k_min, k_step, k_min_search, overwrite)
        
        self.enable_validation = enable_validation
        self.warn_only = warn_only
        self.verbose = verbose
        self.check_inputs = check_inputs
        self.check_intermediate = check_intermediate
        self.check_outputs = check_outputs
        
        # Create validator
        self.validator = TensorValidator(
            check_nan=True,
            check_inf=True,
            check_range=False,
            warn_only=warn_only,
            verbose=verbose
        )
        
        # Track which steps have issues
        self.issues_found = {}
    
    def _validate(self, tensor, name, step):
        """Validate a tensor and record any issues."""
        if not self.enable_validation:
            return True
        
        is_valid, msg = self.validator.validate(tensor, name, step)
        
        if not is_valid:
            if step not in self.issues_found:
                self.issues_found[step] = []
            self.issues_found[step].append(name)
        
        return is_valid
    
    def _print_diagnostic_summary(self):
        """Print summary of all issues found during processing."""
        if not self.issues_found:
            log.info("✓ No numerical issues found in PointFeatures computation!")
            return
        
        log.warning("\n" + "="*70)
        log.warning("DIAGNOSTIC SUMMARY: Issues found in PointFeatures")
        log.warning("="*70)
        
        for step, names in self.issues_found.items():
            log.warning(f"Step '{step}': Issues in {', '.join(names)}")
        
        log.warning("="*70 + "\n")
    
    def _process(self, data):
        """Process with diagnostic validation at each step."""
        
        # Reset issues tracker
        self.issues_found = {}
        
        # Validate inputs
        if self.check_inputs and self.enable_validation:
            log.info("[DIAGNOSTIC] Validating input data...")
            
            if hasattr(data, 'pos') and data.pos is not None:
                self._validate(data.pos, 'input_pos', 'input_validation')
            
            if hasattr(data, 'rgb') and data.rgb is not None:
                self._validate(data.rgb, 'input_rgb', 'input_validation')
            
            if hasattr(data, 'neighbor_index') and data.neighbor_index is not None:
                # neighbor_index is int, skip validation
                pass
            
            if hasattr(data, 'neighbor_distance') and data.neighbor_distance is not None:
                self._validate(data.neighbor_distance, 'input_neighbor_distance', 'input_validation')
        
        # Standard assertions
        assert data.has_neighbors, \
            "Data is expected to have a 'neighbor_index' attribute"
        assert data.num_nodes < np.iinfo(np.uint32).max, \
            "Too many nodes for `uint32` indices"
        assert data.neighbor_index.max() < np.iinfo(np.uint32).max, \
            "Too high 'neighbor_index' indices for `uint32` indices"
        
        # Build the set of keys
        keys = set(self.keys) if self.overwrite \
            else set(self.keys) - set(data.keys)
        
        # RGB features
        if 'rgb' in self.keys and data.rgb is not None:
            data.rgb = to_float_rgb(data.rgb)
            if self.check_intermediate:
                self._validate(data.rgb, 'rgb_normalized', 'rgb_normalization')
        
        # norm_rgb features
        if 'norm_rgb' in self.keys and data.rgb is not None:
            data.norm_rgb = data.rgb
            if self.check_intermediate:
                self._validate(data.norm_rgb, 'norm_rgb', 'norm_rgb_assignment')
        
        # HSV features
        if 'hsv' in keys and data.rgb is not None:
            hsv = rgb2hsv(to_float_rgb(data.rgb))
            if self.check_intermediate:
                self._validate(hsv, 'hsv_before_norm', 'hsv_conversion')
            
            hsv[:, 0] /= 360.
            if self.check_intermediate:
                self._validate(hsv, 'hsv_after_norm', 'hsv_normalization')
            
            data.hsv = hsv
        
        # LAB features
        if 'lab' in keys and data.rgb is not None:
            lab = rgb2lab(to_float_rgb(data.rgb))
            if self.check_intermediate:
                self._validate(lab, 'lab_before_norm', 'lab_conversion')
            
            data.lab = lab / 100
            if self.check_intermediate:
                self._validate(data.lab, 'lab_after_norm', 'lab_normalization')
        
        # Density features
        if 'density' in keys:
            log.info("[DIAGNOSTIC] Computing density...")
            
            dmax = data.neighbor_distance.max(dim=1).values
            if self.check_intermediate:
                self._validate(dmax, 'dmax', 'density_dmax')
            
            k = data.neighbor_index.ge(0).sum(dim=1)
            # k is int, no validation needed
            
            # This division could produce inf if dmax has zeros!
            dmax_squared = dmax ** 2
            if self.check_intermediate:
                self._validate(dmax_squared, 'dmax_squared', 'density_dmax_squared')
                
                # Check for zeros in dmax_squared
                zero_mask = (dmax_squared == 0)
                if zero_mask.any():
                    log.warning(
                        f"[DIAGNOSTIC] Found {zero_mask.sum().item()} zero values in dmax_squared! "
                        f"This will cause inf in density calculation."
                    )
            
            density = (k.float() / dmax_squared).view(-1, 1)
            if self.check_intermediate:
                self._validate(density, 'density', 'density_division')
            
            data.density = density
        
        # Geometric features
        needs_geof = any((
            'linearity' in keys,
            'planarity' in keys,
            'scattering' in keys,
            'verticality' in keys,
            'normal' in keys))
        
        if needs_geof and data.pos is not None:
            log.info("[DIAGNOSTIC] Computing geometric features...")
            
            # Prepare data
            device = data.pos.device
            xyz = data.pos.cpu().numpy()
            
            # Check xyz before processing
            if self.check_intermediate:
                xyz_tensor = torch.from_numpy(xyz)
                self._validate(xyz_tensor, 'xyz_numpy', 'geof_xyz_conversion')
            
            nn = torch.cat(
                (torch.arange(xyz.shape[0]).view(-1, 1), data.neighbor_index),
                dim=1)
            k = nn.shape[1]
            
            # Handle missing neighbors
            n_missing = (nn < 0).sum(dim=1)
            if (n_missing > 0).any():
                sizes = k - n_missing
                nn = nn[nn >= 0]
                nn_ptr = sizes_to_pointers(sizes.cpu())
            else:
                nn = nn.flatten().cpu()
                nn_ptr = torch.arange(xyz.shape[0] + 1) * k
            
            nn = nn.numpy().astype('uint32')
            nn_ptr = nn_ptr.numpy().astype('uint32')
            
            # Make arrays contiguous
            xyz = np.ascontiguousarray(xyz)
            nn = np.ascontiguousarray(nn)
            nn_ptr = np.ascontiguousarray(nn_ptr)
            
            # C++ computation - THIS IS WHERE INF MIGHT BE GENERATED
            log.info(f"[DIAGNOSTIC] Calling pgeof.compute_features with k_min={self.k_min}, k_step={self.k_step}")
            
            if self.k_step < 0:
                f = pgeof.compute_features(
                    xyz, 
                    nn, 
                    nn_ptr, 
                    self.k_min, 
                    verbose=False)
            else:
                f = pgeof.compute_features_optimal(
                    xyz,
                    nn,
                    nn_ptr,
                    self.k_min,
                    self.k_step,
                    self.k_min_search,
                    verbose=False)
            
            f = torch.from_numpy(f)
            
            # CRITICAL: Validate the raw output from pgeof
            if self.check_intermediate:
                log.info("[DIAGNOSTIC] Validating pgeof output (raw features)...")
                self._validate(f, 'pgeof_output_raw', 'pgeof_computation')
                
                # Check each feature column individually
                feature_names = [
                    'linearity', 'planarity', 'scattering', 'verticality',
                    'normal_x', 'normal_y', 'normal_z', 'length',
                    'surface', 'volume', 'curvature'
                ]
                for i, fname in enumerate(feature_names):
                    if i < f.shape[1]:
                        self._validate(f[:, i], f'pgeof_{fname}', 'pgeof_individual_features')
            
            # Extract individual features
            if 'linearity' in keys:
                linearity = f[:, 0].view(-1, 1).to(device)
                if self.check_intermediate:
                    self._validate(linearity, 'linearity', 'linearity_extraction')
                data.linearity = linearity
            
            if 'planarity' in keys:
                planarity = f[:, 1].view(-1, 1).to(device)
                if self.check_intermediate:
                    self._validate(planarity, 'planarity', 'planarity_extraction')
                data.planarity = planarity
            
            if 'scattering' in keys:
                scattering = f[:, 2].view(-1, 1).to(device)
                if self.check_intermediate:
                    self._validate(scattering, 'scattering', 'scattering_extraction')
                data.scattering = scattering
            
            if 'verticality' in keys:
                verticality = f[:, 3].view(-1, 1).to(device)
                if self.check_intermediate:
                    self._validate(verticality, 'verticality_before_scale', 'verticality_extraction')
                
                # Heuristic scaling - could amplify inf!
                verticality *= 2
                if self.check_intermediate:
                    self._validate(verticality, 'verticality_after_scale', 'verticality_scaling')
                
                data.verticality = verticality
            
            if 'curvature' in keys:
                curvature = f[:, 10].view(-1, 1).to(device)
                if self.check_intermediate:
                    self._validate(curvature, 'curvature', 'curvature_extraction')
                data.curvature = curvature
            
            if 'length' in keys:
                length = f[:, 7].view(-1, 1).to(device)
                if self.check_intermediate:
                    self._validate(length, 'length', 'length_extraction')
                data.length = length
            
            if 'surface' in keys:
                surface = f[:, 8].view(-1, 1).to(device)
                if self.check_intermediate:
                    self._validate(surface, 'surface', 'surface_extraction')
                data.surface = surface
            
            if 'volume' in keys:
                volume = f[:, 9].view(-1, 1).to(device)
                if self.check_intermediate:
                    self._validate(volume, 'volume', 'volume_extraction')
                data.volume = volume
            
            if 'normal' in keys:
                normal = f[:, 4:7].view(-1, 3).to(device)
                if self.check_intermediate:
                    self._validate(normal, 'normal_before_flip', 'normal_extraction')
                
                # Flip normals pointing down
                normal[normal[:, 2] < 0] *= -1
                if self.check_intermediate:
                    self._validate(normal, 'normal_after_flip', 'normal_orientation')
                
                data.normal = normal
        
        # Final validation of all output features
        if self.check_outputs and self.enable_validation:
            log.info("[DIAGNOSTIC] Validating final outputs...")
            
            for key in self.keys:
                if hasattr(data, key):
                    attr = getattr(data, key)
                    if isinstance(attr, torch.Tensor) and attr.dtype in [torch.float32, torch.float64, torch.float16]:
                        self._validate(attr, f'output_{key}', 'final_output')
        
        # Print diagnostic summary
        self._print_diagnostic_summary()
        
        return data
