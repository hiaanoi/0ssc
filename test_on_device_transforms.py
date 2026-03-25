"""Test on_device_train_transform step by step to find where inf values are introduced."""

import torch
import sys
import logging
sys.path.insert(0, '/root/autodl-tmp/0ssc')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Register eval resolver for OmegaConf
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval)

from hydra import compose, initialize
from src.datamodules.ssc_pc import SSCPCDataModule
from src.transforms import instantiate_transforms

print("="*70)
print("Testing On-Device Train Transforms Step by Step")
print("="*70)

# Initialize Hydra and load config
with initialize(version_base=None, config_path='configs'):
    cfg = compose(
        config_name='train',
        overrides=[
            'experiment=nag_spt_cas_ssc_pc',
            'datamodule=ssc_pc'
        ]
    )

print(f"\nDatamodule: {cfg.datamodule._target_}")
print(f"Batch size: {cfg.datamodule.dataloader.batch_size}")

# Create datamodule WITHOUT on_device transforms first
print("\n" + "="*70)
print("Creating DataModule without on_device transforms...")
print("="*70)

# Temporarily disable on_device transforms
original_on_device_transform = cfg.datamodule.on_device_train_transform
cfg.datamodule.on_device_train_transform = []

dm = SSCPCDataModule(**cfg.datamodule)
dm.setup('fit')

# Get one batch
train_loader = dm.train_dataloader()
batch = next(iter(train_loader))

# Handle batch format - batch is [x_list, y_list] where x_list is list of NAGs
if isinstance(batch, (list, tuple)) and len(batch) >= 2:
    x_list, y_list = batch[0], batch[1]
    print(f"\n✓ Loaded batch without on_device transforms")
    print(f"  Batch format: [x_list, y_list]")
    print(f"  x_list type: {type(x_list)}, length: {len(x_list) if isinstance(x_list, list) else 'N/A'}")
    print(f"  y_list type: {type(y_list)}, length: {len(y_list) if isinstance(y_list, list) else 'N/A'}")
    
    # Use x_list for testing
    x = x_list
else:
    print(f"Unexpected batch format: {type(batch)}")
    x = batch

print(f"  Working with x type: {type(x)}")
print(f"  x is list of {len(x)} NAGs" if isinstance(x, list) else "  x is single NAG")

# Function to check for inf/nan in NAG
def check_nag(nag, name="NAG"):
    """Check a NAG for inf/nan values and return statistics."""
    issues = []
    
    if hasattr(nag, 'num_levels'):
        for level in range(nag.num_levels):
            level_data = nag[level]
            level_name = f"{name}.level_{level}"
            
            # Check pos
            if hasattr(level_data, 'pos') and level_data.pos is not None:
                if torch.isnan(level_data.pos).any():
                    issues.append(f"{level_name}.pos has NaN")
                if torch.isinf(level_data.pos).any():
                    inf_count = torch.isinf(level_data.pos).sum().item()
                    issues.append(f"{level_name}.pos has {inf_count} Inf values")
            
            # Check x
            if hasattr(level_data, 'x') and level_data.x is not None:
                if torch.isnan(level_data.x).any():
                    issues.append(f"{level_name}.x has NaN")
                if torch.isinf(level_data.x).any():
                    inf_count = torch.isinf(level_data.x).sum().item()
                    issues.append(f"{level_name}.x has {inf_count} Inf values")
            
            # Check edge_attr
            if hasattr(level_data, 'edge_attr') and level_data.edge_attr is not None:
                if torch.isnan(level_data.edge_attr).any():
                    issues.append(f"{level_name}.edge_attr has NaN")
                if torch.isinf(level_data.edge_attr).any():
                    inf_count = torch.isinf(level_data.edge_attr).sum().item()
                    issues.append(f"{level_name}.edge_attr has {inf_count} Inf values")
            
            # Check v_edge_attr
            if hasattr(level_data, 'v_edge_attr') and level_data.v_edge_attr is not None:
                if torch.isnan(level_data.v_edge_attr).any():
                    issues.append(f"{level_name}.v_edge_attr has NaN")
                if torch.isinf(level_data.v_edge_attr).any():
                    inf_count = torch.isinf(level_data.v_edge_attr).sum().item()
                    issues.append(f"{level_name}.v_edge_attr has {inf_count} Inf values")
            
            # Check individual features
            for feat_name in ['linearity', 'planarity', 'scattering', 'verticality', 'elevation']:
                if hasattr(level_data, feat_name):
                    feat_val = getattr(level_data, feat_name)
                    if feat_val is not None and isinstance(feat_val, torch.Tensor):
                        if torch.isnan(feat_val).any():
                            issues.append(f"{level_name}.{feat_name} has NaN")
                        if torch.isinf(feat_val).any():
                            inf_count = torch.isinf(feat_val).sum().item()
                            issues.append(f"{level_name}.{feat_name} has {inf_count} Inf values")
    
    return issues

# Check initial state
print("\n" + "="*70)
print("Initial state (before on_device transforms):")
print("="*70)

initial_issues = []
if isinstance(x, list):
    for i, nag in enumerate(x):
        issues = check_nag(nag, f"NAG[{i}]")
        initial_issues.extend(issues)
else:
    initial_issues = check_nag(x, "NAG")

if initial_issues:
    print("⚠️  Issues found BEFORE on_device transforms:")
    for issue in initial_issues:
        print(f"  - {issue}")
else:
    print("✓ No issues found before on_device transforms")

# Now apply on_device transforms step by step
print("\n" + "="*70)
print("Applying on_device transforms step by step...")
print("="*70)

# Instantiate transforms
transforms = instantiate_transforms(original_on_device_transform)

print(f"\nTotal transforms: {len(transforms.transforms)}")

# Apply each transform and check
for i, transform in enumerate(transforms.transforms):
    transform_name = transform.__class__.__name__
    print(f"\n[{i+1}/{len(transforms.transforms)}] Applying {transform_name}...")
    
    # Print Level 0 attributes BEFORE transform
    if isinstance(x, list) and len(x) > 0:
        if hasattr(x[0], 'num_levels') and x[0].num_levels > 0:
            attrs = list(x[0][0].keys)
            has_linearity = 'linearity' in attrs
            print(f"  BEFORE: Level 0 attributes: {attrs[:10]}{'...' if len(attrs) > 10 else ''}")
            print(f"  BEFORE: Has linearity: {has_linearity}")
    
    try:
        # Apply transform
        if isinstance(x, list):
            x = [transform(nag) for nag in x]
        else:
            x = transform(x)
        
        # Print Level 0 attributes AFTER transform
        if isinstance(x, list) and len(x) > 0:
            if hasattr(x[0], 'num_levels') and x[0].num_levels > 0:
                attrs = list(x[0][0].keys)
                has_linearity = 'linearity' in attrs
                print(f"  AFTER:  Level 0 attributes: {attrs[:10]}{'...' if len(attrs) > 10 else ''}")
                print(f"  AFTER:  Has linearity: {has_linearity}")
        
        # Check for issues
        issues = []
        if isinstance(x, list):
            for j, nag in enumerate(x):
                nag_issues = check_nag(nag, f"NAG[{j}]")
                issues.extend(nag_issues)
        else:
            issues = check_nag(x, "NAG")
        
        if issues:
            print(f"  ⚠️  Issues found after {transform_name}:")
            for issue in issues:
                print(f"    - {issue}")
            
            # Show transform details
            print(f"\n  Transform details:")
            print(f"    Class: {transform.__class__.__name__}")
            print(f"    Module: {transform.__class__.__module__}")
            if hasattr(transform, '__dict__'):
                print(f"    Attributes: {transform.__dict__}")
            
            print("\n" + "="*70)
            print("⚠️  FOUND THE PROBLEMATIC TRANSFORM!")
            print("="*70)
            print(f"\nTransform: {transform_name}")
            print(f"Issues: {len(issues)}")
            print("\nFirst few issues:")
            for issue in issues[:5]:
                print(f"  - {issue}")
            
            break
        else:
            print(f"  ✓ No issues after {transform_name}")
    
    except Exception as e:
        print(f"  ✗ Error applying {transform_name}: {e}")
        import traceback
        traceback.print_exc()
        break

else:
    print("\n" + "="*70)
    print("✓ All transforms applied successfully without introducing inf/nan!")
    print("="*70)

print("\n" + "="*70)
print("Test completed!")
print("="*70)
