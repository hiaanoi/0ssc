"""Test script to check if inf values appear during training transforms."""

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

print("="*70)
print("Testing Training Data with On-Device Transforms")
print("="*70)

# Initialize Hydra and load config
with initialize(version_base=None, config_path='configs'):
    cfg = compose(
        config_name='train',
        overrides=[
            'experiment=nag_spt_cas_ssc_pc',
            'datamodule=ssc_pc'  # Use original config
        ]
    )
    
    print(f"\nDatamodule: {cfg.datamodule._target_}")
    print(f"Batch size: {cfg.datamodule.dataloader.batch_size}")

# Create datamodule
print("\n" + "="*70)
print("Creating DataModule...")
print("="*70)

dm = SSCPCDataModule(**cfg.datamodule)
dm.setup('fit')

# Get train dataloader
train_loader = dm.train_dataloader()
print(f"\nTrain dataset size: {len(dm.train_dataset)}")

# Process first batch
print("\n" + "="*70)
print("Processing first batch with on-device transforms...")
print("="*70)

try:
    batch = next(iter(train_loader))
    
    # Handle batch format
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            x, y = batch
        else:
            print(f"Batch has {len(batch)} elements")
            x = batch[0]
            y = batch[1] if len(batch) > 1 else None
    else:
        x = batch
        y = None
    
    print("\n✓ Batch loaded and transformed successfully!")
    print(f"Input type: {type(x)}")
    print(f"Input length: {len(x) if isinstance(x, (list, tuple)) else 'N/A'}")
    
    # Check NAG data after on-device transforms
    if isinstance(x, (list, tuple)) and len(x) > 0:
        print(f"\nFirst element type: {type(x[0])}")
        
        if hasattr(x[0], 'num_levels'):
            print(f"  NAG with {x[0].num_levels} levels")
            
            found_inf = False
            
            # Check each level
            for level in range(x[0].num_levels):
                level_data = x[0][level]
                print(f"\n  Level {level}:")
                
                # Check pos
                if hasattr(level_data, 'pos') and level_data.pos is not None:
                    print(f"    pos shape: {level_data.pos.shape}")
                    has_nan = torch.isnan(level_data.pos).any()
                    has_inf = torch.isinf(level_data.pos).any()
                    print(f"    pos: NaN={has_nan}, Inf={has_inf}")
                    if has_inf:
                        found_inf = True
                
                # Check individual features (should exist if loaded)
                if level == 0:
                    feature_attrs = ['linearity', 'planarity', 'scattering', 'verticality', 'elevation']
                    found_attrs = []
                    for attr in feature_attrs:
                        if hasattr(level_data, attr):
                            found_attrs.append(attr)
                    if found_attrs:
                        print(f"    Individual features: {', '.join(found_attrs)}")
                    else:
                        print(f"    ⚠️  No individual features found!")
                
                # Check x (should exist after on-device transforms)
                if hasattr(level_data, 'x') and level_data.x is not None:
                    print(f"    x shape: {level_data.x.shape}")
                    has_nan = torch.isnan(level_data.x).any()
                    has_inf = torch.isinf(level_data.x).any()
                    print(f"    x: NaN={has_nan}, Inf={has_inf}")
                    
                    if has_inf:
                        found_inf = True
                        inf_mask = torch.isinf(level_data.x)
                        inf_cols = inf_mask.any(dim=0).nonzero(as_tuple=True)[0]
                        print(f"    ⚠️  Columns with Inf: {inf_cols.tolist()}")
                        
                        # Count inf per column
                        for col_idx in inf_cols:
                            inf_count = inf_mask[:, col_idx].sum().item()
                            total = level_data.x.shape[0]
                            print(f"       Column {col_idx}: {inf_count}/{total} ({inf_count/total*100:.2f}%) are Inf")
                else:
                    print(f"    x: Not present")
                
                # Check edge_attr
                if hasattr(level_data, 'edge_attr') and level_data.edge_attr is not None:
                    print(f"    edge_attr shape: {level_data.edge_attr.shape}")
                    has_nan = torch.isnan(level_data.edge_attr).any()
                    has_inf = torch.isinf(level_data.edge_attr).any()
                    print(f"    edge_attr: NaN={has_nan}, Inf={has_inf}")
                    if has_inf:
                        found_inf = True
                
                # Check v_edge_attr
                if hasattr(level_data, 'v_edge_attr') and level_data.v_edge_attr is not None:
                    print(f"    v_edge_attr shape: {level_data.v_edge_attr.shape}")
                    has_nan = torch.isnan(level_data.v_edge_attr).any()
                    has_inf = torch.isinf(level_data.v_edge_attr).any()
                    print(f"    v_edge_attr: NaN={has_nan}, Inf={has_inf}")
                    if has_inf:
                        found_inf = True
            
            print("\n" + "="*70)
            if found_inf:
                print("⚠️  FOUND INF VALUES IN TRAINING DATA!")
                print("="*70)
                print("\nInf values were introduced during on-device transforms.")
                print("Check the on_device_train_transform in your config.")
                print("\nLikely culprits:")
                print("  - OnTheFlyHorizontalEdgeFeatures")
                print("  - OnTheFlyVerticalEdgeFeatures")
                print("  - NAGAddKeysTo (if source features have inf)")
            else:
                print("✓ NO INF VALUES FOUND IN TRAINING DATA!")
                print("="*70)
                print("\nThe data looks clean after on-device transforms.")
                print("If you're still seeing NaN loss during training, the issue")
                print("might be in:")
                print("  - Model forward pass")
                print("  - Loss computation")
                print("  - Optimizer settings")
    
except Exception as e:
    print(f"\n✗ Error during batch processing:")
    print(f"  {type(e).__name__}: {e}")
    
    import traceback
    print("\nFull traceback:")
    traceback.print_exc()

print("\n" + "="*70)
print("Test completed!")
print("="*70)
