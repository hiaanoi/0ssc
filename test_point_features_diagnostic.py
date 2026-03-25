
"""Test script to diagnose where inf values are generated in PointFeatures."""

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
print("Testing PointFeatures with Diagnostic Mode")
print("="*70)

# Initialize Hydra and load config
with initialize(version_base=None, config_path='configs'):
    # Use diagnostic datamodule config
    cfg = compose(
        config_name='train',
        overrides=[
            'experiment=nag_spt_cas_ssc_pc',
            'datamodule=ssc_pc_diagnostic'
        ]
    )
    
    print(f"\nDatamodule: {cfg.datamodule._target_}")
    print(f"Batch size: {cfg.datamodule.dataloader.batch_size}")
    print(f"Number of classes: {cfg.datamodule.num_classes}")

# Create datamodule
print("\n" + "="*70)
print("Creating DataModule...")
print("="*70)

dm = SSCPCDataModule(**cfg.datamodule)
dm.setup('fit')

# Get train dataloader
train_loader = dm.train_dataloader()
print(f"\nTrain dataset size: {len(dm.train_dataset)}")
print(f"Number of batches: {len(train_loader)}")

# Process first batch
print("\n" + "="*70)
print("Processing first batch with diagnostic validation...")
print("="*70)

try:
    batch = next(iter(train_loader))
    
    # Handle different batch formats
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            x, y = batch
        else:
            print(f"Batch has {len(batch)} elements, using first element as x")
            x = batch[0]
            y = batch[1] if len(batch) > 1 else None
    else:
        x = batch
        y = None
    
    print("\n✓ Batch loaded successfully!")
    print(f"Batch type: {type(batch)}")
    print(f"Batch length: {len(batch) if isinstance(batch, (list, tuple)) else 'N/A'}")
    print(f"Input type: {type(x)}")
    print(f"Input length: {len(x) if isinstance(x, (list, tuple)) else 'N/A'}")
    
    if isinstance(x, (list, tuple)) and len(x) > 0:
        print(f"\nFirst element type: {type(x[0])}")
        
        # Check if it's a NAG object
        if hasattr(x[0], 'num_levels'):
            print(f"  NAG with {x[0].num_levels} levels")
            
            # Check each level
            for level in range(x[0].num_levels):
                level_data = x[0][level]
                print(f"\n  Level {level}:")
                
                if hasattr(level_data, 'pos') and level_data.pos is not None:
                    print(f"    pos shape: {level_data.pos.shape}")
                    has_nan = torch.isnan(level_data.pos).any()
                    has_inf = torch.isinf(level_data.pos).any()
                    print(f"    pos has NaN: {has_nan}")
                    print(f"    pos has Inf: {has_inf}")
                
                # Check x if exists
                if hasattr(level_data, 'x') and level_data.x is not None:
                    print(f"    x shape: {level_data.x.shape}")
                    has_nan = torch.isnan(level_data.x).any()
                    has_inf = torch.isinf(level_data.x).any()
                    print(f"    x has NaN: {has_nan}")
                    print(f"    x has Inf: {has_inf}")
                    
                    # Show which features have inf
                    if has_inf:
                        inf_mask = torch.isinf(level_data.x)
                        inf_cols = inf_mask.any(dim=0).nonzero(as_tuple=True)[0]
                        print(f"    ⚠️  Columns with Inf: {inf_cols.tolist()}")
                        
                        # Count inf values per column
                        for col_idx in inf_cols:
                            inf_count = inf_mask[:, col_idx].sum().item()
                            total = level_data.x.shape[0]
                            print(f"       Column {col_idx}: {inf_count}/{total} ({inf_count/total*100:.2f}%) are Inf")
                
                # Check individual feature attributes (these are saved even if x is removed)
                feature_attrs = ['linearity', 'planarity', 'scattering', 'verticality', 'elevation', 
                                'density', 'normal', 'length', 'surface', 'volume', 'curvature']
                
                found_features = []
                for feat_name in feature_attrs:
                    if hasattr(level_data, feat_name):
                        feat_val = getattr(level_data, feat_name)
                        if feat_val is not None and isinstance(feat_val, torch.Tensor):
                            has_nan = torch.isnan(feat_val).any()
                            has_inf = torch.isinf(feat_val).any()
                            found_features.append(feat_name)
                            
                            if has_nan or has_inf:
                                print(f"    ⚠️  {feat_name}: shape={feat_val.shape}, NaN={has_nan}, Inf={has_inf}")
                                if has_inf:
                                    inf_count = torch.isinf(feat_val).sum().item()
                                    total = feat_val.numel()
                                    print(f"       {inf_count}/{total} ({inf_count/total*100:.2f}%) are Inf")
                
                if found_features and level == 0:
                    print(f"    Available features: {', '.join(found_features)}")
        
        # Regular Data object
        elif hasattr(x[0], 'pos'):
            print(f"  pos shape: {x[0].pos.shape}")
            print(f"  pos has NaN: {torch.isnan(x[0].pos).any()}")
            print(f"  pos has Inf: {torch.isinf(x[0].pos).any()}")
        
            if hasattr(x[0], 'x') and x[0].x is not None:
                print(f"  x shape: {x[0].x.shape}")
                print(f"  x has NaN: {torch.isnan(x[0].x).any()}")
                print(f"  x has Inf: {torch.isinf(x[0].x).any()}")
                
                # Show which features have inf
                if torch.isinf(x[0].x).any():
                    inf_mask = torch.isinf(x[0].x)
                    inf_cols = inf_mask.any(dim=0).nonzero(as_tuple=True)[0]
                    print(f"  Columns with Inf: {inf_cols.tolist()}")
                    
                    feature_names = cfg.datamodule.partition_hf
                    print(f"  Feature names: {feature_names}")
                    for col_idx in inf_cols:
                        if col_idx < len(feature_names):
                            print(f"    - Feature '{feature_names[col_idx]}' (column {col_idx}) has Inf")
    
    print("\n" + "="*70)
    print("Diagnostic test completed!")
    print("="*70)
    
    # Check if we found inf values in the loaded data
    found_inf = False
    if isinstance(x, (list, tuple)) and len(x) > 0:
        if hasattr(x[0], 'num_levels'):
            for level in range(x[0].num_levels):
                level_data = x[0][level]
                if hasattr(level_data, 'x') and level_data.x is not None:
                    if torch.isinf(level_data.x).any():
                        found_inf = True
                        break
    
    if found_inf:
        print("\n⚠️  FOUND INF VALUES IN PREPROCESSED DATA!")
        print("\nThe data was loaded from cache, so PointFeaturesDiagnostic was not called.")
        print("To see which step produces inf, you need to force reprocessing:")
        print("\n1. Delete the preprocessed cache:")
        print("   rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed")
        print("\n2. Run the test again:")
        print("   python test_point_features_diagnostic.py")
        print("\nThis will trigger the diagnostic validation during preprocessing.")
    else:
        print("\n✓ No inf values found in the loaded data.")
        print("\nNote: Data was loaded from cache. If you want to test the")
        print("preprocessing pipeline with diagnostic validation, delete the cache:")
        print("  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed")
    
except Exception as e:
    print(f"\n✗ Error during batch processing:")
    print(f"  {type(e).__name__}: {e}")
    
    import traceback
    print("\nFull traceback:")
    traceback.print_exc()
    
    print("\n" + "="*70)
    print("The error above shows exactly where the inf values were detected!")
    print("="*70)

print("\n" + "="*70)
print("Next steps:")
print("="*70)
print("1. Review the diagnostic output above")
print("2. Identify which computation step produces inf")
print("3. Adjust parameters for that specific step")
print("4. Common fixes:")
print("   - If density has inf: increase k_min or handle zero distances")
print("   - If pgeof features have inf: adjust k_min, k_step, or k_min_search")
print("   - If specific geometric features have inf: check neighborhood quality")
print("="*70)
