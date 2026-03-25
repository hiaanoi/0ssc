# preprocess_all.py
import sys
import os
sys.path.insert(0, '/root/autodl-tmp/0ssc')
os.chdir('/root/autodl-tmp/0ssc')

from src.datasets.ssc_pc import ssc_pc
from src.transforms import instantiate_transforms
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

print("=" * 80)
print("SSC-PC 数据集完整预处理")
print("=" * 80)

# 使用 Hydra 正确加载配置
print("\n加载配置文件...")
config_dir = os.path.abspath("configs")

with initialize_config_dir(version_base=None, config_dir=config_dir):
    # 使用 spt_cas_fusion_net 模型（存在且完整）
    cfg = compose(
        config_name="train",
        overrides=[
            "datamodule=ssc_pc",
            "model=spt_cas_fusion_net",  # 使用存在的完整模型配置
        ]
    )
    
    print(f"数据路径: {cfg.datamodule.data_dir}")
    print(f"类别数量: {cfg.datamodule.num_classes}")
    print(f"pre_transform 步骤数: {len(cfg.datamodule.pre_transform)}")
    
    # 实例化 pre_transform
    print("\n实例化 pre_transform...")
    pre_transform = instantiate_transforms(cfg.datamodule.pre_transform)
    
    # 处理训练集
    print("\n" + "=" * 80)
    print("处理训练集...")
    print("=" * 80)
    train_dataset = ssc_pc(
        root=cfg.datamodule.data_dir,
        stage='train',
        pre_transform=pre_transform,
        test_mixed_in_val=True,  # SSC-PC 使用测试集作为验证集
    )
    
    # 处理验证集
    print("\n" + "=" * 80)
    print("处理验证集...")
    print("=" * 80)
    val_dataset = ssc_pc(
        root=cfg.datamodule.data_dir,
        stage='val',
        pre_transform=pre_transform,
        test_mixed_in_val=True,
    )
    
    # 处理测试集
    print("\n" + "=" * 80)
    print("处理测试集...")
    print("=" * 80)
    test_dataset = ssc_pc(
        root=cfg.datamodule.data_dir,
        stage='test',
        pre_transform=pre_transform,
        test_mixed_in_val=True,
    )
    
    print("\n" + "=" * 80)
    print("✓ 所有数据预处理完成！")
    print("=" * 80)
    print(f"\n训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")