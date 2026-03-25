import sys
sys.path.insert(0, '/root/autodl-tmp/0ssc')

from src.datasets.ssc_pc import ssc_pc
from src.transforms import instantiate_transforms
import yaml

# 读取配置
with open('configs/datamodule/ssc_pc.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 实例化 pre_transform
pre_transform_config = config.get('pre_transform')
if pre_transform_config:
    from hydra.utils import instantiate
    pre_transform = instantiate(pre_transform_config)
else:
    pre_transform = None

print("=" * 60)
print("开始小批量预处理测试")
print("=" * 60)

# 创建数据集（只处理前 2 个场景）
# 通过修改 YAML 或使用 mini 模式
dataset = ssc_pc(
    root='data/SSC-PC',
    stage='train',
    pre_transform=pre_transform,
    # 其他参数...
)

print(f"\n数据集大小: {len(dataset)}")
print(f"第一个样本: {dataset[0]}")
print("\n✓ 小批量预处理测试成功！")