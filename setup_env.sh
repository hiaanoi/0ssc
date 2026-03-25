#!/bin/bash
# SSC-PC 环境设置脚本

echo "设置 exp 环境..."

# 激活 conda 环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate exp

# 设置 PyTorch 库路径
export LD_LIBRARY_PATH=/root/miniconda3/envs/exp/lib/python3.8/site-packages/torch/lib:$LD_LIBRARY_PATH

# 验证环境
echo ""
echo "环境验证："
echo "============================================"
echo "Python: $(python --version)"
echo "Python 路径: $(which python)"
echo ""

# 测试依赖
echo "测试依赖..."
python -c "import torch; print(f'✓ PyTorch: {torch.__version__}')" || echo "✗ PyTorch 导入失败"
python -c "import torch_geometric; print(f'✓ PyG: {torch_geometric.__version__}')" || echo "✗ PyG 导入失败"
python -c "import frnn; print('✓ FRNN: OK')" || echo "✗ FRNN 导入失败"
python -c "from prefix_sum import prefix_sum_cuda; print('✓ prefix_sum: OK')" || echo "✗ prefix_sum 导入失败"

echo ""
echo "============================================"
echo "环境设置完成！"
echo ""
echo "使用方法："
echo "  source setup_env.sh"
echo ""
