"""
数值稳定性修复总结
================

问题分析：
---------
在训练过程中遇到NaN/Inf数值不稳定问题，需要系统地定位和修复根因。

修复方案：
---------
1. 数据输入校验
   - 位置：src/datasets/ssc_pc_nag.py
   - 修改：在数据加载函数中添加NaN、Inf和异常极值检查
   - 效果：防止输入数据本身包含异常值

2. 模型前向传播校验
   - 位置：src/models/components/spt_cas_fusion_net.py
   - 修改：在关键节点插入张量校验
   - 节点包括：
     * SPT编码器输出
     * SPT桥接层输出
     * 点云特征提取器输出
     * 预测头输出
     * CAS解码器输出
   - 效果：快速定位NaN首次出现的位置

3. 损失函数数值稳定性
   - 位置：src/loss/ssc_loss.py
   - 修改：
     * Chamfer Distance添加eps参数避免sqrt(0)
     * 限制gamma范围避免数值不稳定
     * 添加详细的数值检查和日志输出
   - 效果：确保损失计算的数值稳定性

4. Focal Loss数值稳定性
   - 位置：src/loss/focal_loss.py
   - 修改：
     * 添加log_softmax的数值稳定处理
     * 使用clamp防止exp溢出
     * 添加NaN检测和恢复机制
   - 效果：提高分类损失计算的稳定性

5. 反向传播梯度校验
   - 位置：src/models/ssc_module_nag.py
   - 修改：
     * 实现GradientMonitor类
     * 在训练步骤中注册梯度监控钩子
     * 检查梯度爆炸、消失、NaN、Inf
   - 效果：监控梯度状态，及时发现梯度异常

6. 训练配置
   - 位置：src/train.py
   - 修改：启用torch.autograd.set_detect_anomaly(True)
   - 效果：自动检测反向传播中的数值异常

具体修改点：
------------
1. src/datasets/ssc_pc_nag.py
   - read_ssc_pc_input(): 添加数据校验
   - read_ssc_pc_gt(): 添加数据校验和标签范围检查

2. src/models/components/spt_cas_fusion_net.py
   - 添加check_tensor()函数
   - SPTCASFusionNet.forward(): 在每个关键节点插入校验

3. src/loss/ssc_loss.py
   - 添加check_tensor()函数
   - chamfer_sqrt(): 添加eps参数和数值检查
   - seg_loss(): 添加数值范围检查
   - Loss类: 重构with数值稳定性改进

4. src/loss/focal_loss.py
   - FocalLoss.forward(): 添加数值稳定性和异常恢复

5. src/models/ssc_module_nag.py
   - 添加check_gradient()函数
   - 添加GradientMonitor类
   - SSCLitModule: 集成梯度监控功能

6. src/train.py
   - 启用异常检测功能

测试建议：
---------
1. 运行训练脚本，观察控制台输出的校验信息
2. 如果出现NaN/Inf错误，根据错误信息定位具体模块
3. 检查梯度监控输出，分析梯度状态
4. 根据实际情况调整数值稳定性参数（如eps值）

运行命令：
---------
python src/train.py experiment=nag_spt_cas_ssc_pc.yaml

预期输出：
---------
- 前向传播每个节点的张量统计信息
- 损失计算过程的详细日志
- 梯度监控信息（前5个batch）
- 如果出现数值异常，会有明确的错误信息和位置
"""

if __name__ == "__main__":
    print(__doc__)
