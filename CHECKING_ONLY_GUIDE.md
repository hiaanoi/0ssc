"""
数值检查功能说明（仅检查，不修复）
==============================

修改总结
--------
按照用户要求，移除了所有自动修复功能，仅保留数值检查功能用于定位问题。

修改内容
--------
1. src/datamodules/base.py
   - _check_nag_batch() 方法：仅检查，不修复
   - 检查项目：
     * NaN值检测和计数
     * Inf值检测和计数（区分正Inf和负Inf）
     * 异常极值检测
   - 输出：详细的错误日志，包含数量、形状等信息

2. src/models/components/spt_cas_fusion_net.py
   - forward() 方法：仅检查，不修复
   - 所有check_tensor调用都使用 raise_on_error=False
   - 移除了所有自动修复代码

检查功能说明
------------
1. 数据传输阶段检查
   - 位置：on_after_batch_transfer()
   - 时机：
     * transform之前：before_transform
     * transform之后：after_transform
   - 检查内容：
     * pos：位置坐标 (N, 3)
     * x：特征数据 (N, D)
   - 输出格式：
     ```
     检测到Inf在 level 0 x (stage=after_transform), 总数=18, 正Inf=18, 负Inf=0, shape=torch.Size([32768, 5])
     检测到异常极值在 level 0 x (stage=after_transform), max=inf, shape=torch.Size([32768, 5])
     ```

2. 模型前向传播检查
   - 位置：forward() 方法中的各个节点
   - 检查节点：
     * 输入点云位置 pos
     * 输入点云特征 x
     * SPT 编码器输出 spt_out
     * SPT 桥接层输出 spt_feat
     * 稠密点云特征 dense
     * 稠密点云特征 pcd_bcn
     * 点云特征提取器输出 feat
     * 拼接特征 cat_feat
     * 融合特征 fused_feat
     * 预测头输出 label
     * 点云坐标 pcd_bnc
     * CAS解码器输入 partial
     * CAS解码器各阶段输出
   - 输出格式：
     ```
     ✓ 张量名称: min=数值, max=数值, mean=数值, std=数值
     或
     警告: 数值异常在 张量名称 (shape=..., dtype=..., device=...): 检测到...
     ```

3. 损失函数检查
   - 位置：src/loss/ssc_loss.py
   - 检查内容：
     * 预测点云数值
     * GT点云数值
     * Chamfer loss
     * Segmentation loss
     * 最终损失值

4. 梯度检查
   - 位置：src/models/ssc_module_nag.py
   - 检查时机：训练前5个batch
   - 检查内容：
     * 梯度中的NaN、Inf
     * 梯度爆炸（norm > 1e3）
     * 梯度消失（norm < 1e-8）

使用方法
--------
1. 运行训练：
   ```bash
   python src/train.py experiment=nag_spt_cas_ssc_pc.yaml
   ```

2. 观察输出：
   - 查看日志中的数值异常信息
   - 定位问题发生的具体位置（before_transform、after_transform、特定节点等）
   - 分析异常的统计信息（数量、形状等）

3. 问题定位流程：
   ```
   发现异常 → 查看日志 → 确定阶段 → 分析原因 → 修复根源
   ```

预期输出示例
-------------
1. 正常情况：
   ```
   ✓ 输入点云位置 pos: min=-0.964619, max=0.924008, mean=0.031030, std=0.309039
   ✓ 输入点云特征 x: min=-0.104675, max=1.992188, mean=0.413978, std=0.466702
   ```

2. 异常情况（仅检查，不修复，会继续执行）：
   ```
   检测到Inf在 level 0 x (stage=after_transform), 总数=18, 正Inf=18, 负Inf=0, shape=torch.Size([32768, 5])
   警告: 数值异常在 输入点云特征 x (shape=torch.Size([32768, 5]), dtype=torch.float32, device=cuda:0): 检测到 Inf 值，正Inf=18
   ```

3. 严重异常（会抛出异常并中断）：
   ```
   ValueError: 数值异常在 总损失 (shape=torch.Size([]), dtype=torch.float32, device=cuda:0): 检测到 NaN 值，数量=1
   ```

检查阈值设置
-------------
1. 异常极值阈值：1e6
   - 超过此值会被标记为异常极值
   - 但不会自动修复，仅记录警告

2. 梯度阈值：
   - 梯度爆炸：norm > 1e3
   - 梯度消失：norm < 1e-8

3. 其他检查：
   - NaN：任何NaN值都会被检测
   - Inf：任何Inf值都会被检测

关键文件
--------
1. src/datasets/ssc_pc_nag.py - 数据加载检查（带修复）
2. src/datamodules/base.py - 数据传输检查（仅检查）
3. src/models/components/spt_cas_fusion_net.py - 前向传播检查（仅检查）
4. src/loss/ssc_loss.py - 损失计算检查（带数值稳定性改进）
5. src/loss/focal_loss.py - Focal Loss检查（带数值稳定性改进）
6. src/models/ssc_module_nag.py - 梯度检查（仅检查）

重要提示
--------
1. 所有检查都是"仅检查，不修复"（除数据加载和损失函数计算外）
2. 检查到异常时会输出详细日志
3. 只有在严重异常（如损失为NaN）时才会抛出异常并中断
4. 大部分异常情况会记录警告但继续执行训练

优势
-----
1. 精确定位问题发生的位置
2. 详细的统计信息帮助分析问题
3. 不干扰正常训练流程
4. 便于后续根据检查结果修复根源问题

下一步
-----
1. 运行训练并观察日志输出
2. 根据日志信息定位具体问题
3. 分析问题产生的原因
4. 针对性地修复根源问题
"""
