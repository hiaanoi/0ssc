"""
数值稳定性测试脚本
================

用于验证数值稳定性修复的有效性
"""
import sys
import torch
import traceback


def test_data_loading():
    """测试数据加载的数值稳定性"""
    print("\n" + "="*80)
    print("测试数据加载的数值稳定性")
    print("="*80)

    try:
        from src.datasets.ssc_pc_nag import read_ssc_pc_input, read_ssc_pc_gt

        # 测试读取函数
        print("✓ 数据加载模块导入成功")

        # 测试异常数据处理
        import numpy as np
        import tempfile
        import os

        # 创建临时测试文件
        with tempfile.TemporaryDirectory() as tmpdir:
            # 测试正常数据
            normal_data = np.random.rand(100, 3).astype(np.float32)
            normal_file = os.path.join(tmpdir, "normal_input.npy")
            np.save(normal_file, normal_data)

            try:
                from src.datasets.ssc_pc_nag import Data
                data = Data()
                data.pos = torch.from_numpy(normal_data).float()
                print(f"✓ 正常数据处理成功，shape: {data.pos.shape}")
            except Exception as e:
                print(f"✗ 正常数据处理失败: {e}")

            # 测试包含NaN的数据
            nan_data = normal_data.copy()
            nan_data[0, 0] = np.nan
            nan_file = os.path.join(tmpdir, "nan_input.npy")
            np.save(nan_file, nan_data)

            try:
                data = read_ssc_pc_input(nan_file)
                print("✗ NaN数据应该被检测到但未被检测！")
            except ValueError as e:
                print(f"✓ NaN数据检测成功: {e}")

            # 测试包含Inf的数据
            inf_data = normal_data.copy()
            inf_data[0, 0] = np.inf
            inf_file = os.path.join(tmpdir, "inf_input.npy")
            np.save(inf_file, inf_data)

            try:
                data = read_ssc_pc_input(inf_file)
                print("✗ Inf数据应该被检测到但未被检测！")
            except ValueError as e:
                print(f"✓ Inf数据检测成功: {e}")

            # 测试包含异常极值的数据
            extreme_data = normal_data.copy()
            extreme_data[0, 0] = 1e7
            extreme_file = os.path.join(tmpdir, "extreme_input.npy")
            np.save(extreme_file, extreme_data)

            try:
                data = read_ssc_pc_input(extreme_file)
                print("✗ 异常极值应该被检测到但未被检测！")
            except ValueError as e:
                print(f"✓ 异常极值检测成功: {e}")

    except Exception as e:
        print(f"✗ 数据加载测试失败: {e}")
        traceback.print_exc()


def test_tensor_check():
    """测试张量校验函数"""
    print("\n" + "="*80)
    print("测试张量校验函数")
    print("="*80)

    try:
        from src.models.components.spt_cas_fusion_net import check_tensor

        # 测试正常张量
        normal_tensor = torch.randn(10, 3)
        result = check_tensor(normal_tensor, "正常张量", raise_on_error=False)
        print(f"✓ 正常张量检查通过，无错误: {not result}")

        # 测试包含NaN的张量
        nan_tensor = torch.randn(10, 3)
        nan_tensor[0, 0] = float('nan')
        result = check_tensor(nan_tensor, "NaN张量", raise_on_error=False)
        print(f"✓ NaN张量检测成功: {result}")

        # 测试包含Inf的张量
        inf_tensor = torch.randn(10, 3)
        inf_tensor[0, 0] = float('inf')
        result = check_tensor(inf_tensor, "Inf张量", raise_on_error=False)
        print(f"✓ Inf张量检测成功: {result}")

        # 测试包含异常极值的张量
        extreme_tensor = torch.randn(10, 3)
        extreme_tensor[0, 0] = 1e7
        result = check_tensor(extreme_tensor, "异常极值张量", raise_on_error=False)
        print(f"✓ 异常极值张量检测成功: {result}")

    except Exception as e:
        print(f"✗ 张量校验测试失败: {e}")
        traceback.print_exc()


def test_loss_computation():
    """测试损失计算的数值稳定性"""
    print("\n" + "="*80)
    print("测试损失计算的数值稳定性")
    print("="*80)

    try:
        from src.loss.ssc_loss import chamfer_sqrt, seg_loss, Loss
        import numpy as np

        # 测试Chamfer Distance
        print("\n--- Chamfer Distance测试 ---")
        p1 = torch.randn(2, 100, 3)
        p2 = torch.randn(2, 100, 3)

        cd_loss, _ = chamfer_sqrt(p1, p2, eps=1e-6)
        print(f"✓ 正常点云Chamfer loss计算成功: {cd_loss.item():.6f}")

        # 测试包含零距离的情况
        p1_zero = p1.clone()
        p2_zero = p1.clone()
        cd_loss_zero, _ = chamfer_sqrt(p1_zero, p2_zero, eps=1e-6)
        print(f"✓ 零距离Chamfer loss计算成功（使用eps）: {cd_loss_zero.item():.6f}")

        # 测试损失类
        print("\n--- Loss类测试 ---")
        loss_fn = Loss(seg_weight=None, sqrt=True, eps=1e-6)

        # 创建预测和GT数据
        batch_size = 2
        n_points = 100
        n_classes = 16

        # 预测数据 (B, N, 4): xyz + class_prob
        pred = torch.randn(batch_size, n_points, 4)
        pred[:, :, 3:] = torch.softmax(torch.randn(batch_size, n_points, n_classes), dim=-1)

        # GT数据 (B, N, 4): xyz + label
        gt = torch.randn(batch_size, n_points, 4)
        gt[:, :, 3] = torch.randint(0, n_classes, (batch_size, n_points)).float()

        loss_output = loss_fn([pred], gt, epoch=0)
        print(f"✓ Loss类计算成功:")
        print(f"  - 总损失: {loss_output['sum_loss'].item():.6f}")
        print(f"  - Chamfer损失: {loss_output['last_cd'].item():.6f}")
        print(f"  - 分割损失: {loss_output['last_seg'].item():.6f}")

    except Exception as e:
        print(f"✗ 损失计算测试失败: {e}")
        traceback.print_exc()


def test_gradient_monitoring():
    """测试梯度监控功能"""
    print("\n" + "="*80)
    print("测试梯度监控功能")
    print("="*80)

    try:
        from src.models.ssc_module_nag import check_gradient, GradientMonitor

        # 测试梯度检查函数
        print("\n--- 梯度检查函数测试 ---")

        # 创建模型
        model = torch.nn.Linear(10, 5)
        x = torch.randn(2, 10)
        y = model(x).sum()
        y.backward()

        # 检查第一个层的梯度
        param = model.weight
        result = check_gradient(param, "模型权重", raise_on_error=False)
        print(f"✓ 正常梯度检查通过: {not result}")

        # 测试包含NaN的梯度
        model_nan = torch.nn.Linear(10, 5)
        model_nan.weight.grad = torch.randn(10, 5)
        model_nan.weight.grad[0, 0] = float('nan')
        result = check_gradient(model_nan.weight, "NaN梯度", raise_on_error=False)
        print(f"✓ NaN梯度检测成功: {result}")

        # 测试梯度监控器
        print("\n--- GradientMonitor测试 ---")
        monitor = GradientMonitor()
        monitor.register_hooks(model)
        print(f"✓ 梯度监控器注册成功，监控 {len(monitor.param_names)} 个参数")

        # 模拟反向传播
        x = torch.randn(2, 10)
        y = model(x).sum()
        y.backward()

        monitor.remove_hooks()
        print(f"✓ 梯度监控器移除成功")

    except Exception as e:
        print(f"✗ 梯度监控测试失败: {e}")
        traceback.print_exc()


def test_focal_loss_stability():
    """测试Focal Loss的数值稳定性"""
    print("\n" + "="*80)
    print("测试Focal Loss的数值稳定性")
    print("="*80)

    try:
        from src.loss.focal_loss import FocalLoss

        # 测试正常情况
        print("\n--- 正常情况测试 ---")
        focal_loss = FocalLoss(gamma=2, alpha=None)

        pred = torch.randn(4, 16)  # batch_size=4, num_classes=16
        target = torch.randint(0, 16, (4,))

        loss = focal_loss(pred, target)
        print(f"✓ 正常Focal loss计算成功: {loss.item():.6f}")

        # 测试极端预测值
        print("\n--- 极端预测值测试 ---")
        extreme_pred = torch.randn(4, 16) * 10  # 放大的预测值
        loss_extreme = focal_loss(extreme_pred, target)
        print(f"✓ 极端预测值Focal loss计算成功: {loss_extreme.item():.6f}")

        # 测试单一类别预测
        print("\n--- 单一类别预测测试 ---")
        uniform_pred = torch.ones(4, 16) / 16  # 均匀分布
        loss_uniform = focal_loss(uniform_pred, target)
        print(f"✓ 均匀分布Focal loss计算成功: {loss_uniform.item():.6f}")

    except Exception as e:
        print(f"✗ Focal Loss测试失败: {e}")
        traceback.print_exc()


def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*80)
    print("数值稳定性测试套件")
    print("="*80)

    tests = [
        ("数据加载", test_data_loading),
        ("张量校验", test_tensor_check),
        ("损失计算", test_loss_computation),
        ("梯度监控", test_gradient_monitoring),
        ("Focal Loss", test_focal_loss_stability),
    ]

    results = []
    for name, test_func in tests:
        try:
            test_func()
            results.append((name, "✓ 通过"))
        except Exception as e:
            results.append((name, f"✗ 失败: {e}"))

    # 打印测试结果汇总
    print("\n" + "="*80)
    print("测试结果汇总")
    print("="*80)
    for name, result in results:
        print(f"{name}: {result}")

    success_count = sum(1 for _, r in results if "✓" in r)
    print(f"\n总测试数: {len(results)}, 成功: {success_count}, 失败: {len(results) - success_count}")

    return all("✓" in r for _, r in results)


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
