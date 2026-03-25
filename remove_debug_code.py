"""
移除调试代码，恢复原始简洁版本
备份文件已保存在 backup_debug_code/ 目录
"""
import re

def clean_ssc_loss():
    """清理 src/loss/ssc_loss.py 中的调试代码"""
    file_path = "src/loss/ssc_loss.py"
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 移除 check_tensor 函数定义（第13-46行）
    content = re.sub(
        r'def check_tensor\(tensor, name, raise_on_error=True\):.*?return has_error\n\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    # 移除所有 check_tensor 调用
    content = re.sub(r'\s*check_tensor\([^)]+\)\n', '', content)
    
    # 移除所有 print 语句
    content = re.sub(r'\s*print\(f?".*?"\)\n', '', content)
    content = re.sub(r'\s*print\(f?\'.*?\'\)\n', '', content)
    content = re.sub(r'\s*print\("=".*?\)\n', '', content)
    
    # 移除数值检查代码块
    content = re.sub(
        r'\s*# 检查数值稳定性\n.*?raise ValueError\("NaN detected in chamfer_sqrt after sqrt operation"\)\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    content = re.sub(
        r'\s*# 检查预测值的范围.*?\n.*?print\(f"警告:.*?\)\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    content = re.sub(
        r'\s*# 检查标签值是否有效.*?\n.*?print\(f"警告:.*?\)\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    content = re.sub(
        r'\s*# 检查损失值是否有效\n.*?raise ValueError\("NaN detected in segmentation loss"\)\n.*?raise ValueError\("Inf detected in segmentation loss"\)\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✓ 已清理 {file_path}")

def clean_ssc_module_nag():
    """清理 src/models/ssc_module_nag.py 中的调试代码"""
    file_path = "src/models/ssc_module_nag.py"
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 移除 check_gradient 函数和 GradientMonitor 类
    content = re.sub(
        r'def check_gradient\(tensor, name, raise_on_error=True\):.*?return has_error\n\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    content = re.sub(
        r'class GradientMonitor:.*?def remove_hooks\(self\):.*?self\.hooks = \[\]\n\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    # 移除 gradient_monitor 初始化
    content = re.sub(
        r'\s*self\.gradient_monitor = GradientMonitor\(\)\n',
        '',
        content
    )
    
    # 移除所有 print 语句
    content = re.sub(r'\s*print\(f?".*?"\)\n', '', content)
    content = re.sub(r'\s*print\(f?\'.*?\'\)\n', '', content)
    content = re.sub(r'\s*print\(f?"="\*80\)\n', '', content)
    
    # 移除梯度监控相关代码
    content = re.sub(
        r'\s*# 前几个batch启用梯度监控\n.*?self\.gradient_monitor\.register_hooks\(self\.net\)\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    content = re.sub(
        r'\s*# 移除梯度监控钩子\n.*?self\.gradient_monitor\.remove_hooks\(\).*?\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    # 移除 epoch 开始/结束的打印
    content = re.sub(
        r'    def on_train_epoch_start\(self\):.*?print\(f"\{\'=\'\*80\}\\n"\)\n\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    content = re.sub(
        r'    def on_train_epoch_end\(self\):.*?print\(f"\\n\{\'=\'\*80\}"\)\n\n',
        '',
        content,
        flags=re.DOTALL
    )
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✓ 已清理 {file_path}")

def main():
    print("="*70)
    print("移除调试代码")
    print("="*70)
    print("\n备份文件位置: backup_debug_code/")
    print("\n开始清理...\n")
    
    clean_ssc_loss()
    clean_ssc_module_nag()
    
    print("\n" + "="*70)
    print("清理完成！")
    print("="*70)
    print("\n如需恢复调试代码，可以从 backup_debug_code/ 目录恢复：")
    print("  cp backup_debug_code/ssc_loss.py.debug src/loss/ssc_loss.py")
    print("  cp backup_debug_code/ssc_module_nag.py.debug src/models/ssc_module_nag.py")

if __name__ == "__main__":
    main()
