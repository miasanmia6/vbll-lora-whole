import os
from datasets.cifar10 import CIFAR10

def main():
    root_path = "./data"  # 您希望保存数据的路径
    
    print(f"🚀 开始准备 CIFAR-10 数据集...")
    print(f"📂 数据将保存在: {os.path.abspath(root_path)}")
    
    # 初始化数据集类，这会自动触发下载和解压逻辑
    # num_shots=16 只是为了满足 init 参数，这里主要为了解压
    dataset = CIFAR10(root=root_path, num_shots=16)
    
    print("\n✅ 数据准备完成！")
    print(f"训练集+验证集数量: {len(dataset.train_x) + len(dataset.val)}") # 应该是 50000
    print(f"测试集数量: {len(dataset.test)}")       # 应该是 10000
    
    # 验证一下文件结构是否正确
    check_path = os.path.join(root_path, "cifar10", "images", "train", "airplane")
    if os.path.exists(check_path):
        files = os.listdir(check_path)
        print(f"🔍 检查目录: {check_path}")
        print(f"   -> 包含 {len(files)} 张图片 (示例: {files[0]})")
    else:
        print(f"❌ 警告: 目录 {check_path} 未找到，请检查解压逻辑。")

if __name__ == "__main__":
    main()