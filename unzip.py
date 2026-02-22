import os
import tarfile
from tqdm import tqdm

# 指向你截图中展示的那个 train 目录的路径
train_dir = os.path.join('Imagenet', 'images', 'train')

# 获取所有 .tar 文件
tar_files = [f for f in os.listdir(train_dir) if f.endswith('.tar')]

print(f"找到 {len(tar_files)} 个压缩包，准备开始解压...")

for file in tqdm(tar_files):
    # 完整文件路径
    file_path = os.path.join(train_dir, file)
    # 对应的文件夹名称（去掉 .tar 后缀）
    dir_name = os.path.splitext(file)[0]
    dir_path = os.path.join(train_dir, dir_name)

    # 1. 创建文件夹
    os.makedirs(dir_path, exist_ok=True)

    # 2. 解压到该文件夹
    try:
        with tarfile.open(file_path) as tar:
            tar.extractall(path=dir_path)
    except Exception as e:
        print(f"解压 {file} 时出错: {e}")
        continue
        
    # 3. (可选) 解压成功后删除原 tar 包以节省空间
    # os.remove(file_path) 

print("解压完成！")