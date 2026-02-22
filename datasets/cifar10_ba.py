import os
import pickle
import random
import torchvision.datasets as dset
from tqdm import tqdm

# 1. 修正导入路径：从 dassl 导入核心组件
from dassl.data.datasets import DATASET_REGISTRY, Datum, DatasetBase

# CIFAR-10 的 Prompt 模板
template = ['a photo of a {}.']

# 2. 添加注册装饰器 (必须！)
@DATASET_REGISTRY.register()
class CIFAR10_FewShot(DatasetBase):
    """
    CIFAR10 Dataset with 8:2 Train/Val Split.
    """
    dataset_dir = 'cifar10'

    # 3. 修正构造函数：接收 cfg 对象
    def __init__(self, cfg):
        # 从 cfg 中提取参数
        root = os.path.abspath(os.path.expanduser(cfg.DATASET.ROOT))
        num_shots = cfg.DATASET.NUM_SHOTS
        
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        # 图片解压后的存放目录
        self.image_dir = os.path.join(self.dataset_dir, 'images')
        
        # 1. 自动下载并解压图片 (如果还没解压过)
        # 这里需要传入 root，因为 torchvision 会在 root 下查找 cifar-10-batches-py
        if not os.path.exists(self.image_dir):
            self.extract_cifar_images(root)

        # 2. 读取全部数据
        train_all, test_all = self.read_data()

        # 3. 执行 8:2 分割
        # 固定随机种子确保复现
        random.seed(1) 
        random.shuffle(train_all)

        split_idx = int(0.8 * len(train_all)) # 80% 处切分
        
        train_source = train_all[:split_idx] # 前 80% 用于采样 Few-shot
        val_source = train_all[split_idx:]   # 后 20% 用作验证集

        # 4. 生成 Few-shot 训练集
        # 如果 num_shots >= 1，进行采样；如果是 -1 (全量)，则使用全部 train_source
        if num_shots >= 1:
            train_fewshot = self.generate_fewshot_dataset(train_source, num_shots=num_shots)
        else:
            train_fewshot = train_source
        
        # 验证集使用全量分割出来的部分
        val = val_source 

        # 初始化父类
        super().__init__(train_x=train_fewshot, val=val, test=test_all)
        
        self.template = template

    def extract_cifar_images(self, root):
        """
        利用 torchvision 下载并解压出 png 图片
        """
        print("Extracting CIFAR-10 images to disk (one-time setup)...")
        
        # 下载数据 (torchvision 会自动处理下载)
        train_set = dset.CIFAR10(root=root, train=True, download=True)
        test_set = dset.CIFAR10(root=root, train=False, download=True)

        # 定义保存路径
        train_dir = os.path.join(self.image_dir, 'train')
        test_dir = os.path.join(self.image_dir, 'test')

        for dataset, split_dir in [(train_set, train_dir), (test_set, test_dir)]:
            os.makedirs(split_dir, exist_ok=True)
            
            # 遍历 dataset (image, label_idx)
            for i, (img, label_idx) in enumerate(tqdm(dataset, desc=f"Extracting to {split_dir}")):
                class_name = dataset.classes[label_idx]
                # 创建类别文件夹
                class_dir = os.path.join(split_dir, class_name)
                os.makedirs(class_dir, exist_ok=True)
                
                # 保存图片
                save_path = os.path.join(class_dir, f"{i:05d}.png")
                # 只有文件不存在时才保存，节省时间
                if not os.path.exists(save_path):
                    img.save(save_path)

    def read_data(self):
        class_names = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        
        train_items = []
        test_items = []
        
        # 遍历解压后的文件夹
        for split in ['train', 'test']:
            split_dir = os.path.join(self.image_dir, split)
            
            # 这里的 label 索引要和 class_names 对应
            # torchvision 的 classes 顺序通常是字母序，我们这里手动指定顺序
            # 务必确保文件夹名字和 class_names 里的字符串一致
            
            for label, classname in enumerate(class_names):
                class_dir = os.path.join(split_dir, classname)
                if not os.path.exists(class_dir):
                    continue
                
                filenames = os.listdir(class_dir)
                filenames.sort()
                
                for filename in filenames:
                    if filename.endswith('.png'):
                        impath = os.path.join(class_dir, filename)
                        item = Datum(
                            impath=impath,
                            label=label,
                            classname=classname
                        )
                        if split == 'train':
                            train_items.append(item)
                        else:
                            test_items.append(item)

        return train_items, test_items