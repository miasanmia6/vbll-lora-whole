import os
import pickle
import random
from tqdm import tqdm
import torchvision.datasets as dset
from .utils import Datum, DatasetBase

# CIFAR-10 的 Prompt 模板
template = ['a photo of a {}.']

class CIFAR10(DatasetBase):
    dataset_dir = 'cifar10'

    def __init__(self, root, num_shots):
        # 🛑 [修复 1] 强制处理空路径与绝对路径
        if not root or root.strip() == "":
            print("[Warning] 'root' argument is empty. Defaulting to './data'")
            root = "./data"
        
        # 强制转为绝对路径，避免相对路径带来的混淆
        root = os.path.abspath(root)
        
        # 1. 拼接路径
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.image_dir = os.path.join(self.dataset_dir, 'images')
        
        print(f"\n[Debug] Verified Data Path: {self.image_dir}")

        # 2. 检查 train 目录是否存在
        train_dir = os.path.join(self.image_dir, 'train')
        
        if not os.path.exists(train_dir):
            print(f"[Warning] Train dir not found at: {train_dir}")
            print(f"          Trying to auto-extract to: {root}")
            # 🛑 [修复 2] 传入修正后的绝对路径 root
            self.extract_cifar_images(root)
            
        # 再次检查
        if not os.path.exists(train_dir):
            print(f"❌ Error: Auto-extraction failed. Train dir still missing: {train_dir}")
            raise FileNotFoundError(f"Directory missing: {train_dir}")

        # 3. 读取全部数据
        train_all, test_all = self.read_data()
        
        if len(train_all) == 0:
            raise ValueError(f"❌ Error: No images found in {train_dir}")

        # 4. 执行 8:2 分割
        random.seed(1) 
        random.shuffle(train_all)
        split_idx = int(0.8 * len(train_all))
        train_source = train_all[:split_idx]
        val_source = train_all[split_idx:]

        # 5. 生成 Few-shot
        train_fewshot = self.generate_fewshot_dataset(train_source, num_shots=num_shots)
        val = val_source 

        super().__init__(train_x=train_fewshot, val=val, test=test_all)
        self.template = template

    def extract_cifar_images(self, root):
        print(f"Extracting CIFAR-10 images to: {root}")
        
        # 使用 torchvision 下载
        # 注意：dset.CIFAR10 会自动处理 dataset_dir 这一层
        try:
            train_set = dset.CIFAR10(root=root, train=True, download=True)
            test_set = dset.CIFAR10(root=root, train=False, download=True)
        except Exception as e:
            print(f"❌ Torchvision Download Failed: {e}")
            return

        # 手动保存为 png 结构
        for dataset, split in [(train_set, 'train'), (test_set, 'test')]:
            split_dir = os.path.join(self.image_dir, split)
            os.makedirs(split_dir, exist_ok=True)

            for i, (img, label_idx) in enumerate(tqdm(dataset, desc=f"Saving {split} pngs")):
                class_name = dataset.classes[label_idx]
                class_dir = os.path.join(split_dir, class_name)
                os.makedirs(class_dir, exist_ok=True)
                
                save_path = os.path.join(class_dir, f"{split}_{i:05d}.png")
                if not os.path.exists(save_path):
                    img.save(save_path)

    def read_data(self):
        class_names = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        
        train_items = []
        test_items = []
        
        for split in ['train', 'test']:
            split_dir = os.path.join(self.image_dir, split)
            if not os.path.exists(split_dir):
                continue
            
            for label, classname in enumerate(class_names):
                class_dir = os.path.join(split_dir, classname)
                if not os.path.exists(class_dir):
                    continue
                
                filenames = os.listdir(class_dir)
                filenames.sort()
                
                for filename in filenames:
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                        impath = os.path.join(class_dir, filename)
                        item = Datum(impath=impath, label=label, classname=classname)
                        if split == 'train':
                            train_items.append(item)
                        else:
                            test_items.append(item)

        print(f"[Info] Loaded {len(train_items)} training images and {len(test_items)} test images.")
        return train_items, test_items