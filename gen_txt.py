import torch
import clip
import os
import shutil
import tarfile
import zipfile
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from PIL import Image
from torchvision.datasets import ImageFolder, Flowers102
from torchvision.datasets.utils import download_url

# 引入项目模块
from datasets.cifar10 import CIFAR10
from clip.model import VBLL_CLIP
from ba_model import BayesAdapter_CLIP
from utils import clip_classifier
from loralib.utils import apply_lora, load_lora
from run_utils import set_random_seed

# ==============================================================================
# 🛑 扁平文件夹加载器 (iSUN 必须使用这个)
# ==============================================================================
class FlatFolderDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.samples = [] 
        
        if not os.path.exists(root):
            raise FileNotFoundError(f"Folder not found: {root}")
            
        print(f"   🔎 Scanning flat folder: {root} ...")
        valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        # 过滤出所有图片文件
        for f in os.listdir(root):
            if f.lower().endswith(valid_exts):
                # (路径, 伪标签0)
                self.samples.append((os.path.join(root, f), 0))
                
        if len(self.samples) == 0:
            raise RuntimeError(f"Found 0 images in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
        except:
            img = Image.new('RGB', (224, 224))
        
        if self.transform:
            img = self.transform(img)
        return img, label

# ==============================================================================
# 1. 数据集注册表 (添加 iSUN)
# ==============================================================================
DATASET_CONFIGS = {
    # 🟢 新增 iSUN 配置
    'isun': {
        'type': 'image_folder',
        'filename': 'iSUN.tar.gz',
        'extract_name': 'iSUN'
    },
    'lsun_resize': {
        'type': 'image_folder',
        'filename': 'LSUN_resize.tar.gz',
        'extract_name': 'LSUN_resize'
    },
    'lsun': { 
        'type': 'image_folder',
        'filename': 'LSUN.tar.gz',
        'extract_name': 'LSUN'
    },
    'sun397': {
        'type': 'image_folder',
        'filename': 'SUN397.tar.gz',
        'extract_name': 'SUN397'
    },
    'inat': {
        'type': 'image_folder',
        'filename': 'val.tar.gz',
        'extract_name': 'val'
    },
    'dtd': {
        'type': 'image_folder',
        'filename': 'dtd-r1.0.1.tar.gz',
        'url': 'https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz',
        'extract_name': 'dtd',
        'sub_dir': 'images'
    },
    'tiny_imagenet': {
        'type': 'image_folder',
        'filename': 'tiny-imagenet-200.zip',
        'url': 'http://cs231n.stanford.edu/tiny-imagenet-200.zip',
        'extract_name': 'tiny-imagenet-200',
        'splits': ['train', 'val', 'test']
    },
    'flowers102': {'type': 'torchvision', 'class': Flowers102},
}

# ==============================================================================
# 2. 配置区域
# ==============================================================================
class Config:
    def __init__(self):
        # 🟢 设置为 iSUN
        self.ood_dataset = 'isun' 
        
        self.dataset = 'cifar10'
        self.shots = 16
        self.seed = 1
        self.backbone = 'ViT-B/16'
        
        # 你的根目录 (包含 iSUN.tar.gz)
        self.root_path = '/root/autodl-tmp/CLIP-LoRA-VBLL'
        
        self.output_dir = f'./softmax_scores/{self.ood_dataset}'
        self.save_path = './output_checkpoints' 
        self.filename = 'lora_weights'
        self.ba_weights_path = f"output/{self.dataset}/Bayes/{self.shots}shots/seed{self.seed}/best_ba_model.pth"

        self.params = ['q', 'k', 'v']
        self.r = 2
        self.alpha = 1
        self.dropout_rate = 0.25
        self.encoder = 'both'
        self.position = 'all'

# ==============================================================================
# 3. 通用数据加载器
# ==============================================================================
def extract_archive(archive_path, extract_root):
    print(f"   🔨 Extracting {os.path.basename(archive_path)}...")
    if archive_path.endswith('.tar.gz') or archive_path.endswith('.tar'):
        with tarfile.open(archive_path, 'r:*') as tar:
            tar.extractall(path=extract_root)
    elif archive_path.endswith('.zip'):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_root)
    print("   ✅ Extraction complete.")

def get_ood_loader(args, transform):
    key = args.ood_dataset
    if key not in DATASET_CONFIGS:
        return None
    
    cfg = DATASET_CONFIGS[key]
    data_root = os.path.join(args.root_path, 'data')
    print(f">> [OOD Loader] Preparing {key.upper()}...")

    # A. Torchvision 原生
    if cfg['type'] == 'torchvision':
        try:
            d_class = cfg['class']
            datasets = []
            splits = ['train', 'test', 'val'] 
            for s in splits:
                try: datasets.append(d_class(root=data_root, split=s, download=True, transform=transform))
                except: pass
            return DataLoader(ConcatDataset(datasets), batch_size=128, shuffle=False, num_workers=4)
        except: return None

    # B. 通用文件夹加载
    elif cfg['type'] == 'image_folder':
        # 1. 路径准备
        archive_path = os.path.join(data_root, cfg['filename'])
        root_archive_path = os.path.join(args.root_path, cfg['filename'])
        # 优先检测根目录下的压缩包
        if not os.path.exists(archive_path) and os.path.exists(root_archive_path):
            archive_path = root_archive_path

        dataset_dir = os.path.join(data_root, cfg['extract_name'])
        
        # 2. 解压
        if not os.path.exists(dataset_dir):
            if os.path.exists(archive_path):
                print(f"   📦 Found archive: {archive_path}")
                extract_archive(archive_path, data_root)
            elif cfg.get('url'):
                os.makedirs(data_root, exist_ok=True)
                download_url(cfg['url'], data_root, cfg['filename'])
                extract_archive(os.path.join(data_root, cfg['filename']), data_root)
            else:
                print(f"   ❌ File not found: {cfg['filename']}")
                return None
        
        # 3. 确定最终加载路径
        target_path = dataset_dir
        if 'sub_dir' in cfg: target_path = os.path.join(dataset_dir, cfg['sub_dir'])
        
        if 'splits' in cfg:
            datasets = []
            for s in cfg['splits']:
                p = os.path.join(dataset_dir, s)
                if os.path.exists(p):
                    try: datasets.append(ImageFolder(p, transform=transform))
                    except: datasets.append(FlatFolderDataset(p, transform=transform))
            if datasets:
                full = ConcatDataset(datasets)
                print(f"   ✅ Loaded {len(full)} images from splits.")
                return DataLoader(full, batch_size=128, shuffle=False, num_workers=4)

        # 4. 智能探测多级目录
        if os.path.exists(os.path.join(target_path, cfg['extract_name'])):
             target_path = os.path.join(target_path, cfg['extract_name'])

        # 5. 尝试加载 (FlatFolder 应该会被触发)
        try:
            # iSUN 通常没有子文件夹，ImageFolder 会失败
            ds = ImageFolder(target_path, transform=transform)
            print(f"   ✅ [Standard] Loaded {len(ds)} images (hierarchical).")
        except Exception as e:
            print(f"   ⚠️ Standard load failed ({e}). Trying Flat Mode for iSUN...")
            try:
                # 降级到 FlatFolderDataset
                ds = FlatFolderDataset(target_path, transform=transform)
                print(f"   ✅ [Flat Mode] Loaded {len(ds)} images directly from folder.")
            except Exception as e2:
                print(f"   ❌ Both load methods failed. Last error: {e2}")
                return None

        return DataLoader(ds, batch_size=128, shuffle=False, num_workers=4)

# ==============================================================================
# 4. 模型与推理
# ==============================================================================
class DatasetWrapper(Dataset):
    def __init__(self, data_source, transform=None):
        self.data_source = data_source
        self.transform = transform
    def __len__(self): return len(self.data_source)
    def __getitem__(self, idx):
        if hasattr(self.data_source, 'samples'): 
            img_path, _ = self.data_source.samples[idx]
        else: 
            item = self.data_source[idx]
            img_path = item.impath
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            image = Image.new('RGB', (224, 224))
        if self.transform: image = self.transform(image)
        return image, 0

def run_inference(model, loader, model_type='ba', temp=1.0, device='cuda'):
    model.eval()
    scores = []
    try:
        logit_scale = model.clip_model.logit_scale.exp().item() if model_type == 'vbll' else model.logit_scale.exp().item()
    except: logit_scale = 100.0

    print(f"   -> Inference ({model_type})...")
    with torch.no_grad():
        for batch in tqdm(loader, leave=False):
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(device)
            with torch.cuda.amp.autocast():
                if model_type == 'ba':
                    logits = model(images, n_samples=20).mean(dim=1)
                    probs = torch.softmax(logits, dim=-1)
                elif model_type == 'vbll':
                    feat = model.encode_image(images)
                    feat = feat / feat.norm(dim=-1, keepdim=True)
                    outs = model.vbll_inference((logit_scale * feat).float(), temperature=temp)
                    probs = outs.predictive if hasattr(outs, 'predictive') else outs
            scores.extend(probs.max(dim=1)[0].cpu().numpy())
    return scores

def save_scores(scores, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        for s in scores: f.write(f"0, 0, {s:.8f}\n")
    print(f"   ✅ Saved to: {filename}")

def load_ba_model(args, dataset, device):
    print(f"   -> Loading BA from: {args.ba_weights_path}")
    clip_model, _ = clip.load(args.backbone, device=device)
    ba_model = BayesAdapter_CLIP(clip_model, num_classes=dataset.num_classes)
    txt_feat = clip_classifier(dataset.classnames, dataset.template, clip_model, normalize=False)
    ba_model.initialize_adapter(txt_feat.float())
    ba_model.cuda()
    if os.path.exists(args.ba_weights_path):
        ba_model.ba_layer.load_state_dict(torch.load(args.ba_weights_path))
    else: print("❌ BA Weights missing!")
    return ba_model

def load_vbll_model(args, num_classes, device):
    print(f"   -> Loading VBLL from: {args.save_path}")
    clip_model, _ = clip.load(args.backbone, device=device)
    vbll_model = VBLL_CLIP(clip_model, num_classes=num_classes).cuda()
    apply_lora(args, vbll_model.clip_model)
    vbll_model.cuda()
    try:
        temp = load_lora(args, [], vbll_layer=vbll_model.vbll_layer)
        temp = float(temp[0]) if isinstance(temp, tuple) else float(temp)
        print(f"   ✅ Loaded VBLL. T={temp:.4f}")
        return vbll_model, temp
    except: return None, 1.0

# ==============================================================================
# 5. 主程序
# ==============================================================================
def main():
    args = Config()
    device = "cuda"
    set_random_seed(args.seed)
    
    print(f"{'='*60}")
    print(f"🚀 Universal OOD Benchmark V2 (iSUN Ready)")
    print(f"   ID:  {args.dataset}")
    print(f"   OOD: {args.ood_dataset.upper()}")
    print(f"{'='*60}\n")

    # 1. Prepare Data
    print(">> [1/3] Preparing Data...")
    _, preprocess = clip.load(args.backbone)
    
    cifar_root = os.path.join(args.root_path, 'data')
    raw_id = CIFAR10(cifar_root, args.shots)
    id_loader = DataLoader(DatasetWrapper(raw_id.test, transform=preprocess), batch_size=128, shuffle=False, num_workers=4)
    
    ood_loader = get_ood_loader(args, preprocess)
    if ood_loader is None: return

    # 2. BayesAdapter
    print("\n>> [2/3] BayesAdapter...")
    ba_model = load_ba_model(args, raw_id, device)
    save_scores(run_inference(ba_model, id_loader, 'ba', device=device), f"{args.output_dir}/confidence_Base_In.txt")
    save_scores(run_inference(ba_model, ood_loader, 'ba', device=device), f"{args.output_dir}/confidence_Base_Out.txt")
    del ba_model
    torch.cuda.empty_cache()

    # 3. VBLL
    print("\n>> [3/3] VBLL...")
    vbll_model, temp = load_vbll_model(args, raw_id.num_classes, device)
    if vbll_model:
        save_scores(run_inference(vbll_model, id_loader, 'vbll', temp, device=device), f"{args.output_dir}/confidence_Our_In.txt")
        save_scores(run_inference(vbll_model, ood_loader, 'vbll', temp, device=device), f"{args.output_dir}/confidence_Our_Out.txt")

    print(f"\n✅ All Done! Output: {args.output_dir}")

if __name__ == '__main__':
    main()