import os
import re
import numpy as np
import pandas as pd
import torch
import random
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch
from tqdm import tqdm
from pathlib import Path

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def worker_init_fn(worker_id):
    seed = 42 + worker_id
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

def get_clean_id(filepath):
    name = os.path.basename(filepath)
    name = re.sub(r'^(Positive|Negative)[_-]', '', name)
    name = re.sub(r'\.(pt|csv|npy)$', '', name, flags=re.IGNORECASE)
    return name.strip()

def get_random_samples(ids, labels, n=500):

    if len(ids) != len(labels):
        raise ValueError("ids和labels的长度必须相同")
    
    if n > len(ids):
        print(f"警告: 请求的样本数({n})大于可用样本数({len(ids)})，将返回所有样本")
        n = len(ids)
    
    # 方法1：使用zip和random.sample
    paired = list(zip(ids, labels))
    selected = random.sample(paired, n)
    new_ids, new_labels = zip(*selected)
    
    return list(new_ids), list(new_labels)

# ====================== dataset & collate ======================
class MultimodalPeptideDataset(Dataset):
    def __init__(self, ESM2_DIR, PROTT5_DIR, GRAPH_DIR, HYPER_DIR, ids, labels, use_hyper=True, key_folder="train"):
        self.use_hyper = use_hyper
        self.samples = []
        for pid, label in tqdm(zip(ids, labels), total=len(ids), desc="Loading", leave=False):
            is_pos = (label == 1)
            folder = f"{key_folder}_pos" if is_pos else f"{key_folder}_neg"
            prefix = "Positive" if is_pos else "Negative"

            esm = pd.read_csv(os.path.join(ESM2_DIR, folder, f"{prefix}_{pid}.csv"), header=None).values.astype(np.float32)
            prott5 = pd.read_csv(os.path.join(PROTT5_DIR, folder, f"{prefix}_{pid}.csv"), header=0).values.astype(np.float32)
            g = torch.load(os.path.join(GRAPH_DIR, folder, f"{prefix}_{pid}.pt"), map_location='cpu', weights_only=False)
            hyper = torch.load(os.path.join(HYPER_DIR, folder, f"{prefix}_{pid}.pt"), map_location='cpu', weights_only=False)

            sample = {
                'x_esm': torch.nan_to_num(torch.tensor(esm)),      # 2560
                'x_prott5': torch.nan_to_num(torch.tensor(prott5)),        # 1024
                
                'x_graph': g.x.float(),                   # 1152
                'pos': getattr(g, 'pos', None),
                'edge_index': g.edge_index,
                'edge_attr': getattr(g, 'edge_attr', None),
                
                'x_hyper': hyper.x.float(),   # 553
                'hyperedge_index': hyper.hyperedge_index,

                'y': torch.tensor([label], dtype=torch.float32)
            }
            self.samples.append(sample)

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return Data(**self.samples[idx])

def collate_fn(batch):
    batched = Batch.from_data_list(batch)
    if any(hasattr(b, 'hyperedge_index') and b.hyperedge_index is not None for b in batch):
        node_ptr = [0]
        hyper_ptr = [0]
        for b in batch:
            node_ptr.append(node_ptr[-1] + b.x_hyper.size(0))
            num_hyperedges = int(b.hyperedge_index[1].max().item()) + 1 if (hasattr(b, 'hyperedge_index') and b.hyperedge_index is not None and b.hyperedge_index.numel() > 0) else 0
            hyper_ptr.append(hyper_ptr[-1] + num_hyperedges)
        hyper_list = []
        for i, b in enumerate(batch):
            if hasattr(b, 'hyperedge_index') and b.hyperedge_index is not None:
                h = b.hyperedge_index.clone()
                h[0] = h[0] + node_ptr[i]
                h[1] = h[1] + hyper_ptr[i]
                hyper_list.append(h)
        if hyper_list:
            batched.hyperedge_index = torch.cat(hyper_list, dim=1)
    return batched