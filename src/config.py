import os
import torch
from pathlib import Path

class Config:
    seed = 42

    max_seq_len = 64
    batch_size = 32
    epoch = 25
    num_workers = 0

    d_model = 384
    dropout = 0.15
    h = 8
    dff = 1536
    N = 4

    beta1 = 0.9
    beta2 = 0.98
    eps = 1e-9
    accum_steps = 4
    warmup_steps = 3000

    root_data_path = Path("data/iwslt15_en_vi")
    tokenizer_root_path = Path("tokenizer")
    weight_dir = Path("weights")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v == None:
                continue
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                raise ValueError(f"Tham số không hợp lệ: {k}")
        assert self.d_model % self.h == 0, "d_model phải chia hết cho h"
        seed_everything(self.seed)

    def get_weights_file_path(self, epoch: str):
        p = self.weight_dir / f"{self.max_seq_len}_{self.batch_size}_{self.h}_{self.dff}_{self.N}"
        p.mkdir(parents=True, exist_ok=True)
        return p / f"{epoch}.pt"

def seed_everything(seed: int = 42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False