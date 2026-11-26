import os
import sys
import argparse

os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
curr_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(curr_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.config import *
from src.dataset import *
from src.tokenizer import *
from src.model import *
import src.train as training
from src.test import *

from tqdm import tqdm
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)

    parser.add_argument("--d_model", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--h", type=int, default=None)
    parser.add_argument("--dff", type=int, default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--no_pe", action="store_true")
    parser.add_argument("--pre_norm", action="store_true")

    parser.add_argument("--beta1", type=float, default=None)
    parser.add_argument("--beta2", type=float, default=None)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--accum_steps", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)

    parser.add_argument("--root_data_path", type=Path, default=None)
    parser.add_argument("--tokenizer_root_path", type=Path, default=None)
    parser.add_argument("--weight_dir", type=Path, default=None)
    return parser.parse_args()

def transformer(cfg):
    print(f"Using device: {cfg.device}")
    if cfg.device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

    data = load_dataset(cfg.root_data_path)

    cfg.tokenizer_root_path.mkdir(parents=True, exist_ok=True)
    src_tok_path = cfg.tokenizer_root_path / "tokenizer_src.json"
    tgt_tok_path = cfg.tokenizer_root_path / "tokenizer_tgt.json"

    if src_tok_path.exists() and tgt_tok_path.exists():
        src_tokenizer = Tokenizer.from_file(str(src_tok_path))
        tgt_tokenizer = Tokenizer.from_file(str(tgt_tok_path))
    else:
        src_tokenizer = build_bpe_tokenizer((item["src"] for item in data["train"]), vocab_size=16000)
        src_tokenizer.save(str(src_tok_path))

        tgt_tokenizer = build_bpe_tokenizer((item["tgt"] for item in data["train"]), vocab_size=12000)
        tgt_tokenizer.save(str(tgt_tok_path))

    print(f"Kích thước từ vựng EN: {src_tokenizer.get_vocab_size()}")
    print(f"Kích thước từ vựng VI: {tgt_tokenizer.get_vocab_size()}")

    train_data = TranslationDataset(data["train"], src_tokenizer, tgt_tokenizer, cfg)
    valid_data = TranslationDataset(data["validation"], src_tokenizer, tgt_tokenizer, cfg)
    test_data = TranslationDataset(data["test"], src_tokenizer, tgt_tokenizer, cfg)

    print(f"Số lượng mẫu sau khi lọc câu dài quá {cfg.max_seq_len}:")
    print(f"  Train: {len(train_data)} / {len(data['train'])}")
    print(f"  Valid: {len(valid_data)} / {len(data['validation'])}")
    print(f"  Test : {len(test_data)} / {len(data['test'])}")

    pin_memory = cfg.device.type == "cuda"
    persistent_workers = cfg.num_workers > 0
    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, collate_fn=train_data.collate_fn, pin_memory=pin_memory, persistent_workers=persistent_workers)
    valid_loader = DataLoader(valid_data, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=valid_data.collate_fn, pin_memory=pin_memory, persistent_workers=persistent_workers)
    test_loader = DataLoader(test_data, batch_size=cfg.batch_size, shuffle=False, num_workers=0, collate_fn=test_data.collate_fn, pin_memory=pin_memory)

    model = Transformer(src_tokenizer, tgt_tokenizer, cfg).to(cfg.device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_tokenizer.token_to_id("[PAD]"), label_smoothing=0.1).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), betas=(cfg.beta1, cfg.beta2), eps=cfg.eps)

    training.global_step = 0
    training.train_loss.clear()
    training.valid_loss.clear()

    for num_epoch in range(1, cfg.epoch + 1):
        batch_iterator = tqdm(train_loader, desc=f"Processing epoch {num_epoch}")
        
        model.train()
        training.train(model, tgt_tokenizer, loss_fn, optimizer, batch_iterator, cfg)

        model.eval()
        valid_loss = training.eval(model, valid_loader, loss_fn, cfg)

        torch.save({
            'epoch': num_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': training.global_step,
            'train_loss': training.train_loss[-1],
            'validation_loss': valid_loss
        }, cfg.get_weights_file_path(num_epoch))

    epoch_min_valid_loss = training.valid_loss.index(min(training.valid_loss)) + 1
    BLEU_score = []
    BLEU_score.append(run_test(src_tokenizer=src_tokenizer, cfg=cfg, tgt_tokenizer=tgt_tokenizer, epoch=epoch_min_valid_loss, dataloader=test_loader, n_gram=1))
    BLEU_score.append(run_test(src_tokenizer=src_tokenizer, cfg=cfg, tgt_tokenizer=tgt_tokenizer, epoch=epoch_min_valid_loss, dataloader=test_loader, n_gram=2))
    BLEU_score.append(run_test(src_tokenizer=src_tokenizer, cfg=cfg, tgt_tokenizer=tgt_tokenizer, epoch=epoch_min_valid_loss, dataloader=test_loader, n_gram=4))
    return BLEU_score

if __name__ == "__main__":
    args = parse_args()
    cfg = Config()
    cfg.update(seed = args.seed,
        max_seq_len = args.max_seq_len,
        batch_size = args.batch_size,
        epoch = args.epoch,
        num_workers = args.num_workers,
    
        d_model = args.d_model,
        dropout = args.dropout,
        h = args.h,
        dff = args.dff,
        N = args.N,
        use_pe = False if args.no_pe else None,
        pre_norm = True if args.pre_norm else None,
    
        beta1 = args.beta1,
        beta2 = args.beta2,
        eps = args.eps,
        accum_steps = args.accum_steps,
        warmup_steps = args.warmup_steps,
    
        root_data_path = args.root_data_path,
        tokenizer_root_path = args.tokenizer_root_path,
        weight_dir = args.weight_dir
    )

    score = transformer(cfg)
    n_gram = 1
    for bleu_score in score:
        print(f"BLEU Score (n_gram = {n_gram}) = {bleu_score:.2f}")
        n_gram *= 2
