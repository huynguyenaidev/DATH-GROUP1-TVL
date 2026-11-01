import sys
import torch
import warnings
from pathlib import Path
from tokenizers import Tokenizer
from dataset import BilingualDataset
from torch.utils.data import DataLoader
from torchmetrics import BLEUScore
from tqdm import tqdm
from model import transformer_building
from config import get_config, get_weights_file_path
from train import greedy_decode

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from data.download import load_iwslt_data


def run_test(epoch: str = "0", debug: bool = False):
    # Device chay test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load config
    config = get_config(debug)

    tokenizer_src_path = Path(config["tokenizer_file"].format('src'))
    if not tokenizer_src_path.exists():
        raise FileNotFoundError(f"Could not found: {tokenizer_src_path}")
    tokenizer_src = Tokenizer.from_file(str(tokenizer_src_path))

    tokenizer_tgt_path = Path(config["tokenizer_file"].format('tgt'))
    if not tokenizer_src_path.exists():
        raise FileNotFoundError(f"Could not found: {tokenizer_tgt_path}")
    tokenizer_tgt = Tokenizer.from_file(str(tokenizer_tgt_path))

    test_data = load_iwslt_data()['test']
    if debug:
        test_data = test_data[:50]

    test_ds = BilingualDataset(
        test_data,
        tokenizer_src,
        tokenizer_tgt,
        config['lang_src'],
        config['lang_targ'],
        config['seq_len']
    )

    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    model = transformer_building(
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size(),
        config['seq_len'],
        config['seq_len'],
        config['d_model']
    ).to(device)
    
    model_path = get_weights_file_path(config, epoch)
    if not Path(model_path).exists():
        try:
            model_path_spaced = get_weights_file_path(config, f"{int(epoch):2d}")
            if Path(model_path_spaced).exists():
                model_path = model_path_spaced
        except ValueError:
            pass

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Could not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    # BLEU score
    bleu_metric = BLEUScore(n_gram=4, smooth=True)
    bleu_metric.reset()
    samples_to_save = []

    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc="Đang đánh giá")):
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)

            # Chạy Greedy Decode
            model_output = greedy_decode(
                model,
                encoder_input,
                encoder_mask,
                tokenizer_src,
                tokenizer_tgt,
                config['seq_len'],
                device
            )

            # Giải mã IDs ra câu chữ (loại bỏ token đặc biệt)
            pred_text = tokenizer_tgt.decode(
                model_output.detach().cpu().numpy(),
                skip_special_tokens=True
            ).strip()

            src_text = batch['src_text'][0].strip()
            targ_text = batch['targ_text'][0].strip()

            # TorchMetrics yêu cầu:
            # - preds: List[str] -> [pred_text]
            # - targets: List[List[str]] -> [[targ_text]]
            bleu_metric.update([pred_text], [[targ_text]])

            # Lưu lại mẫu để in ra file
            samples_to_save.append({
                "index": i + 1,
                "src": src_text,
                "ref": targ_text,
                "pred": pred_text
            })
    

    bleu_score = bleu_metric.compute().item() * 100
    return bleu_score

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    print(f"BLEU Score: {run_test("0", True)}")