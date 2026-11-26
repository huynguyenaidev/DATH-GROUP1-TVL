import os
import sys

curr_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(curr_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch
from src.config import *
from src.model import *
from torchmetrics.text import BLEUScore
from tqdm import tqdm

def greedy_decode(model, src, src_mask, tokenizer_targ, cfg):
    # Lấy token [SOS] và [EOS] từ tokenizer đích (Target) vì decoder sinh từ trong ngôn ngữ đích
    sos_idx = tokenizer_targ.token_to_id('[SOS]')
    eos_idx = tokenizer_targ.token_to_id('[EOS]')
    pad_idx = tokenizer_targ.token_to_id('[PAD]')

    # Tính toán trước output của Encoder và tái sử dụng cho từng bước Decode
    batch_size = src.size(0)
    encoder_output = model.encode(src, src_mask)

    # Khởi tạo chuỗi đầu vào của Decoder với token [SOS]
    decoder_input = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=cfg.device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=cfg.device)

    while True:
        if decoder_input.size(1) == cfg.max_seq_len:
            break

        # Tạo trực tiếp ma trận tam giác dưới (causal mask) khớp kiểu dữ liệu và device
        seq_len = decoder_input.size(1)
        causal_mask = torch.tril(torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device=cfg.device))
        decoder_pad_mask = (decoder_input != pad_idx).unsqueeze(1).unsqueeze(2)
        decoder_mask = causal_mask & decoder_pad_mask

        # Tính toán output của Decoder
        out = model.decode(encoder_output, decoder_input, src_mask, decoder_mask)
        prob = model.project(out[:, -1])
        next_word = torch.argmax(prob, dim=1)

        next_word = torch.where(finished, pad_idx, next_word)
        decoder_input = torch.cat([decoder_input, next_word.unsqueeze(1)], dim=1)

        finished |= (next_word == eos_idx)
        if finished.all():
            break

    return decoder_input.squeeze(0) if batch_size == 1 else decoder_input

def normalize_bleu_text(text: str, tgt_tokenizer) -> str:
    cleaned = text.strip()
    normalizer = getattr(tgt_tokenizer, "normalizer", None)
    if normalizer is not None:
        return normalizer.normalize_str(cleaned)
    return cleaned.lower()

def run_test(model = None, src_tokenizer = None, cfg = None, tgt_tokenizer = None, epoch: int = 0, dataloader = None, n_gram: int = 4, lowercase: bool = True):
    eval_model = model
    if eval_model is None:
        if epoch is not None:
            model_path = cfg.get_weights_file_path(epoch)

        eval_model = Transformer(src_tokenizer, tgt_tokenizer, cfg).to(cfg.device)
        checkpoint = torch.load(model_path, map_location=cfg.device, weights_only=True)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            eval_model.load_state_dict(checkpoint["model_state_dict"])
        else:
            eval_model.load_state_dict(checkpoint)

    eval_model.eval()

    bleu_metric = BLEUScore(n_gram=n_gram, smooth=True)
    bleu_metric.reset()

    with torch.no_grad():
        for batch in dataloader:
            encoder_inputs = batch['encoder_input'].to(cfg.device, non_blocking=True)
            encoder_masks = batch['encoder_mask'].to(cfg.device, non_blocking=True)
            targ_texts = batch['targ_text']


            with torch.amp.autocast(device_type=cfg.device.type, dtype=torch.bfloat16, enabled=(cfg.device.type == "cuda")):
                batch_outputs = greedy_decode(
                    eval_model,
                    encoder_inputs,
                    encoder_masks,
                    tgt_tokenizer,
                    cfg
                )

                if batch_outputs.dim() == 1:
                    batch_outputs = batch_outputs.unsqueeze(0)

                batch_preds = [
                    text.strip() for text in tgt_tokenizer.decode_batch(
                        batch_outputs.cpu().tolist(), skip_special_tokens=True
                    )
                ]
                if lowercase:
                    batch_preds = [normalize_bleu_text(t, tgt_tokenizer) for t in batch_preds]
                    batch_targets = [[normalize_bleu_text(t, tgt_tokenizer)] for t in targ_texts]
                else:
                    batch_targets = [[t.strip()] for t in targ_texts]
            
            bleu_metric.update(batch_preds, batch_targets)

    bleu_score = bleu_metric.compute().item() * 100
    return bleu_score