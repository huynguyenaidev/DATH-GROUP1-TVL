import os
import sys

curr_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(curr_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch
from src.config import *

global_step = 0
train_loss = []
valid_loss = []

def get_lr(step, cfg):
    step = max(step, 1)
    return (cfg.d_model ** -0.5) * min(step ** -0.5, step * (cfg.warmup_steps ** -1.5))

def train(model, tgt_tokenizer, loss_fn, optimizer, batch_iter, cfg):
    global global_step
    total_loss = 0.0
    num_batches = len(batch_iter)
    if num_batches == 0:
        print("DataLoader is empty!")
        return

    remainder = num_batches % cfg.accum_steps
    last_group_start = num_batches - remainder
    optimizer.zero_grad()

    for i, batch in enumerate(batch_iter):
        encoder_input = batch["encoder_input"].to(cfg.device, non_blocking=True)
        decoder_input = batch["decoder_input"].to(cfg.device, non_blocking=True)
        src_mask = batch["encoder_mask"].to(cfg.device, non_blocking=True)
        tgt_mask = batch["decoder_mask"].to(cfg.device, non_blocking=True)
        label = batch["label"].to(cfg.device, non_blocking=True)

        current_accum = remainder if (remainder != 0 and i >= last_group_start) else cfg.accum_steps

        with torch.amp.autocast(device_type=cfg.device.type, dtype=torch.bfloat16, enabled=(cfg.device.type == "cuda")):
            encoder_output = model.encode(encoder_input, src_mask)
            decoder_output = model.decode(encoder_output, decoder_input, src_mask, tgt_mask)
            output = model.project(decoder_output)
            raw_loss = loss_fn(output.view(-1, tgt_tokenizer.get_vocab_size()), label.view(-1))
            loss = raw_loss / current_accum

        loss.backward()
        total_loss += raw_loss.item()

        if (i + 1) % cfg.accum_steps == 0 or (i + 1) == num_batches:
            global_step += 1
            lr_curr = get_lr(global_step, cfg)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_curr

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        batch_iter.set_postfix({"loss": f"{raw_loss.item():6.3f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

    avg_loss = total_loss / num_batches
    train_loss.append(avg_loss)
    print(f"Train Loss: {avg_loss:.4f}")

def eval(model, dataloader, loss_fn, cfg):
    num_batches = len(dataloader)
    if num_batches == 0:
        print("DataLoader is empty!")
        return 0.0

    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            encoder_input = batch["encoder_input"].to(cfg.device, non_blocking = True)
            decoder_input = batch["decoder_input"].to(cfg.device, non_blocking = True)
            encoder_mask = batch['encoder_mask'].to(cfg.device, non_blocking = True)
            decoder_mask = batch['decoder_mask'].to(cfg.device, non_blocking = True)
            label = batch['label'].to(cfg.device, non_blocking = True)

            with torch.amp.autocast(device_type=cfg.device.type, dtype=torch.bfloat16, enabled=(cfg.device.type == "cuda")):
                encoder_output = model.encode(encoder_input, encoder_mask)
                decoder_output = model.decode(encoder_output, decoder_input, encoder_mask, decoder_mask)
                logits = model.project(decoder_output)
                loss = loss_fn(logits.view(-1, logits.size(-1)), label.view(-1))
            
            total_loss += loss.item()
    
        avg_loss = total_loss / num_batches
        valid_loss.append(avg_loss)
        print(f"Valid loss: {avg_loss:.4f}")

    return avg_loss