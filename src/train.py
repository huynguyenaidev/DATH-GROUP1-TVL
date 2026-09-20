import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from dataset import BilingualDataset, causual_mask
from model import transformer_building

from config import get_config, get_weights_file_path

from tqdm import tqdm
import warnings
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.download import load_iwslt_data
def get_all_sen(ds, lang_key):
    for item in ds:
        yield item[lang_key]

def get_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=['[UNK]', '[PAD]', '[SOS]', '[EOS]'], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sen(ds, lang), trainer=trainer)
        Path('tokenizer').mkdir(parents=True,exist_ok=True)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_ds(config):
    raw_splits = load_iwslt_data()

    train_raw = raw_splits['train']
    val_raw = raw_splits['validation']

    if config['debug']:
        train_raw = train_raw[:200]
        val_raw = val_raw[:max(10,20)]

    
    # Build tokenizer
    tokenizer_src = get_tokenizer(config, train_raw, 'src')
    tokenizer_targ = get_tokenizer(config, train_raw, 'tgt')
    # Train/Validation = 9/1
    # train_ds_size = int(0.9*len(ds_raw))
    # val_ds_size = len(ds_raw) - train_ds_size
    # train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size])

    train_ds = BilingualDataset(
        train_raw, tokenizer_src, tokenizer_targ, 
        config['lang_src'], config['lang_targ'], config['seq_len']
    )
    val_ds = BilingualDataset(
        val_raw, tokenizer_src, tokenizer_targ, 
        config['lang_src'], config['lang_targ'], config['seq_len']
    )

    

    max_len_src = 0
    max_len_targ = 0

    for item in train_raw:
        src_ids = tokenizer_src.encode(item['src']).ids
        targ_ids = tokenizer_targ.encode(item['tgt']).ids
        max_len_src = max(max_len_src, len(src_ids))
        max_len_targ = max(max_len_targ, len(targ_ids))

    print("Max length of sentences in source language: ", max_len_src)
    print("Max length of sentences in target language: ", max_len_targ)

    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_targ

def get_model(config, vocab_src_len, vocab_targ_len):
    model = transformer_building(vocab_src_len, vocab_targ_len, config['seq_len'], config['seq_len'], config['d_model'])
    return model

def train_model(config):
    if not torch.cuda.is_available():
        raise Exception("You are not using GPU")

    device = torch.device('cuda')
    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_targ = get_ds(config)
    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_targ.get_vocab_size()).to(device)
    writer = SummaryWriter(config['experiment_name'])
    optimizer = torch.optim.Adam(model.parameters(), lr= config['lr'], eps=1e-9)

    initial_epoch = 0
    global_step = 0
    if config['preload']:
        model_filename = get_weights_file_path(config, config['preload'])
        print(f"Preload model {model_filename}")
        state = torch.load(model_filename)
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']

    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'), label_smoothing=0.1).to(device)

    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Processing epoch{epoch}")

        for batch in batch_iterator:

            encoder_input = batch['encoder_input'].to(device) # (B, seq_len)
            decoder_input = batch['decoder_input'].to(device) # (B, seq_len)
            encoder_mask = batch['encoder_mask'].to(device) # (B, 1, 1, seq_len)
            decoder_mask = batch['decoder_mask'].to(device) # (B, 1, 1, seq_len, seq_len)

            encoder_output = model.encode(encoder_input, encoder_mask) # b x seq_len x d_model
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask) # b x seq_len x d_model

            projection_output = model.project(decoder_output) # b x seq_len x targ_vocab_size

            label = batch['label'].to(device) # b x seq_len
            # b x seq_len x targ_vocab_size - > b x seq x targ_vocab_size
            loss = loss_fn(projection_output.view(-1, tokenizer_targ.get_vocab_size()), label.view(-1))
            batch_iterator.set_postfix({f"loss": f"{loss.item():6.3f}"})

            writer.add_scalar('train loss', loss.item(), global_step)
            writer.flush()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1

        # Run evaluation
        run_evaluation(model, val_dataloader, tokenizer_src, tokenizer_targ, config['seq_len'], device, lambda x: batch_iterator.write(x), global_step, writer)
        model_filename = get_weights_file_path(config, f'{epoch:2d}')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step

        }, model_filename)

def greedy_decode(model, src, src_mask, tokenizer_src, tokenizer_targ, max_len, device):
    sos_idx = tokenizer_src.token_to_id('[SOS]')
    eos_idx = tokenizer_src.token_to_id('[EOS]')

    # Precompute ehe encoder output and reuse for every token from the decoder
    encoder_output = model.encode(src, src_mask)

    # Initialize the decoder input with the sos token
    decoder_input = torch.empty(1,1).fill_(sos_idx).type_as(src).to(device)

    while True:
        if decoder_input.size(1) == max_len:
            break

        decoder_mask = causual_mask(decoder_input.size(1)).type_as(src_mask).to(device)

        # Caculate the output of the decoder
        out = model.decode(encoder_output, src_mask, decoder_input, decoder_mask)

        # Return the probabilyty of 
        prob = model.project(out[:,-1])

        # select the token with the max prob
        _, next_word = torch.max(prob, dim=1)

        decoder_input = torch.cat([decoder_input, torch.empty(1,1).type_as(src).fill_(next_word.item()).to(device)], dim=1)

        if next_word == eos_idx:
            break
    return decoder_input.squeeze(0) #b x 1 x len_out
    
def run_evaluation(model, validation_ds, tokenizer_src, tokenizer_targ, max_len, device, print_msg, global_state, writer, num_example=2):
    model.eval()
    count = 0

    source_text = []
    excepted = []
    predicted = []

    console_width = 80
    with torch.no_grad():
        for batch in validation_ds:
            count+=1
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)

            assert encoder_input.size(0) == 1
            model_output = greedy_decode(model,encoder_input,encoder_mask, tokenizer_src, tokenizer_targ, max_len, device)

            src_text = batch['src_text'][0]
            targ_text = batch['targ_text'][0]
            model_out_text = tokenizer_targ.decode(model_output.detach().cpu().numpy())

            source_text.append(src_text)
            excepted.append(targ_text)
            predicted.append(model_out_text)

            print_msg('-'*console_width)
            print_msg(f"Source: {src_text}")
            print_msg(f"Target: {targ_text}")
            print_msg(f"Predict: {model_out_text}")
            if count == num_example:
                break
    # If want to calculate the metric can use
    if writer:
        # ^^ later Torch.metrics
        pass
           
if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    config = get_config(False)
    train_model(config)


