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
def get_all_sen(ds, lang):
    for item in ds:
        yield item['translation'][lang]

def get_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=['[UNK]', '[PAD]', '[SOS]', '[EOS]'], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sen(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_ds(config):
    ds_raw = load_dataset('opus_books', f'{config['lang_src']}-{config['lang_targ']}',split='train')

    # Build tokenizer
    tokenizer_src = get_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_targ = get_tokenizer(config, ds_raw, config['lang_targ'])
    # Train/Validation = 9/1
    train_ds_size = int(0.9*len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size
    train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size])

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_targ, config['lang_src'], config['lang_targ'], config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_targ, config['lang_src'], config['lang_targ'], config['seq_len'])

    max_len_src = 0
    max_len_targ = 0

    for item in ds_raw:
        src_ids = tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        targ_ids = tokenizer_targ.encode(item['translation'][config['lang_targ']]).ids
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

    for epoch in range(initial_epoch, config['num_epoch']):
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

            loss = loss_fn(projection_output.view(-1, tokenizer_targ.get_vocab_size()))


if __name__ == '__main__':
    sentences = [
        "Hello world",
        "To day is saturday",
        "Go to school"
    ]

    tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(special_tokens=['[UNK]', '[PAD]', '[SOS]', '[EOS]'], min_frequency=1)

    tokenizer.train_from_iterator(sentences, trainer=trainer)

    vocab = tokenizer.get_vocab()
    print("Vocab list")
    for word, idx in vocab.items():
        print(f"ID: {idx}-> word: {word}")

    test_sentences = "to day is sunday"
    encode = tokenizer.encode(test_sentences)

    print("original:", test_sentences)
    print("token:", encode.tokens)
    print("ids:", encode.ids)

    decode = tokenizer.decode(encode.ids)
    print("decode_text:", decode)

