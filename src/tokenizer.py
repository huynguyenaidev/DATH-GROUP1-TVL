from tokenizers import Tokenizer, pre_tokenizers, trainers, normalizers, decoders
from tokenizers.models import BPE

SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]

def build_bpe_tokenizer(iterator, vocab_size: int):
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=False
    )
    tokenizer.train_from_iterator(iterator, trainer=trainer)
    return tokenizer
