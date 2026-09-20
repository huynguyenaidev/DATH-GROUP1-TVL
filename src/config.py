from pathlib import Path

def get_config(debug: bool=False):
    if debug:
        return {
            'batch_size': 8,
            'num_epochs': 2,
            'lr': 1e-5,
            'seq_len': 350,
            'd_model': 512,
            'lang_src': 'en',
            'lang_targ': 'vi',
            'dataset_script': 'data/mt_eng_vietnamese.py',
            'model_folder': 'weights_debug',
            'model_filename': 'transformer_debug',
            'preload': None,
            'tokenizer_file': 'tokenizer/tokenizer_{0}_debug.json',
            'experiment_name': 'run/transformer_debug',
            'debug':debug
        }
    return {
        'batch_size': 8,
        'num_epochs': 20,
        'lr': 1e-5,
        'seq_len': 350,
        'd_model': 512,
        'lang_src': 'en',
        'lang_targ': 'vi',
        'dataset_script': 'data/mt_eng_vietnamese.py',
        'model_folder': 'weights',
        'model_filename': 'transformer',
        'preload': None,
        'tokenizer_file': 'tokenizer_{0}.json',
        'experiment_name': 'run/transformer',
        'debug':debug
    }
def get_weights_file_path(config, epoch: str):
    model_folder  = config['model_folder']
    model_basename = config['model_filename']
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path('.')/model_folder/model_filename)