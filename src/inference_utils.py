import os
import pandas as pd
import torch.nn.utils.rnn as rnn_utils
from torch.utils.data import Dataset
from src.dataset import load_audio

class TestDataset(Dataset):
    def __init__(self, csv_path, sample_rate, base_dir):
        self.df = pd.read_csv(csv_path)
        self.sample_rate = sample_rate
        self.base_dir = base_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        original_path = row['filepath']
        
        path_parts = str(original_path).replace('\\', '/').split('/')
        if len(path_parts) >= 2:
            clean_path = f"{path_parts[-2]}/{path_parts[-1]}"
        else:
            clean_path = original_path

        if not os.path.isabs(clean_path) and self.base_dir:
            path = os.path.normpath(os.path.join(self.base_dir, clean_path))
        else:
            path = clean_path

        waveform = load_audio(path, self.sample_rate)
        
        max_length = self.sample_rate * 10
        if waveform.shape[0] > max_length:
            waveform = waveform[:max_length]
            
        return waveform, original_path

def collate_fn_pad(batch):
    waveforms = [item[int(0)] for item in batch]
    filepaths = [item[int(1)] for item in batch]
    waveforms_padded = rnn_utils.pad_sequence(waveforms, batch_first=True, padding_value=0.0)
    return waveforms_padded, filepaths