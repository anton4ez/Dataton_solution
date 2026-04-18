import os
import random
from typing import Tuple, Union
import numpy as np
import pandas as pd
import torch
import torchaudio  
from torch.utils.data import Dataset

if getattr(torchaudio, 'set_audio_backend', None) is None:
    torchaudio.set_audio_backend = lambda x: None

try:
    from speechbrain.processing.speech_augmentation import EnvCorrupt
except ImportError:
    EnvCorrupt = None

def load_audio(filepath: str, sample_rate: int) -> torch.Tensor:
    """
    Загружает аудиофайл, конвертирует его в моно и ресемплирует до нужной частоты.

    В случае ошибки чтения файла (например, битый файл) возвращает тензор,
    заполненный нулями (длиной 3 секунды).

    Аргументы:
        filepath (str): Путь к аудиофайлу.
        sample_rate (int): Целевая частота дискретизации (например, 16000).

    Возвращает:
        torch.Tensor: Одномерный тензор (waveform) с аудиоданными.
    """
    try:
        waveform, sr = torchaudio.load(filepath)
        
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
            
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
            
        return waveform.squeeze(0)
        
    except Exception as e:
            print(f"ОШИБКА ЧТЕНИЯ АУДИО: {e}")
            return torch.zeros(sample_rate * 3, dtype=torch.float32)

def apply_speed_perturbation(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """
    Изменяет скорость аудио на 0.9x, 1.0x или 1.1x (Windows Safe).
    
    Вместо использования библиотеки sox, использует математический трюк 
    с изменением частоты дискретизации при ресемплинге.
    """
    speeds = [0.9, 1.0, 1.1]
    speed = random.choice(speeds)
    
    if speed == 1.0:
        return waveform
        
    virtual_sr = int(sample_rate * speed)
    resampler = torchaudio.transforms.Resample(orig_freq=virtual_sr, new_freq=sample_rate)
    return resampler(waveform)

def get_chunk(
    waveform: Union[torch.Tensor, np.ndarray],
    chunk_len: Union[Tuple[int, int], int],
    random_chunk: bool = True,
):
    """
    Вырезает или генерирует фрагмент (чанк) аудио заданной длины.

    Если исходное аудио короче нужного размера, оно зацикливается (tile) до нужной длины.
    Если аудио длиннее — вырезается фрагмент (случайный или строго с начала).

    Аргументы:
        waveform (torch.Tensor | np.ndarray): Исходный аудиосигнал.
        chunk_len (tuple[int, int] | int): Требуемая длина чанка в сэмплах. 
            Если передан кортеж, длина выбирается случайно из этого диапазона.
        random_chunk (bool, опционально): Если True, стартовая позиция чанка 
            выбирается случайно (для аугментации на трейне). Если False, 
            чанк берется с самого начала. По умолчанию True.

    Возвращает:
        torch.Tensor: Обработанный фрагмент аудио строго заданного размера.
    """
    ndim = len(waveform.shape)
    is_torch = False

    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().numpy()
        is_torch = True

    if ndim == 2:
        waveform = waveform[0]

    data_len = len(waveform)

    if isinstance(chunk_len, Tuple):
        chunk_len = int(np.random.uniform(*chunk_len))

    if data_len >= chunk_len:
        chunk_start = 0
        if random_chunk:
            chunk_start = random.randint(0, data_len - chunk_len)
        waveform = waveform[chunk_start : chunk_start + chunk_len]
    elif data_len > 0:
        repeat_factor = chunk_len // data_len + 1
        waveform = np.tile(waveform, repeat_factor)
        waveform = waveform[:chunk_len]
    else:
        print("Trying to pad an audio of zero length.")
        waveform = np.zeros(chunk_len, dtype=np.float32)

    if ndim == 2:
        waveform = waveform[None, :]
    if is_torch:
        waveform = torch.tensor(waveform)

    return waveform

class SpeakerDataset(Dataset):
    """
    PyTorch Dataset для задачи верификации/идентификации дикторов.

    Загружает аудиофайлы на основе переданного DataFrame, нарезает их на чанки 
    и применяет аугментации "на лету" (шумы MUSAN, реверберацию RIR и изменение скорости).
    Включает встроенную логику фильтрации: автоматически сканирует директорию 
    и оставляет в выборке только те файлы, которые физически существуют на диске.

    Аргументы:
        df (pd.DataFrame): Таблица с разметкой. Должна содержать колонку с путями.
        sample_rate (int): Частота дискретизации (например, 16000).
        chunk_seconds (float): Длина извлекаемого аудиофрагмента (чанка) в секундах.
        is_train (bool): Режим обучения (True) или валидации/инференса (False). 
            В режиме обучения включаются аугментации.
        base_dir (str | None, опционально): Корневая папка, где лежат аудиофайлы.
        filepath_col (str, опционально): Название колонки с путями к файлам в DataFrame.
        speaker_id_col (str, опционально): Название колонки с ID дикторов в DataFrame.
        noise_dir (str, опционально): Путь к папке с датасетами шумов MUSAN и RIR.
        apply_noise (bool): Включить ли наложение шумов (работает только если is_train=True).
        apply_speed (bool): Включить ли изменение скорости (работает только если is_train=True).
    """
    def __init__(
        self,
        df: pd.DataFrame,
        sample_rate: int,
        chunk_seconds: float,
        is_train: bool,
        base_dir: str | None = None,
        filepath_col: str = "filepath",
        speaker_id_col: str = "speaker_id",
        noise_dir: str = "data/noise", # Путь к папке с шумами MUSAN и RIR
        apply_noise: bool = False,     # ФЛАГ: Наложение шумов
        apply_speed: bool = False      # ФЛАГ: Изменение скорости
    ):
        full_df = df.copy()
        self.file_col = filepath_col
        self.spk_col = speaker_id_col
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * float(chunk_seconds))
        self.is_train = is_train
        self.base_dir = base_dir
        
        self.apply_noise = apply_noise
        self.apply_speed = apply_speed

        assert self.file_col in full_df.columns, f"Column '{self.file_col}' not found"
        self.has_sid = self.spk_col in full_df.columns

        if self.has_sid:
            speakers = sorted(full_df[self.spk_col].unique())
            self.speaker_to_label = {spk: i for i, spk in enumerate(speakers)}
        else:
            self.speaker_to_label = {}
        self.num_speakers = len(self.speaker_to_label)

        self.corrupter = None
        if self.is_train and self.apply_noise and EnvCorrupt is not None:
            rir_path = os.path.join(noise_dir, "RIRs")
            musan_speech = os.path.join(noise_dir, "musan", "speech")
            musan_noise = os.path.join(noise_dir, "musan", "noise")
            
            if os.path.exists(rir_path) and os.path.exists(musan_noise):
                self.corrupter = EnvCorrupt(
                    openrir_folder=rir_path,
                    babble_prob=0.7,
                    reverb_prob=0.7,
                    noise_prob=0.7,
                    babble_folder=musan_speech,
                    noise_folder=musan_noise
                )
                print("SpeechBrain EnvCorrupt активирован (вероятность 0.7)!")

        print(f"Индексация файлов в {self.base_dir}...")
        
        valid_suffixes = set()
        for root, dirs, files in os.walk(self.base_dir):
            for f in files:
                full_path = os.path.join(root, f).replace('\\', '/')
                parts = full_path.split('/')
                if len(parts) >= 2:
                    valid_suffixes.add(f"{parts[-2]}/{parts[-1]}")

        def check_path(csv_path):
            p = str(csv_path).replace('\\', '/')
            parts = p.split('/')
            if len(parts) >= 2:
                return f"{parts[-2]}/{parts[-1]}" in valid_suffixes
            return p in valid_suffixes
            
        exists_mask = full_df[self.file_col].apply(check_path)
        self.df = full_df[exists_mask].reset_index(drop=True)
        
        if 'just_filename' in self.df.columns:
            self.df = self.df.drop(columns=['just_filename'])
            
        print(f"Готово! Найдено РЕАЛЬНЫХ файлов: {len(self.df)} (из {len(full_df)} общих)")

    def __len__(self):
        """
        Возвращает количество реально найденных на диске аудиофайлов в датасете.
        """
        return len(self.df)

    def __getitem__(self, idx: int):
        """
        Загружает аудиофайл по индексу, нарезает его на чанк и применяет аугментации 
        (если датасет находится в режиме is_train=True).

        Аргументы:
            idx (int): Индекс строки в отфильтрованном DataFrame.

        Возвращает:
            tuple: (waveform, label), где 
                waveform (torch.Tensor) — обработанный фрагмент аудио,
                label (int) — целочисленный ID диктора (или -1, если разметки нет).
        """
        row = self.df.iloc[idx]
        original_path = row[self.file_col]
        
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
        
        if self.is_train and self.apply_speed:
            waveform = apply_speed_perturbation(waveform, self.sample_rate)
            
        waveform = get_chunk(waveform, self.num_samples, self.is_train)
        
        if self.is_train and self.apply_noise and self.corrupter is not None:
            lengths = torch.ones(1)
            waveform = self.corrupter(waveform.unsqueeze(0), lengths).squeeze(0)

        if self.has_sid:
            spk = row[self.spk_col]
            label = self.speaker_to_label[spk]
        else:
            label = -1
            
        return waveform, label