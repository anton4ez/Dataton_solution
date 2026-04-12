# Speaker Recognition — Robust to Audio Distortions

Решение для соревнования по распознаванию диктора, устойчивому к шумам, реверберации, far-field и кодекам.

## Архитектура

- **Модель**: ECAPA-TDNN (1024 каналов, 256-dim embeddings) — в 2× мощнее baseline
- **Лосс**: AAM-Softmax (ArcFace, margin=0.2, scale=30) — вместо CrossEntropy
- **Аугментации**: шум (MUSAN), реверберация (RIRS_NOISES), codec simulation, speed perturbation
- **Инференс**: multi-chunk averaging + mean subtraction + FAISS GPU поиск

## Структура

```
solution/
├── inference.py              # Основной скрипт инференса (все backends)
├── train_augmented.py        # Обучение с аугментациями и AAM-Softmax
├── convert_to_onnx.py        # Конвертация в ONNX
├── calc_metrics_local.py     # Локальная оценка Precision@K
├── run_inference.sh          # Единая точка запуска (auto-detect модели)
├── download_noise_data.sh    # Скачать MUSAN + RIRS_NOISES
├── prepare_train_parts.sh    # Распаковать все 9 частей train данных
├── src/
│   ├── model.py              # ECAPA-TDNN-1024 + AAM-Softmax голова
│   ├── augmentations.py      # Аугментационный пайплайн
│   ├── aam_softmax.py        # ArcFace / Sub-center ArcFace
│   ├── dataset.py            # Датасет с аугментациями
│   ├── ecapa.py              # Baseline ECAPA-TDNN (512ch)
│   ├── mel_frontend.py       # Log-mel filterbank
│   └── metrics.py            # Precision@K
├── configs/
│   ├── train_augmented.json          # Конфиг без MUSAN/RIR
│   └── train_augmented_with_noise.json # Конфиг с MUSAN+RIR
├── Dockerfile
└── requirements.txt
```

## Быстрый старт

### 1. Установка зависимостей

```bash
# GPU (для сервера)
pip install -r requirements.txt

# CPU (для локальной разработки)
pip install -r requirements_cpu.txt
```

### 2. Подготовка данных

#### Linux / macOS

```bash
# Распаковать тестовые данные
tar -xzf datasets/test_public.tar.gz -C datasets/

# Распаковать все части train (если нужно обучение)
bash prepare_train_parts.sh datasets/

# Скачать данные аугментации (MUSAN ~10GB + RIRS_NOISES ~7GB)
bash download_noise_data.sh datasets/
```

#### Windows 10/11 (PowerShell или CMD)

`tar` встроен в Windows 10+ — открой PowerShell в папке проекта:

```powershell
# Распаковать тестовые данные
tar -xzf datasets\test_public.tar.gz -C datasets\

# Распаковать train_part_1 (и остальные части аналогично)
tar -xzf datasets\train_part_1.tar.gz -C datasets\
tar -xzf datasets\train_part_2.tar.gz -C datasets\
# ... и так для всех 9 частей

# Проверить что файлы на месте
dir datasets\test_public\ | Measure-Object | Select-Object Count
```

> **Если tar не работает** (старая Windows) — используй [7-Zip](https://www.7-zip.org/):
> правой кнопкой на `.tar.gz` → 7-Zip → Распаковать здесь (дважды: сначала .gz → .tar, потом .tar → папка)

#### Windows — .sh скрипты

`.sh` скрипты (`run_inference.sh`, `download_noise_data.sh`) на Windows напрямую не запускаются. Используй одно из:
- **WSL** (Windows Subsystem for Linux) — запускай `bash run_inference.sh` в WSL-терминале
- **Git Bash** — входит в установку Git for Windows, поддерживает bash скрипты
- **Вручную** — просто запускай команды `python inference.py ...` напрямую (см. ниже)

#### Windows — прямой запуск без .sh скриптов

```powershell
# Baseline ONNX
python inference.py --model_type onnx --model_path datasets\baseline.onnx `
    --test_csv datasets\test_public.csv --data_dir datasets\ `
    --output submission_baseline.csv --chunk_seconds 6.0

# SpeechBrain (лучше baseline, скачает модель автоматически ~100MB)
python inference.py --model_type speechbrain `
    --model_path speechbrain/spkrec-ecapa-voxceleb `
    --test_csv datasets\test_public.csv --data_dir datasets\ `
    --output submission_sb.csv --multi_chunk --mean_sub

# Обучение своей модели
python train_augmented.py --config configs\train_augmented.json
```

### 3. Инференс (Linux/macOS — автовыбор лучшей модели)

```bash
bash run_inference.sh
# или явно:
bash run_inference.sh speechbrain speechbrain/spkrec-ecapa-voxceleb \
    datasets/test_public.csv datasets/ submission.csv
```

### 4. Обучение

```bash
# Без MUSAN/RIR (только codec/speed/bandpass аугментации)
python train_augmented.py --config configs/train_augmented.json

# С полными аугментациями (после download_noise_data.sh)
python train_augmented.py --config configs/train_augmented_with_noise.json
```

### 5. Docker (для воспроизводимости)

```bash
# Сборка
docker build -t speaker-id .

# Запуск инференса
docker run --gpus all \
    -v /path/to/data:/data \
    speaker-id \
    --model_type speechbrain \
    --model_path /solution/pretrained_models/spkrec-ecapa-voxceleb \
    --test_csv /data/test_public.csv \
    --data_dir /data/ \
    --output /data/submission.csv \
    --multi_chunk --mean_sub
```

## Параметры inference.py

| Параметр | Описание | По умолчанию |
|---|---|---|
| `--model_type` | `onnx` / `pytorch` / `speechbrain` / `wespeaker` | — |
| `--model_path` | Путь к модели или HuggingFace repo | — |
| `--test_csv` | CSV с путями к тестовым файлам | — |
| `--data_dir` | Базовая директория для аудиофайлов | — |
| `--multi_chunk` | Multi-chunk averaging (рекомендуется) | False |
| `--chunk_seconds` | Длина одного чанка (сек) | 4.0 |
| `--chunk_stride` | Шаг между чанками (сек) | 2.0 |
| `--mean_sub` | Mean subtraction эмбеддингов | False |
| `--as_norm` | Adaptive Score Normalisation | False |
| `--output` | Путь к submission.csv | submission.csv |

## Лицензия используемых моделей

- **SpeechBrain ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`): Apache 2.0
  - Обучена на VoxCeleb1+2 (NOT VoxBlink2)
  - Ссылка: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb

- **WeSpeaker ECAPA-TDNN** (опционально): Apache 2.0
  - Обучена на VoxCeleb2 (NOT VoxBlink2)
  - Ссылка: https://github.com/wenet-e2e/wespeaker
