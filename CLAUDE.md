# Контекст проекта для Claude

## Что это

Решение соревнования по распознаванию диктора (Speaker Recognition), устойчивому к шумам, реверберации, far-field записям и искажениям кодеков. Метрика — Precision@10.

## Данные

- `datasets/train.csv` — 673,277 записей, 11,053 спикера (`speaker_id,filepath`)
- `datasets/test_public.csv` — 134,697 тестовых записей (только `filepath`)
- `datasets/baseline.onnx` — baseline ECAPA-TDNN (512ch, 192-dim, CrossEntropy)
- Тренировочные аудио: 9 частей `train_part_1..9.tar.gz` (только часть 1 скачана)
- Тестовые аудио: `test_public.tar.gz` → распаковать в `datasets/test_public/`

### Распаковка данных

**Linux/macOS:**
```bash
tar -xzf datasets/test_public.tar.gz -C datasets/
tar -xzf datasets/train_part_1.tar.gz -C datasets/
# остальные части аналогично
```

**Windows 10/11 (PowerShell):**
```powershell
tar -xzf datasets\test_public.tar.gz -C datasets\
tar -xzf datasets\train_part_1.tar.gz -C datasets\
```

**Windows — если tar не работает:** использовать 7-Zip (правой кнопкой → распаковать).

## Архитектура решения

- **Модель**: ECAPA-TDNN **1024 каналов, 256-dim** (vs baseline 512/192) — `src/model.py`
- **Лосс**: **AAM-Softmax** (ArcFace margin=0.2, scale=30) — `src/aam_softmax.py`
- **Аугментации**: MUSAN (шум/музыка/речь), RIR (реверберация), codec (µ-law/GSM), bandpass, speed perturbation — `src/augmentations.py`
- **Инференс**: multi-chunk averaging (4s чанки, шаг 2s) + mean subtraction + FAISS GPU

## Запуск инференса

```bash
# Baseline ONNX
python inference.py --model_type onnx --model_path datasets/baseline.onnx \
    --test_csv datasets/test_public.csv --data_dir datasets/ --output submission.csv

# SpeechBrain pretrained (лучше baseline, скачает модель автоматически)
python inference.py --model_type speechbrain \
    --model_path speechbrain/spkrec-ecapa-voxceleb \
    --test_csv datasets/test_public.csv --data_dir datasets/ \
    --output submission_sb.csv --multi_chunk --mean_sub

# Fine-tuned модель (после обучения)
python inference.py --model_type pytorch \
    --model_path experiments/ecapa1024_aam/model_best.pt \
    --config configs/train_augmented.json \
    --test_csv datasets/test_public.csv --data_dir datasets/ \
    --output submission_best.csv --multi_chunk --mean_sub
```

## Запуск обучения

```bash
# Скачать MUSAN + RIR для аугментаций (опционально но важно)
bash download_noise_data.sh datasets/

# Распаковать все части train
bash prepare_train_parts.sh datasets/

# Обучение (30 эпох, на A40 ~8-12ч)
python train_augmented.py --config configs/train_augmented_with_noise.json
```

## Приоритеты следующих шагов

1. Запустить SpeechBrain инференс → получить первый нормальный score
2. Распаковать train_part_1..9 на сервере
3. Обучить ECAPA-1024 с аугментациями (configs/train_augmented_with_noise.json)
4. Запустить инференс с fine-tuned моделью + multi_chunk + mean_sub
5. Опционально: AS-Norm (`--as_norm`)

## Сервер организаторов

- Ubuntu 20.04, Python 3.13, Nvidia A40 (45GB), CUDA 12.9
- Запуск через Docker или `python inference.py`
- faiss-gpu работает на Linux (нет конфликта OpenMP как на macOS)
