FROM pytorch/pytorch:2.7.0-cuda12.4-cudnn9-runtime
LABEL maintainer="dataton_speaker"
LABEL description="Robust speaker recognition inference"


RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsox-dev \
        sox \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /solution

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/
COPY inference.py .
COPY train_augmented.py .

RUN python -c "\
from speechbrain.inference.speaker import EncoderClassifier; \
EncoderClassifier.from_hparams( \
    source='speechbrain/spkrec-ecapa-voxceleb', \
    savedir='/solution/pretrained_models/spkrec-ecapa-voxceleb' \
)" || echo '[WARN] SpeechBrain model pre-download skipped (no network?)'

ENTRYPOINT ["python", "inference.py"]
CMD [ \
    "--model_type", "speechbrain", \
    "--model_path", "/solution/pretrained_models/spkrec-ecapa-voxceleb", \
    "--test_csv", "/data/test_public.csv", \
    "--data_dir", "/data/", \
    "--output", "/data/submission.csv", \
    "--multi_chunk", \
    "--chunk_seconds", "4.0", \
    "--chunk_stride", "2.0", \
    "--mean_sub", \
    "--batch_size", "64" \
]
