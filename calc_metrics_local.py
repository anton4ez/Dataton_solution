"""
Локальный скрипт расчёта Precision@K для submission.csv.

Использование:
    python calc_metrics_local.py \
        --submission submission.csv \
        --train_csv datasets/train.csv \
        --test_csv  datasets/test_public.csv \
        --ks 1,5,10,50

Работает только если у тебя есть файл с метками тестовых данных.
В соревновании тестовые метки скрыты — этот скрипт для валидации
на train-данных (split) или когда метки известны.

Если метки test не известны — запустить на val-сплите:
    python calc_metrics_local.py \
        --submission experiments/ecapa1024_aam/val_submission.csv \
        --labels_csv experiments/ecapa1024_aam/val_split.csv \
        --ks 1,10,50
"""

import argparse
import numpy as np
import pandas as pd

from src.metrics import precision_at_k_from_indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True,
                        help="submission.csv (filepath, neighbours)")
    parser.add_argument("--labels_csv", default=None,
                        help="CSV with filepath and speaker_id columns (for test labels)")
    parser.add_argument("--ks", default="1,10,50",
                        help="Comma-separated K values")
    args = parser.parse_args()

    ks = [int(k) for k in args.ks.split(",")]

    sub_df = pd.read_csv(args.submission)
    print(f"Submission rows: {len(sub_df)}")

    if args.labels_csv:
        labels_df = pd.read_csv(args.labels_csv)
        # Map filepath → speaker_id
        fp2spk = dict(zip(labels_df["filepath"], labels_df["speaker_id"]))
        fp2idx = {fp: i for i, fp in enumerate(sub_df["filepath"].tolist())}

        speakers = sorted(set(fp2spk.values()))
        spk2label = {s: i for i, s in enumerate(speakers)}

        labels_arr = np.array([
            spk2label.get(fp2spk.get(fp, ""), -1)
            for fp in sub_df["filepath"]
        ])

        # Parse neighbours
        indices = []
        for nb_str in sub_df["neighbours"]:
            indices.append([int(x) for x in str(nb_str).split(",")])
        indices = np.array(indices, dtype=np.int64)

        k_max = max(ks)
        if indices.shape[1] < k_max:
            raise ValueError(f"Submission has only {indices.shape[1]} neighbours, need {k_max}")

        metrics = precision_at_k_from_indices(indices, labels_arr, ks=ks)
        for k, v in sorted(metrics.items(), key=lambda x: int(x[0].split("@")[1])):
            print(f"  {k}: {v:.4f} ({v*100:.2f}%)")
    else:
        print("No --labels_csv provided. Cannot compute metrics.")
        print("Pass --labels_csv to a CSV with filepath and speaker_id columns.")


if __name__ == "__main__":
    main()
