import os
import shutil
from tqdm import tqdm

# === НАСТРОЙКИ ПУТЕЙ ===
BASE_DIR = r"C:\IT\VScode\dataton"
UNZIPPED_DIR = os.path.join(BASE_DIR, "weights", "data", "unzipped")

TARGET_MEGA_DIR = os.path.join(UNZIPPED_DIR, "train_mega")

SOURCE_DIRS = [
    os.path.join(UNZIPPED_DIR, "train_part_4", "train"),
    os.path.join(UNZIPPED_DIR, "train_part_5", "train"),
    os.path.join(UNZIPPED_DIR, "train_part_6", "train"),
    os.path.join(UNZIPPED_DIR, "train_part_7", "train"),
    os.path.join(UNZIPPED_DIR, "train_part_8", "train"),
    os.path.join(UNZIPPED_DIR, "train_part_9", "train"),
    os.path.join(UNZIPPED_DIR, "train_part_10", "train"),
]

def merge_datasets():
    os.makedirs(TARGET_MEGA_DIR, exist_ok=True)
    print(f"Мега-папка готова: {TARGET_MEGA_DIR}\n")

    total_files_moved = 0

    for src_dir in SOURCE_DIRS:
        if not os.path.exists(src_dir):
            print(f"Пропуск: папка не найдена -> {src_dir}")
            continue
            
        print(f"Обработка архива: {os.path.basename(os.path.dirname(src_dir))}")
        
        speakers = [d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, d))]
        
        for speaker_folder in tqdm(speakers, desc="Перенос дикторов"):
            src_speaker_path = os.path.join(src_dir, speaker_folder)
            tgt_speaker_path = os.path.join(TARGET_MEGA_DIR, speaker_folder)

            if not os.path.exists(tgt_speaker_path):
                shutil.move(src_speaker_path, tgt_speaker_path)
                total_files_moved += len(os.listdir(tgt_speaker_path))
            else:
                audio_files = os.listdir(src_speaker_path)
                for file in audio_files:
                    src_file = os.path.join(src_speaker_path, file)
                    tgt_file = os.path.join(tgt_speaker_path, file)
                    
                    if not os.path.exists(tgt_file):
                        shutil.move(src_file, tgt_file)
                        total_files_moved += 1
                
                if not os.listdir(src_speaker_path):
                    os.rmdir(src_speaker_path)

    print(f"\nГотово! Успешно перемещено файлов: {total_files_moved}")
    print("Теперь можно обновить пути в 02_train_cuda.ipynb и запускать обучение!")

if __name__ == "__main__":
    merge_datasets()