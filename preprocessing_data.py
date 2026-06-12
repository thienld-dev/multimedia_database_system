import soundfile as sf
import librosa
import numpy as np
from pathlib import Path
from scipy.signal import resample_poly
from math import gcd

def normalize_audio(y, target_peak_db=-1.0, target_rms_db=-20.0):
    peak = np.max(np.abs(y))
    if peak == 0:
        return y
    target_peak = 10 ** (target_peak_db / 20)
    y = y * (target_peak / peak)
    
    rms = np.sqrt(np.mean(y**2))
    if rms == 0:
        return y
    target_rms = 10 ** (target_rms_db / 20)
    y = y * (target_rms / rms)
    
    return np.clip(y, -1.0, 1.0)

def standardize_audio(input_path, output_path, target_sr=16000):
    y, sr = librosa.load(input_path, sr=None, mono=True)
    
    if sr != target_sr:
        divisor = gcd(target_sr, sr)
        up = target_sr // divisor
        down = sr // divisor
        y = resample_poly(y, up, down)
    
    y = normalize_audio(y)
    sf.write(output_path, y, target_sr, subtype='PCM_16')

# ---- Chạy toàn bộ dataset ----
input_folder = Path("./audio_data/raw")
output_folder = Path("./audio_data/clean")
output_folder.mkdir(parents=True, exist_ok=True)

all_files = list(input_folder.glob("*.wav"))
success, failed = 0, 0
total = len(all_files)

print(f"Bắt đầu xử lý {total} files...\n")

for i, f in enumerate(all_files, 1):
    output_path = output_folder / f.name
    
    # Bỏ qua nếu đã xử lý rồi — giúp resume nếu bị crash
    if output_path.exists():
        print(f"⏭️  [{i}/{total}] Bỏ qua (đã có): {f.name}")
        success += 1
        continue
    
    try:
        standardize_audio(str(f), str(output_path))
        success += 1
        print(f"✅ [{i}/{total}] {f.name}")
    except Exception as e:
        failed += 1
        print(f"❌ [{i}/{total}] {f.name} — Lỗi: {e}")

print(f"\nHoàn tất: {success} thành công, {failed} thất bại / tổng {total} files")
print(f"Output: {output_folder}")