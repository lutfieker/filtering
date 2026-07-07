import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch
from pathlib import Path

# ============================================================
# AYARLAR
# ============================================================
BASE_DIR = Path(r'C:\Users\ekerl\Emotbit Veri')
SESSION = 'veri2-4'  # hangi oturumu test edeceksiniz
FS = 25

# Test edilecek zaman aralığı (saniye)
TEST_START_SEC = 250
TEST_END_SEC = 280

# ============================================================
# VERİYİ YÜKLE
# ============================================================
session_dir = BASE_DIR / SESSION

def find_emotibit_file(directory, suffix):
    matches = list(directory.glob(f'*_{suffix}.csv'))
    if not matches:
        matches = list(directory.glob(f'{suffix}.csv'))
    if not matches:
        raise FileNotFoundError(
            f"{directory} içinde '{suffix}' dosyası bulunamadı."
        )
    return matches[0]

ppg_path = find_emotibit_file(session_dir, 'PI')
ppg_df = pd.read_csv(ppg_path)
ppg = ppg_df.iloc[:, -1].values if 'PI' not in ppg_df.columns else ppg_df['PI'].values

print(f"Yüklenen dosya: {ppg_path.name}")
print(f"Toplam veri uzunluğu: {len(ppg)} örnek ({len(ppg)/FS:.1f} saniye)")

# ============================================================
# TEST ARALIĞINI SEÇ
# ============================================================
s = TEST_START_SEC * FS
e = TEST_END_SEC * FS

# Eğer istenen aralık veri sonunu aşıyorsa son 30 saniyeyi al
if e > len(ppg):
    print(f"\nUyarı: {TEST_END_SEC}s veri sonunu aşıyor. Son 30 saniye kullanılacak.")
    test_signal = ppg[-30*FS:]
    actual_start = (len(ppg) - 30*FS) / FS
    actual_end = len(ppg) / FS
else:
    test_signal = ppg[s:e]
    actual_start = TEST_START_SEC
    actual_end = TEST_END_SEC

print(f"Analiz edilen bölge: {actual_start:.1f}s - {actual_end:.1f}s")

# ============================================================
# FREKANS SPEKTRUMU
# ============================================================
freqs, power = welch(test_signal, fs=FS, nperseg=len(test_signal)//4)

fig, axes = plt.subplots(2, 1, figsize=(14, 6))

# Zaman domeninde
t = np.arange(len(test_signal)) / FS + actual_start
axes[0].plot(t, test_signal, color='gray', linewidth=1)
axes[0].set_title(f'Ham PPG ({actual_start:.0f}-{actual_end:.0f}s) — düzenli dalga arıyoruz')
axes[0].set_xlabel('Zaman (s)')
axes[0].set_ylabel('Ham değer')
axes[0].grid(True, alpha=0.3)

# Frekans domeninde
axes[1].semilogy(freqs, power, color='teal')
axes[1].axvspan(0.8, 3.0, alpha=0.2, color='green',
                label='Beklenen kalp atışı bandı (48-180 BPM)')
axes[1].set_title('Güç spektrumu — kalp atışı bandında belirgin bir tepe arıyoruz')
axes[1].set_xlabel('Frekans (Hz)')
axes[1].set_ylabel('Güç (log)')
axes[1].set_xlim(0, 5)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================
# TEPE FREKANS ANALİZİ
# ============================================================
heart_band = (freqs > 0.8) & (freqs < 3.0)
if np.any(heart_band):
    band_power = power[heart_band]
    band_freqs = freqs[heart_band]
    peak_idx = np.argmax(band_power)
    peak_freq = band_freqs[peak_idx]
    peak_power = band_power[peak_idx]
    
    total_power = power.sum()
    band_ratio = band_power.sum() / total_power * 100
    peak_ratio = peak_power / total_power * 100
    
    print(f"\n--- Frekans Analizi ---")
    print(f"Kalp bandındaki en güçlü frekans: {peak_freq:.2f} Hz = {peak_freq*60:.0f} BPM")
    print(f"Bu tepedeki güç oranı: {peak_ratio:.2f}%")
    print(f"Toplam kalp bandı güç oranı: {band_ratio:.1f}%")
    
    # Yorumlama
    print(f"\n--- Yorum ---")
    if peak_ratio > 5:
        print("✓ Belirgin bir kalp atışı tepesi var. Sinyal kurtarılabilir.")
    elif peak_ratio > 1:
        print("~ Zayıf bir tepe var. Filtre kalibrasyonu ile iyileşebilir.")
    else:
        print("✗ Net bir kalp atışı tepesi yok. Donanım/yerleşim problemi olabilir.")