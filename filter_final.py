import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from pathlib import Path
import matplotlib.pyplot as plt

# ============================================================
# 1. VERİYİ YÜKLE
# ============================================================
BASE_DIR = Path(r'C:\Users\ekerl\Emotbit Veri')
SESSION = 'veri2-1'
session_dir = BASE_DIR / SESSION

def find_emotibit_file(directory, suffix):
    matches = list(directory.glob(f'*_{suffix}.csv'))
    if not matches:
        matches = list(directory.glob(f'{suffix}.csv'))
    if not matches:
        raise FileNotFoundError(
            f"No '{suffix}' file found in {directory}.\n"
            f"Files in folder: {[f.name for f in directory.iterdir()]}"
        )
    return matches[0]

ppg_path   = find_emotibit_file(session_dir, 'PI')
acc_x_path = find_emotibit_file(session_dir, 'AX')
acc_y_path = find_emotibit_file(session_dir, 'AY')
acc_z_path = find_emotibit_file(session_dir, 'AZ')

print(f"PPG file : {ppg_path.name}")
print(f"IMU files: {acc_x_path.name}, {acc_y_path.name}, {acc_z_path.name}")

ppg_df   = pd.read_csv(ppg_path)
acc_x_df = pd.read_csv(acc_x_path)
acc_y_df = pd.read_csv(acc_y_path)
acc_z_df = pd.read_csv(acc_z_path)

print(f"\nPPG columns : {ppg_df.columns.tolist()}")
print(f"IMU columns : {acc_x_df.columns.tolist()}")

def get_data_column(df, expected_name):
    if expected_name in df.columns:
        return df[expected_name].values
    return df.iloc[:, -1].values

ppg   = get_data_column(ppg_df,   'PI')
acc_x = get_data_column(acc_x_df, 'AX')
acc_y = get_data_column(acc_y_df, 'AY')
acc_z = get_data_column(acc_z_df, 'AZ')

min_len = min(len(ppg), len(acc_x), len(acc_y), len(acc_z))
ppg   = ppg[:min_len]
acc_x = acc_x[:min_len]
acc_y = acc_y[:min_len]
acc_z = acc_z[:min_len]

print(f"\nTotal data length: {min_len} samples ({min_len/25:.1f} seconds)")

FS_PPG = 25
FS_IMU = 25

# ============================================================
# 2. GEÇERSİZ BÖLGELERİ TESPİT ET (adaptif eşiklerle)
# ============================================================
def detect_valid_ppg_region(ppg, fs, window_sec=4):
    window = int(window_sec * fs)
    valid = np.zeros(len(ppg), dtype=bool)

    median_val = np.median(ppg)
    mad = np.median(np.abs(ppg - median_val))

    print(f"Signal median: {median_val:.0f}")
    print(f"Typical variation (MAD): {mad:.0f}")

    for i in range(0, len(ppg) - window, window):
        segment = ppg[i:i + window]
        seg_mean = np.mean(segment)
        seg_std  = np.std(segment)

        is_valid = (
            abs(seg_mean - median_val) < 10 * mad and
            seg_std < 5 * mad and
            seg_std > 0.1 * mad
        )
        if is_valid:
            valid[i:i + window] = True

    return valid

valid_region = detect_valid_ppg_region(ppg, FS_PPG)
print(f"\nValid signal ratio: {np.mean(valid_region)*100:.1f}%")

if np.sum(valid_region) < FS_PPG * 30:
    print("WARNING: Less than 30 seconds of usable data. "
          "Check sensor placement.")

valid_indices = np.where(valid_region)[0]
start_idx = valid_indices[0]
end_idx   = valid_indices[-1]
print(f"Valid region: {start_idx/FS_PPG:.1f}s - {end_idx/FS_PPG:.1f}s")

ppg_region   = ppg[start_idx:end_idx]
acc_x_region = acc_x[start_idx:end_idx]
acc_y_region = acc_y[start_idx:end_idx]
acc_z_region = acc_z[start_idx:end_idx]

# ============================================================
# 3. BANDPASS FİLTRE
# ============================================================
def bandpass_filter(signal, lowcut=0.5, highcut=4.0, fs=25, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, signal)

ppg_filtered = bandpass_filter(ppg_region, fs=FS_PPG)

acc_x_f = bandpass_filter(acc_x_region, 0.5, 10, FS_IMU)
acc_y_f = bandpass_filter(acc_y_region, 0.5, 10, FS_IMU)
acc_z_f = bandpass_filter(acc_z_region, 0.5, 10, FS_IMU)
motion  = np.sqrt(acc_x_f**2 + acc_y_f**2 + acc_z_f**2)

# ============================================================
# 4. ADAPTİF FİLTRE (LMS)
# ============================================================
def lms_filter(desired, reference, mu=0.005, filter_order=20):
    n = len(desired)
    w      = np.zeros(filter_order)
    output = np.zeros(n)
    error  = np.zeros(n)

    for i in range(filter_order, n):
        x        = reference[i - filter_order:i][::-1]
        y        = np.dot(w, x)
        error[i] = desired[i] - y
        w        = w + 2 * mu * error[i] * x
        output[i] = error[i]

    return output

ppg_clean = lms_filter(ppg_filtered, motion, mu=0.005, filter_order=20)

# ============================================================
# 5. PEAK DETECTION → BPM & HRV
# ============================================================
min_distance = int(0.4 * FS_PPG)
peaks, _ = find_peaks(
    ppg_clean,
    distance=min_distance,
    prominence=np.std(ppg_clean) * 0.3
)

if len(peaks) > 1:
    peak_intervals = np.diff(peaks) / FS_PPG
    bpm = 60 / peak_intervals
    rmssd = np.sqrt(np.mean(np.diff(peak_intervals * 1000)**2))

    print(f"\n--- Results ---")
    print(f"Mean BPM      : {np.mean(bpm):.1f}")
    print(f"BPM range     : {np.min(bpm):.1f} - {np.max(bpm):.1f}")
    print(f"RMSSD (HRV)   : {rmssd:.1f} ms")
    print(f"Detected peaks: {len(peaks)}")
else:
    print("WARNING: Not enough peaks detected. "
          "Try relaxing validity criteria or prominence value.")

# ============================================================
# 6. GÖRSELLEŞTİRME
# ============================================================
t_full   = np.arange(len(ppg)) / FS_PPG
t_region = np.arange(len(ppg_region)) / FS_PPG + start_idx / FS_PPG

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=False)

# --- Raw PPG (full recording) ---
axes[0].plot(t_full, ppg, color='gray', linewidth=0.7)
axes[0].axvspan(start_idx / FS_PPG, end_idx / FS_PPG,
                alpha=0.15, color='green', label='Valid region')
axes[0].axhline(50000,  color='red', linestyle='--', linewidth=0.8, label='Thresholds')
axes[0].axhline(250000, color='red', linestyle='--', linewidth=0.8)
axes[0].set_title('Raw PPG (full recording) — green area marks processed region')
axes[0].set_ylabel('Raw value')
axes[0].set_xlabel('Time (s)')
axes[0].legend(fontsize=8)

# --- Motion magnitude (valid region) ---
axes[1].plot(t_region, motion, color='orange', linewidth=0.7)
axes[1].set_title('Motion magnitude (valid region)')
axes[1].set_ylabel('m/s²')
axes[1].set_xlabel('Time (s)')

# --- Cleaned PPG + peaks (valid region) ---
axes[2].plot(t_region, ppg_clean, color='teal', linewidth=0.8)
axes[2].plot(t_region[peaks], ppg_clean[peaks],
             'rx', markersize=7, label='Heartbeat')
axes[2].set_title('Cleaned PPG with detected peaks')
axes[2].set_ylabel('Filtered value')
axes[2].set_xlabel('Time (s)')
axes[2].legend(fontsize=8)

# --- BPM trend ---
if len(peaks) > 1:
    peak_times = t_region[peaks]
    axes[3].plot(peak_times[1:], bpm, color='crimson', linewidth=1, marker='o',
                 markersize=3)
    axes[3].axhline(np.mean(bpm), color='gray', linestyle='--',
                    linewidth=0.8, label=f'Mean: {np.mean(bpm):.1f} BPM')
    axes[3].set_ylim(30, 200)
    axes[3].set_title('BPM trend')
    axes[3].set_ylabel('BPM')
    axes[3].set_xlabel('Time (s)')
    axes[3].legend(fontsize=8)
else:
    axes[3].text(0.5, 0.5, 'Not enough peaks',
                 ha='center', va='center', transform=axes[3].transAxes)

plt.tight_layout()
plt.savefig(r'C:\Users\ekerl\Desktop\veri2-1', dpi=300, bbox_inches='tight')
plt.show()
