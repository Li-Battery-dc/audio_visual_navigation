import numpy as np

def estimate_azimuth_from_ild(spec_tf2, freq_low=300, freq_high=3000, sr=16000, n_fft=512):
    """
    spec_tf2: np.ndarray [T, F, 2] (magnitude or power)
    用 300-3000Hz 的频带求 ILD，得到 left-right 方位（粗略）
    返回：azimuth_deg in [-60, 60], 以及文字标签 {LEFT/RIGHT/CENTER}
    """
    assert spec_tf2.ndim == 3 and spec_tf2.shape[-1] == 2
    T, F, _ = spec_tf2.shape
    # 频率索引选择
    freqs = np.linspace(0, sr/2, F, endpoint=True)
    band = (freqs >= freq_low) & (freqs <= freq_high)
    if not np.any(band):
        band[:] = True

    L = spec_tf2[:, band, 0] + 1e-8
    R = spec_tf2[:, band, 1] + 1e-8
    ild = 10.0 * np.log10(L / R)  # [T, Fb]
    ild_mean = float(np.clip(np.mean(ild), -20.0, 20.0))  # 限幅避免极端

    # 简单映射：±20dB -> ±60°
    az = 60.0 * (ild_mean / 20.0)
    if az > 10.0:
        tag = "LEFT"
    elif az < -10.0:
        tag = "RIGHT"
    else:
        tag = "CENTER"
    return az, tag