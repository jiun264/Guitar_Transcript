"""
音訊預處理模組

負責將分離後的吉他音軌進行標準化，
確保取樣率與振幅與 AI 模型的訓練數據集對齊。
"""
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def preprocess_audio(
    input_path: str,
    output_path: str = None,
    target_sr: int = 22050,
    normalize: bool = True,
) -> str:
    """
    對音訊進行預處理：重採樣 + 振幅標準化。

    Args:
        input_path: 輸入音訊路徑
        output_path: 輸出路徑，若為 None 則自動生成
        target_sr: 目標取樣率 (Hz)
        normalize: 是否進行振幅峰值標準化

    Returns:
        預處理後的 WAV 檔案路徑
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"找不到音訊檔案: {input_path}")

    print(f"🎵 音訊預處理中...")
    print(f"   來源: {input_path.name}")

    # 使用 librosa 載入並強制重採樣為 mono
    y, sr = librosa.load(str(input_path), sr=target_sr, mono=True)

    print(f"   取樣率: {sr} Hz | 長度: {len(y)/sr:.1f} 秒")

    # 振幅峰值標準化
    if normalize:
        peak = np.max(np.abs(y))
        if peak > 0:
            y = y / peak
        print(f"   振幅標準化完成 (peak: {peak:.4f})")

    # 產出路徑
    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_preprocessed.wav"
    else:
        output_path = Path(output_path)

    # 寫入 WAV
    sf.write(str(output_path), y, target_sr, subtype="PCM_16")
    print(f"   ✅ 輸出: {output_path.name}")

    return str(output_path)


def get_audio_info(audio_path: str) -> dict:
    """
    取得音訊檔案的基本資訊。

    Returns:
        包含 duration, sr, channels 的字典
    """
    info = sf.info(str(audio_path))
    return {
        "duration": info.duration,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "format": info.format,
        "subtype": info.subtype,
    }
