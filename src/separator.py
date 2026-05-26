"""
音軌分離模組 — 使用 Meta Demucs v4

將完整混音中的吉他音軌獨立分離出來，
消除人聲、鼓點、貝斯等雜訊對後續 AI 轉譜的汙染。
"""
import os
import shutil
from pathlib import Path

from .utils import run_cmd, ensure_dir


def separate_guitar(
    audio_path: str,
    output_dir: str = "separated",
    model: str = "htdemucs_6s",
    device: str = "cuda",
    shifts: int = 1,
) -> str:
    """
    使用 Demucs 從混音中分離出吉他軌。

    Args:
        audio_path: 原始音訊路徑
        output_dir: 分離結果輸出目錄
        model: Demucs 模型名稱
            - htdemucs_6s: 六聲道 (drums, bass, other, vocals, guitar, piano)
            - htdemucs: 四聲道 (drums, bass, other, vocals)
        device: 推論裝置 ("cuda" 或 "cpu")
        shifts: 位移次數 (1-5)，越高越精準但越慢

    Returns:
        分離後的吉他音軌 WAV 路徑。若分離失敗則回傳原始音訊路徑。
    """
    audio_path = Path(audio_path).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"找不到音訊檔案: {audio_path}")

    file_stem = audio_path.stem
    output_dir = Path(output_dir).resolve()
    ensure_dir(output_dir)

    import sys
    # 構建 Demucs 命令
    cmd = [
        sys.executable, "-m", "demucs",
        "-n", model,
        "--device", device,
        "--shifts", str(shifts),
        "-o", str(output_dir),
        str(audio_path),
    ]

    try:
        run_cmd(cmd, f"Meta Demucs ({model}) 音軌分離中")
    except Exception as e:
        print(f"⚠️ Demucs 音軌分離失敗: {e}")
        print("⚠️ 將嘗試使用 CPU 模式重試...")

        # Fallback: 改用 CPU
        if device != "cpu":
            cmd_cpu = [
                sys.executable, "-m", "demucs",
                "-n", model,
                "--device", "cpu",
                "--shifts", str(shifts),
                "-o", str(output_dir),
                str(audio_path),
            ]
            try:
                run_cmd(cmd_cpu, "Demucs 音軌分離 (CPU fallback)")
            except Exception as e2:
                print(f"❌ CPU 模式也失敗: {e2}")
                print("⚠️ 跳過音軌分離，直接使用原始音訊")
                return str(audio_path)

    # 尋找分離後的吉他軌
    guitar_path = output_dir / model / file_stem / "guitar.wav"

    if guitar_path.exists():
        print(f"✅ 成功提取純吉他音軌: {guitar_path}")
        return str(guitar_path)

    # 如果使用的模型不支援 guitar stem，嘗試使用 other stem
    other_path = output_dir / model / file_stem / "other.wav"
    if other_path.exists():
        print(f"⚠️ 此模型未分離出獨立吉他軌，改用 'other' 軌道: {other_path}")
        return str(other_path)

    print(f"⚠️ 未找到分離後的音軌，直接使用原始音訊")
    return str(audio_path)


def list_available_stems(
    audio_path: str,
    output_dir: str = "separated",
    model: str = "htdemucs_6s",
) -> list:
    """
    列出已分離的所有音軌 stem 檔案。

    Returns:
        可用 stem 的檔案路徑列表
    """
    file_stem = Path(audio_path).stem
    stem_dir = Path(output_dir) / model / file_stem

    if not stem_dir.exists():
        return []

    stems = list(stem_dir.glob("*.wav"))
    return [str(s) for s in stems]
