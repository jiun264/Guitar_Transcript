"""
通用工具函式模組
"""
import os
import sys
import subprocess
import yaml
from pathlib import Path


def load_config(config_path: str = None) -> dict:
    """
    載入 YAML 設定檔。
    若未指定路徑，使用專案根目錄下的 config/default.yaml。
    """
    if config_path is None:
        project_root = Path(__file__).parent.parent
        config_path = project_root / "config" / "default.yaml"

    config_path = Path(config_path)
    if not config_path.exists():
        print(f"⚠️ 找不到設定檔: {config_path}，使用內建預設值")
        return get_default_config()

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def get_default_config() -> dict:
    """回傳程式內建的預設設定"""
    return {
        "separation": {
            "model": "htdemucs_6s",
            "device": "cuda",
            "shifts": 1,
        },
        "preprocessing": {
            "target_sr": 22050,
            "normalize": True,
        },
        "transcription": {
            "onset_threshold": 0.5,
            "frame_threshold": 0.3,
            "min_note_length_ms": 58,
            "min_frequency": 75.0,
            "max_frequency": 1400.0,
        },
        "tab_mapping": {
            "tuning": ["E2", "A2", "D3", "G3", "B3", "E4"],
            "max_fret": 22,
            "max_hand_span": 5,
            "prefer_open_strings": True,
            "position_change_penalty": 2.0,
        },
        "output": {
            "format": "musicxml",
            "include_standard_notation": True,
        },
    }


def run_cmd(cmd: list, desc: str = "") -> subprocess.CompletedProcess:
    """
    安全執行系統命令，帶有狀態輸出。
    """
    if desc:
        print(f"\n🚀 {desc}...")

    try:
        result = subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return result
    except subprocess.CalledProcessError as e:
        print(f"❌ 錯誤: {desc} 執行失敗！")
        if e.stderr:
            print(e.stderr[:500])
        raise
    except FileNotFoundError:
        print(f"❌ 找不到命令: {cmd[0]}，請確認已正確安裝")
        raise


def ensure_dir(path: str) -> Path:
    """確保目錄存在，不存在則建立"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def note_name_to_midi(note_name: str) -> int:
    """
    將音名字串 (e.g. 'E2', 'A#3', 'Bb4') 轉換為 MIDI 音高編號。

    MIDI 編號: C-1 = 0, C4 (中央 C) = 60
    """
    note_map = {
        "C": 0, "D": 2, "E": 4, "F": 5,
        "G": 7, "A": 9, "B": 11,
    }

    name = note_name.strip()
    idx = 0
    base = note_map.get(name[idx].upper())
    if base is None:
        raise ValueError(f"無效的音名: {note_name}")
    idx += 1

    # 處理升降號
    while idx < len(name) and name[idx] in "#b":
        if name[idx] == "#":
            base += 1
        else:
            base -= 1
        idx += 1

    # 剩下的是八度數字
    octave = int(name[idx:])

    # MIDI: C4 = 60 → (octave + 1) * 12 + base
    midi_num = (octave + 1) * 12 + base
    return midi_num


def midi_to_note_name(midi_num: int) -> str:
    """將 MIDI 音高編號轉換回音名字串"""
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    octave = (midi_num // 12) - 1
    note = note_names[midi_num % 12]
    return f"{note}{octave}"


def check_gpu_available() -> bool:
    """檢查是否有可用的 CUDA GPU"""
    try:
        import torch
        available = torch.cuda.is_available()
        if available:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"🎮 偵測到 GPU: {gpu_name}")
        else:
            print("⚠️ 未偵測到 CUDA GPU，將使用 CPU（速度較慢）")
        return available
    except ImportError:
        print("⚠️ PyTorch 未安裝")
        return False
