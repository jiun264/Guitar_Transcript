"""
🎸 AI Guitar Tab Transcription Pipeline
=========================================

全自動吉他六線譜轉譜工具。

工作流程:
1. Demucs v4 音軌分離 → 提取純吉他音軌
2. 音訊預處理 → 重採樣 + 標準化
3. Spotify Basic Pitch → 多聲部音高偵測
4. DP 指法分配器 → 最佳弦位/格數映射
5. MusicXML 輸出 → MuseScore 4 渲染

使用方式:
    python guitar_pipeline.py --input your_song.mp3
    python guitar_pipeline.py --input your_song.mp3 --tuning drop_d --no-separate
    python guitar_pipeline.py --input your_song.mp3 -o output/my_tab.musicxml
"""
import os
import sys
import argparse
import time
from pathlib import Path

# 確保專案根目錄在 Python path 中
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

# 避免 Windows 主控台 Unicode 編碼錯誤 (例如 cp950 無法印出表情符號)
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# 將本地 ffmpeg 加入 PATH (如果存在)
local_ffmpeg = PROJECT_ROOT / "ffmpeg.exe"
if local_ffmpeg.exists():
    os.environ["PATH"] = str(PROJECT_ROOT) + os.pathsep + os.environ.get("PATH", "")

from src.utils import load_config, ensure_dir, check_gpu_available
from src.separator import separate_guitar
from src.preprocessor import preprocess_audio, get_audio_info
from src.transcriber import transcribe_audio, notes_to_midi_file
from src.tab_mapper import GuitarTabMapper, TUNINGS
from src.musicxml_exporter import export_musicxml, export_simple_musicxml


def parse_args():
    parser = argparse.ArgumentParser(
        description="🎸 AI Guitar Tab Transcription Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
範例:
  python guitar_pipeline.py --input song.mp3
  python guitar_pipeline.py --input song.mp3 --tuning drop_d
  python guitar_pipeline.py --input song.mp3 --no-separate --onset 0.4
  python guitar_pipeline.py --input song.mp3 -o output/my_tab.musicxml
        """,
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="輸入音訊檔案路徑 (MP3 / WAV / FLAC)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="輸出 MusicXML 路徑 (預設: output/<檔名>.musicxml)",
    )
    parser.add_argument(
        "--config", "-c",
        default=None,
        help="設定檔路徑 (預設: config/default.yaml)",
    )
    parser.add_argument(
        "--tuning", "-t",
        default="standard",
        choices=list(TUNINGS.keys()),
        help=f"吉他調弦 (預設: standard). 可選: {', '.join(TUNINGS.keys())}",
    )
    parser.add_argument(
        "--no-separate",
        action="store_true",
        help="跳過音軌分離 (若輸入已是純吉他音軌)",
    )
    parser.add_argument(
        "--onset",
        type=float,
        default=None,
        help="起始音門檻 0.0-1.0 (覆蓋設定檔值)",
    )
    parser.add_argument(
        "--frame",
        type=float,
        default=None,
        help="延音門檻 0.0-1.0 (覆蓋設定檔值)",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=120.0,
        help="BPM 節拍速度 (預設: 120)",
    )
    parser.add_argument(
        "--save-midi",
        action="store_true",
        help="同時儲存 MIDI 檔案",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu"],
        help="推論裝置 (預設: 自動偵測)",
    )

    return parser.parse_args()


def run_pipeline(args):
    """執行完整轉譜 Pipeline"""

    start_time = time.time()

    print("=" * 60)
    print("  🎸 AI Guitar Tab Transcription Pipeline")
    print("=" * 60)

    # --------------------------------------------------
    # 載入設定
    # --------------------------------------------------
    config = load_config(args.config)

    # 命令列參數覆蓋設定檔
    if args.onset is not None:
        config["transcription"]["onset_threshold"] = args.onset
    if args.frame is not None:
        config["transcription"]["frame_threshold"] = args.frame

    # 檢查 GPU
    if args.device:
        device = args.device
    else:
        device = "cuda" if check_gpu_available() else "cpu"
        config["separation"]["device"] = device

    # --------------------------------------------------
    # 驗證輸入
    # --------------------------------------------------
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"❌ 找不到輸入檔案: {input_path}")
        sys.exit(1)

    file_stem = input_path.stem
    print(f"\n📂 輸入: {input_path}")

    # 音訊資訊
    try:
        info = get_audio_info(str(input_path))
        print(f"   長度: {info['duration']:.1f}s | 取樣率: {info['sample_rate']}Hz | "
              f"聲道: {info['channels']}")
    except Exception:
        print(f"   (無法讀取音訊資訊，將繼續處理)")

    # 設定輸出路徑
    if args.output:
        output_path = Path(args.output).resolve()
    else:
        output_dir = ensure_dir(PROJECT_ROOT / "output")
        output_path = output_dir / f"{file_stem}_tab.musicxml"

    print(f"📂 輸出: {output_path}")
    print(f"🎼 調弦: {args.tuning} ({' '.join(TUNINGS[args.tuning])})")

    # --------------------------------------------------
    # Step 1: 音軌分離
    # --------------------------------------------------
    if args.no_separate:
        print(f"\n⏩ 跳過音軌分離 (使用原始音訊)")
        working_audio = str(input_path)
    else:
        sep_config = config.get("separation", {})
        separated_dir = ensure_dir(PROJECT_ROOT / "separated")
        working_audio = separate_guitar(
            str(input_path),
            output_dir=str(separated_dir),
            model=sep_config.get("model", "htdemucs_6s"),
            device=device,
            shifts=sep_config.get("shifts", 1),
        )

    # --------------------------------------------------
    # Step 2: 音訊預處理
    # --------------------------------------------------
    pre_config = config.get("preprocessing", {})
    temp_dir = ensure_dir(PROJECT_ROOT / "output" / "temp")
    preprocessed_path = str(temp_dir / f"{file_stem}_preprocessed.wav")

    preprocessed_audio = preprocess_audio(
        working_audio,
        output_path=preprocessed_path,
        target_sr=pre_config.get("target_sr", 22050),
        normalize=pre_config.get("normalize", True),
    )

    # --------------------------------------------------
    # Step 3: 音高偵測 (Basic Pitch)
    # --------------------------------------------------
    trans_config = config.get("transcription", {})
    notes = transcribe_audio(
        preprocessed_audio,
        onset_threshold=trans_config.get("onset_threshold", 0.5),
        frame_threshold=trans_config.get("frame_threshold", 0.3),
        min_note_length_ms=trans_config.get("min_note_length_ms", 58),
        min_frequency=trans_config.get("min_frequency", 75.0),
        max_frequency=trans_config.get("max_frequency", 1400.0),
    )

    if not notes:
        print("\n❌ 未偵測到任何音符！請檢查音訊檔案或調整門檻值。")
        sys.exit(1)

    # 可選：儲存 MIDI
    if args.save_midi:
        midi_path = output_path.with_suffix(".mid")
        notes_to_midi_file(notes, str(midi_path), tempo=int(args.bpm))

    # --------------------------------------------------
    # Step 4: 吉他指法分配 (DP)
    # --------------------------------------------------
    tab_config = config.get("tab_mapping", {})
    mapper = GuitarTabMapper(
        tuning_name=args.tuning,
        max_fret=tab_config.get("max_fret", 22),
        max_hand_span=tab_config.get("max_hand_span", 5),
        prefer_open_strings=tab_config.get("prefer_open_strings", True),
        position_change_penalty=tab_config.get("position_change_penalty", 2.0),
    )

    tab_notes = mapper.map_notes_to_tab(notes)

    if not tab_notes:
        print("\n❌ 無法將音符分配到吉他弦位！")
        sys.exit(1)

    # 預覽 ASCII Tab
    print(f"\n📋 ASCII Tab 預覽 (前 20 個時間點):")
    print("-" * 40)
    preview_notes = tab_notes[:60]  # 約 20 個時間點
    print(mapper.format_tab_text(preview_notes))
    print("-" * 40)

    # --------------------------------------------------
    # Step 5: 輸出 MusicXML
    # --------------------------------------------------
    output_config = config.get("output", {})
    result_path = export_simple_musicxml(
        tab_notes,
        str(output_path),
        title=file_stem,
        bpm=args.bpm,
    )

    # --------------------------------------------------
    # 清理暫存檔
    # --------------------------------------------------
    try:
        if os.path.exists(preprocessed_path):
            os.remove(preprocessed_path)
    except Exception:
        pass

    # --------------------------------------------------
    # 完成
    # --------------------------------------------------
    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print(f"  🎉 轉譜完成！耗時 {elapsed:.1f} 秒")
    print(f"  📄 MusicXML: {result_path}")
    if args.save_midi:
        print(f"  🎹 MIDI: {output_path.with_suffix('.mid')}")
    print()
    print("  💡 請使用 MuseScore 4 (免費) 開啟 .musicxml 檔案")
    print("     → 可完美渲染五線譜 + 六線譜雙軌對照")
    print("=" * 60)


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
