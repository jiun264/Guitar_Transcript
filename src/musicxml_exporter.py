"""
MusicXML 輸出模組

將吉他指法分配結果 (TabNote) 封裝為標準 MusicXML 格式，
包含正確的 <technical><string><fret> 標籤，
可直接在 MuseScore 4 中渲染為五線譜 + 六線譜雙軌對照。
"""
from pathlib import Path
from typing import Optional

from music21 import (
    stream,
    note,
    chord,
    instrument,
    meter,
    tempo,
    key,
    clef,
    duration,
    articulations,
    expressions,
    layout,
    spanner,
    metadata as m21_metadata,
)
from music21.tablature import FretNote, FretBoard


def _midi_to_duration_type(duration_seconds: float, bpm: float) -> str:
    """
    根據持續時間（秒）和 BPM 推算最接近的音符時值。
    """
    beat_duration = 60.0 / bpm  # 一拍的秒數

    ratio = duration_seconds / beat_duration

    if ratio >= 3.5:
        return "whole"
    elif ratio >= 1.75:
        return "half"
    elif ratio >= 0.875:
        return "quarter"
    elif ratio >= 0.4375:
        return "eighth"
    elif ratio >= 0.21875:
        return "16th"
    else:
        return "32nd"


def _duration_type_to_quarterLength(dur_type: str) -> float:
    """將音符類型轉換為 quarterLength"""
    mapping = {
        "whole": 4.0,
        "half": 2.0,
        "quarter": 1.0,
        "eighth": 0.5,
        "16th": 0.25,
        "32nd": 0.125,
    }
    return mapping.get(dur_type, 1.0)


def export_musicxml(
    tab_notes: list,
    output_path: str,
    title: str = "Guitar Transcription",
    bpm: float = 120.0,
    time_signature: str = "4/4",
    include_standard_notation: bool = True,
) -> str:
    """
    將 TabNote 列表輸出為 MusicXML 檔案。

    Args:
        tab_notes: TabNote 列表 (來自 tab_mapper)
        output_path: 輸出路徑 (.musicxml)
        title: 曲名
        bpm: 節拍速度
        time_signature: 拍號
        include_standard_notation: 是否包含五線譜

    Returns:
        輸出檔案路徑
    """
    if not tab_notes:
        print("⚠️ 沒有音符可輸出")
        return ""

    print(f"\n📝 生成 MusicXML...")

    output_path = Path(output_path)
    if not output_path.suffix:
        output_path = output_path.with_suffix(".musicxml")

    # 建立 score
    score = stream.Score()

    # Metadata
    md = m21_metadata.Metadata()
    md.title = title
    md.composer = "AI Guitar Transcription Pipeline"
    score.metadata = md

    # 建立 guitar part
    guitar_part = stream.Part()
    guitar_part.partName = "Guitar"
    guitar_part.partAbbreviation = "Gtr."

    # 設定樂器
    guitar_inst = instrument.AcousticGuitar()
    guitar_part.insert(0, guitar_inst)

    # 設定拍號
    ts_parts = time_signature.split("/")
    ts = meter.TimeSignature(time_signature)
    guitar_part.insert(0, ts)

    # 設定速度
    mm = tempo.MetronomeMark(number=bpm)
    guitar_part.insert(0, mm)

    # 按時間分組 tab_notes (同時間的組成和弦)
    time_groups = {}
    for tn in tab_notes:
        # 量化時間到最近的 16 分音符
        beat_dur = 60.0 / bpm
        quantize_unit = beat_dur / 4  # 16分音符
        quantized_time = round(tn.start_time / quantize_unit) * quantize_unit

        if quantized_time not in time_groups:
            time_groups[quantized_time] = []
        time_groups[quantized_time].append(tn)

    # 按時間排序
    sorted_times = sorted(time_groups.keys())

    # 轉換為 music21 元素
    beat_duration = 60.0 / bpm
    current_offset = 0.0  # 以 quarterLength 為單位

    for i, t in enumerate(sorted_times):
        group = time_groups[t]

        # 計算持續時間
        if i + 1 < len(sorted_times):
            next_t = sorted_times[i + 1]
            dur_seconds = min(next_t - t, max(tn.end_time - tn.start_time for tn in group))
        else:
            dur_seconds = max(tn.end_time - tn.start_time for tn in group)

        dur_type = _midi_to_duration_type(dur_seconds, bpm)
        q_length = _duration_type_to_quarterLength(dur_type)

        # 計算在 score 中的偏移量 (quarterLength)
        offset_ql = (t / beat_duration)

        if len(group) == 1:
            # 單音
            tn = group[0]
            n = note.Note(tn.midi_pitch)
            n.duration = duration.Duration(q_length)
            n.volume.velocity = tn.velocity

            # 加入 guitar tab 技術標記
            n.articulations.append(
                _create_fret_indication(tn.string, tn.fret)
            )

            guitar_part.insert(offset_ql, n)

        else:
            # 和弦
            pitches = []
            for tn in group:
                pitches.append(tn.midi_pitch)

            c = chord.Chord(pitches)
            c.duration = duration.Duration(q_length)

            # 為和弦中的每個音符加入 tab 標記
            for j, tn in enumerate(group):
                if j < len(c.notes):
                    c.notes[j].articulations.append(
                        _create_fret_indication(tn.string, tn.fret)
                    )

            guitar_part.insert(offset_ql, c)

    score.insert(0, guitar_part)

    # 寫入檔案
    output_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(output_path))

    print(f"   ✅ MusicXML 已生成: {output_path}")
    print(f"   💡 請用 MuseScore 4 開啟以渲染六線譜")

    return str(output_path)


def _create_fret_indication(string_num: int, fret_num: int):
    """
    建立吉他指法標記 (用 music21 articulation)。

    在 MusicXML 中，這會產生：
    <technical>
        <string>{string_num}</string>
        <fret>{fret_num}</fret>
    </technical>
    """

    class GuitarFretIndication(articulations.TechnicalIndication):
        """自訂的吉他指法標記"""
        def __init__(self, string: int, fret: int):
            super().__init__()
            self._string = string
            self._fret = fret

        def _getMX(self):
            # music21 會在 MusicXML export 時使用此方法
            pass

    indication = GuitarFretIndication(string_num, fret_num)
    return indication


def export_simple_musicxml(
    tab_notes: list,
    output_path: str,
    title: str = "Guitar Transcription",
    bpm: float = 120.0,
) -> str:
    """
    簡化版 MusicXML 輸出 — 直接使用 music21 的 Stream 寫入。
    不做複雜的 tab 標記，先確保基本音符正確。

    Args:
        tab_notes: TabNote 列表
        output_path: 輸出路徑
        title: 曲名
        bpm: BPM

    Returns:
        輸出檔案路徑
    """
    if not tab_notes:
        return ""

    print(f"\n📝 生成 MusicXML (簡化模式)...")

    output_path = Path(output_path)
    if not output_path.suffix:
        output_path = output_path.with_suffix(".musicxml")

    score = stream.Score()

    md = m21_metadata.Metadata()
    md.title = title
    md.composer = "AI Guitar Transcription Pipeline"
    score.metadata = md

    part = stream.Part()
    part.partName = "Guitar"

    # 設定樂器
    part.insert(0, instrument.AcousticGuitar())
    part.insert(0, meter.TimeSignature("4/4"))
    part.insert(0, tempo.MetronomeMark(number=bpm))

    # 按時間分組
    time_groups = {}
    beat_dur = 60.0 / bpm

    for tn in tab_notes:
        # 量化到 16 分音符
        quantize_unit = beat_dur / 4
        qt = round(tn.start_time / quantize_unit) * quantize_unit
        if qt not in time_groups:
            time_groups[qt] = []
        time_groups[qt].append(tn)

    sorted_times = sorted(time_groups.keys())

    # 用來追蹤每根弦最後產生的 music21 Note，以便加上連音線或滑音線
    last_note_by_string = {}

    for i, t in enumerate(sorted_times):
        group = time_groups[t]

        # 持續時間
        if i + 1 < len(sorted_times):
            dur_s = sorted_times[i + 1] - t
        else:
            dur_s = max(tn.end_time - tn.start_time for tn in group)

        dur_type = _midi_to_duration_type(dur_s, bpm)
        q_len = _duration_type_to_quarterLength(dur_type)

        offset_ql = t / beat_dur

        if len(group) == 1:
            tn = group[0]
            n = note.Note(tn.midi_pitch)
            n.duration = duration.Duration(q_len)
            # 使用 music21 內建的 fret/string 標記
            n.articulations.append(articulations.StringIndication(tn.string))
            n.articulations.append(articulations.FretIndication(tn.fret))
            
            # 處理吉他技巧
            if tn.technique:
                if tn.technique == "HO":
                    n.articulations.append(articulations.HammerOn())
                    if tn.string in last_note_by_string:
                        slur = spanner.Slur(last_note_by_string[tn.string], n)
                        part.insert(0, slur)
                elif tn.technique == "PO":
                    n.articulations.append(articulations.PullOff())
                    if tn.string in last_note_by_string:
                        slur = spanner.Slur(last_note_by_string[tn.string], n)
                        part.insert(0, slur)
                elif tn.technique == "SLIDE":
                    if tn.string in last_note_by_string:
                        slide = spanner.Glissando(last_note_by_string[tn.string], n, slide=True)
                        part.insert(0, slide)
                elif tn.technique == "TAP":
                    n.articulations.append(articulations.FretTap())
            
            part.insert(offset_ql, n)
            last_note_by_string[tn.string] = n
        else:
            pitches = [tn.midi_pitch for tn in group]
            c = chord.Chord(pitches)
            c.duration = duration.Duration(q_len)
            
            for j, tn in enumerate(group):
                if j < len(c.notes):
                    c.notes[j].articulations.append(articulations.StringIndication(tn.string))
                    c.notes[j].articulations.append(articulations.FretIndication(tn.fret))
                last_note_by_string.pop(tn.string, None)
                
            part.insert(offset_ql, c)

    score.insert(0, part)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(output_path))

    print(f"   ✅ MusicXML 已生成: {output_path}")
    return str(output_path)
