"""
音高偵測與轉譜模組 — 使用 Spotify Basic Pitch

將預處理後的吉他音訊轉換為 MIDI note events，
支援多聲部偵測、pitch bend 與力度資訊。
"""
import os
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np


@dataclass
class NoteEvent:
    """單一音符事件"""
    start_time: float       # 起始時間 (秒)
    end_time: float         # 結束時間 (秒)
    midi_pitch: int         # MIDI 音高 (0-127)
    velocity: int           # 力度 (0-127)
    pitch_bend: float = 0.0 # 彎音偏移量 (半音)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


def cleanup_notes(notes: list, min_duration: float = 0.05, merge_threshold: float = 0.08) -> list:
    """
    清理與合併過於密集的幽靈音符。
    1. 針對相同音高的相鄰音符，若間隔極短則合併。
    2. 刪除時間極短的微弱音符。
    """
    if not notes:
        return []

    notes_by_pitch = {}
    for n in notes:
        if n.midi_pitch not in notes_by_pitch:
            notes_by_pitch[n.midi_pitch] = []
        notes_by_pitch[n.midi_pitch].append(n)

    merged_notes = []
    for pitch, pitch_notes in notes_by_pitch.items():
        pitch_notes.sort(key=lambda x: x.start_time)
        current_note = pitch_notes[0]

        for next_note in pitch_notes[1:]:
            # 如果時間間隔極短 (例如 < 0.08秒) 或是重疊，合併它們
            if (next_note.start_time - current_note.end_time) < merge_threshold:
                current_note.end_time = max(current_note.end_time, next_note.end_time)
                current_note.velocity = max(current_note.velocity, next_note.velocity)
                if abs(next_note.pitch_bend) > abs(current_note.pitch_bend):
                    current_note.pitch_bend = next_note.pitch_bend
            else:
                merged_notes.append(current_note)
                current_note = next_note
        merged_notes.append(current_note)

    # 過濾極短的獨立音符 (duration < min_duration) 除非力度很大
    final_notes = []
    for n in merged_notes:
        if n.duration >= min_duration or n.velocity > 100:
            final_notes.append(n)

    final_notes.sort(key=lambda n: (n.start_time, n.midi_pitch))
    return final_notes


def transcribe_audio(
    audio_path: str,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_length_ms: float = 58,
    min_frequency: float = 75.0,
    max_frequency: float = 1400.0,
) -> list:
    """
    使用 Spotify Basic Pitch 對音訊進行多聲部音高偵測。

    Args:
        audio_path: 預處理後的音訊路徑
        onset_threshold: 起始音門檻 (0.0-1.0)
            - 調低: 更敏感，適合快速點弦/掃弦
            - 調高: 更保守，適合慢速抒情
        frame_threshold: 延音門檻 (0.0-1.0)
        min_note_length_ms: 最短音符長度 (毫秒)
        min_frequency: 最低偵測頻率 (Hz)
        max_frequency: 最高偵測頻率 (Hz)

    Returns:
        NoteEvent 列表，按起始時間排序
    """
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH

    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"找不到音訊檔案: {audio_path}")

    print(f"\n🎸 Spotify Basic Pitch 音高偵測中...")
    print(f"   onset_threshold={onset_threshold}, frame_threshold={frame_threshold}")

    # 執行 Basic Pitch 預測
    model_output, midi_data, note_events = predict(
        str(audio_path),
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=min_note_length_ms,
        minimum_frequency=min_frequency,
        maximum_frequency=max_frequency,
        multiple_pitch_bends=True,
    )

    # 將 Basic Pitch 的 note_events 轉換為我們的 NoteEvent 格式
    # note_events 格式: [(start_time, end_time, midi_pitch, velocity, [pitch_bends])]
    notes = []

    for event in note_events:
        start_time = float(event[0])
        end_time = float(event[1])
        midi_pitch = int(event[2])
        velocity = int(min(127, max(1, event[3] * 127))) if len(event) > 3 else 80

        # 計算平均 pitch bend (如果有的話)
        pitch_bend = 0.0
        if len(event) > 4 and event[4] is not None:
            bends = event[4]
            if len(bends) > 0:
                pitch_bend = float(np.mean(bends))

        note = NoteEvent(
            start_time=start_time,
            end_time=end_time,
            midi_pitch=midi_pitch,
            velocity=velocity,
            pitch_bend=pitch_bend,
        )
        notes.append(note)

    # 重新按起始時間排序
    notes.sort(key=lambda n: (n.start_time, n.midi_pitch))

    # 執行音符清理過濾器
    original_count = len(notes)
    notes = cleanup_notes(notes, min_duration=0.06, merge_threshold=0.08)
    print(f"   🧹 清理完成: 移除了 {original_count - len(notes)} 個冗餘音符")

    print(f"   ✅ 偵測到 {len(notes)} 個有效音符")
    if notes:
        print(f"   時間範圍: {notes[0].start_time:.2f}s ~ {notes[-1].end_time:.2f}s")
        pitches = [n.midi_pitch for n in notes]
        print(f"   音高範圍: MIDI {min(pitches)} ~ {max(pitches)}")

    return notes


def notes_to_midi_file(
    notes: list,
    output_path: str,
    tempo: int = 120,
) -> str:
    """
    將 NoteEvent 列表輸出為標準 MIDI 檔案。

    Args:
        notes: NoteEvent 列表
        output_path: MIDI 輸出路徑
        tempo: BPM

    Returns:
        MIDI 檔案路徑
    """
    import mido

    output_path = Path(output_path)
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    # 設定 tempo
    tempo_us = mido.bpm2tempo(tempo)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))

    # 設定樂器為吉他 (program 25 = Acoustic Guitar Steel)
    track.append(mido.Message("program_change", program=25, time=0))

    # 將 NoteEvent 轉換為 MIDI messages
    events = []
    for note in notes:
        tick_start = int(mido.second2tick(note.start_time, 480, tempo_us))
        tick_end = int(mido.second2tick(note.end_time, 480, tempo_us))

        events.append((tick_start, "note_on", note.midi_pitch, note.velocity))
        events.append((tick_end, "note_off", note.midi_pitch, 0))

    # 按時間排序
    events.sort(key=lambda e: (e[0], 0 if e[1] == "note_off" else 1))

    # 轉為 delta time
    last_tick = 0
    for tick, msg_type, pitch, vel in events:
        delta = tick - last_tick
        if msg_type == "note_on":
            track.append(mido.Message("note_on", note=pitch, velocity=vel, time=delta))
        else:
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=delta))
        last_tick = tick

    mid.save(str(output_path))
    print(f"   🎹 MIDI 已儲存: {output_path}")
    return str(output_path)
