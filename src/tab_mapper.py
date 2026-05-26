"""
吉他指法分配器 — 動態規劃 (DP) 最佳化

將 MIDI 音符映射到吉他六弦上的最佳弦位/格數組合。
使用 Viterbi 風格的動態規劃演算法，考慮：
  - 人手跨度物理限制
  - 同時發聲音符必須分配到不同弦
  - 最小化左手移動距離
  - 偏好開放弦與低把位
"""
from dataclasses import dataclass, field
from typing import Optional
import itertools

from .utils import note_name_to_midi


# ============================================================
# 預設調弦
# ============================================================

TUNINGS = {
    "standard":  ["E2", "A2", "D3", "G3", "B3", "E4"],
    "drop_d":    ["D2", "A2", "D3", "G3", "B3", "E4"],
    "open_g":    ["D2", "G2", "D3", "G3", "B3", "D4"],
    "dadgad":    ["D2", "A2", "D3", "G3", "A3", "D4"],
}


@dataclass
class TabNote:
    """六線譜上的單一音符"""
    string: int         # 弦號 (1=最高音弦 E4, 6=最低音弦 E2)
    fret: int           # 格數 (0=開放弦)
    start_time: float   # 起始時間 (秒)
    end_time: float     # 結束時間 (秒)
    midi_pitch: int     # MIDI 音高
    velocity: int       # 力度
    technique: Optional[str] = None # HO, PO, SLIDE, TAP 等技巧標記

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class TabFrame:
    """同一時間點的所有音符 (一個和弦或單音)"""
    time: float
    notes: list  # TabNote 列表


class GuitarTabMapper:
    """
    吉他指法分配器

    使用動態規劃將 MIDI 音符序列映射到
    吉他弦位/格數的最佳組合。
    """

    def __init__(
        self,
        tuning: list = None,
        tuning_name: str = "standard",
        max_fret: int = 22,
        max_hand_span: int = 5,
        prefer_open_strings: bool = True,
        position_change_penalty: float = 2.0,
    ):
        """
        Args:
            tuning: 調弦列表 (6 弦, 由低到高)，例如 ["E2", "A2", "D3", "G3", "B3", "E4"]
            tuning_name: 預設調弦名稱 ("standard", "drop_d" 等)
            max_fret: 最高可用格數
            max_hand_span: 左手最大跨度 (格)
            prefer_open_strings: 是否偏好開放弦
            position_change_penalty: 換把位的懲罰權重
        """
        if tuning is not None:
            self.tuning_notes = tuning
        elif tuning_name in TUNINGS:
            self.tuning_notes = TUNINGS[tuning_name]
        else:
            self.tuning_notes = TUNINGS["standard"]

        # 轉換調弦為 MIDI 音高 (index 0 = 6弦/最低音, index 5 = 1弦/最高音)
        self.open_string_midi = [note_name_to_midi(n) for n in self.tuning_notes]

        self.max_fret = max_fret
        self.max_hand_span = max_hand_span
        self.prefer_open_strings = prefer_open_strings
        self.position_change_penalty = position_change_penalty
        self.num_strings = len(self.open_string_midi)

    def get_possible_positions(self, midi_pitch: int) -> list:
        """
        取得一個 MIDI 音高在吉他上所有可能的 (弦, 格) 組合。

        Args:
            midi_pitch: MIDI 音高

        Returns:
            [(string_idx, fret), ...] 列表
            string_idx: 0=6弦(最低), 5=1弦(最高)
        """
        positions = []
        for string_idx in range(self.num_strings):
            fret = midi_pitch - self.open_string_midi[string_idx]
            if 0 <= fret <= self.max_fret:
                positions.append((string_idx, fret))
        return positions

    def _group_notes_by_time(self, notes: list, time_threshold: float = 0.03) -> list:
        """
        將音符按時間分組 (同時發聲的音視為一組/和弦)。

        Args:
            notes: NoteEvent 列表
            time_threshold: 同時判定閾值 (秒)

        Returns:
            分組後的列表，每組是 NoteEvent 列表
        """
        if not notes:
            return []

        groups = []
        current_group = [notes[0]]

        for note in notes[1:]:
            if abs(note.start_time - current_group[0].start_time) <= time_threshold:
                current_group.append(note)
            else:
                groups.append(current_group)
                current_group = [note]

        groups.append(current_group)
        return groups

    def _score_single_assignment(
        self, string_idx: int, fret: int, prev_position: int = None
    ) -> float:
        """
        為單一音符的弦位分配計算成本分數 (越低越好)。

        Args:
            string_idx: 弦號 (0-5)
            fret: 格數
            prev_position: 前一個和弦的把位中心

        Returns:
            成本分數
        """
        cost = 0.0

        # 1. 偏好低把位 (格數越低成本越低)
        cost += fret * 0.1

        # 2. 偏好開放弦
        if self.prefer_open_strings and fret == 0:
            cost -= 0.5

        # 3. 把位變化懲罰
        if prev_position is not None and fret > 0:
            position_diff = abs(fret - prev_position)
            cost += position_diff * self.position_change_penalty * 0.1

        return cost

    def _assign_chord(
        self,
        note_group: list,
        prev_position: Optional[int] = None,
    ) -> tuple:
        """
        為一組同時發聲的音符找到最佳的弦位分配。

        使用暴力搜索所有可能的分配組合（因為最多 6 弦，
        組合數量有限），選擇總成本最低的。

        Args:
            note_group: 同時發聲的 NoteEvent 列表
            prev_position: 前一組的把位中心

        Returns:
            (TabNote 列表, 新的把位中心)
        """
        if not note_group:
            return [], prev_position

        # 取得每個音符的所有可能位置
        all_positions = []
        for note in note_group:
            positions = self.get_possible_positions(note.midi_pitch)
            if not positions:
                # 此音高在吉他上無法演奏，跳過
                continue
            all_positions.append((note, positions))

        if not all_positions:
            return [], prev_position

        # 如果只有一個音符，直接選最佳位置
        if len(all_positions) == 1:
            note, positions = all_positions[0]
            best_pos = None
            best_cost = float("inf")
            for string_idx, fret in positions:
                cost = self._score_single_assignment(string_idx, fret, prev_position)
                if cost < best_cost:
                    best_cost = cost
                    best_pos = (string_idx, fret)

            string_idx, fret = best_pos
            tab_note = TabNote(
                string=self.num_strings - string_idx,  # 轉為 1-indexed (1=高音弦)
                fret=fret,
                start_time=note.start_time,
                end_time=note.end_time,
                midi_pitch=note.midi_pitch,
                velocity=note.velocity,
            )
            new_position = fret if fret > 0 else prev_position
            return [tab_note], new_position

        # 多音符：窮舉所有弦位組合，篩選可行的 (不能有兩個音符在同一弦)
        best_assignment = None
        best_cost = float("inf")

        # 產生所有可能的分配組合
        position_lists = [positions for _, positions in all_positions]

        for combo in itertools.product(*position_lists):
            # 檢查是否有弦衝突
            used_strings = set()
            conflict = False
            for string_idx, fret in combo:
                if string_idx in used_strings:
                    conflict = True
                    break
                used_strings.add(string_idx)
            if conflict:
                continue

            # 檢查手指跨度限制
            frets_in_use = [fret for _, fret in combo if fret > 0]
            if len(frets_in_use) >= 2:
                span = max(frets_in_use) - min(frets_in_use)
                if span > self.max_hand_span:
                    continue

            # 計算總成本
            total_cost = 0.0
            for string_idx, fret in combo:
                total_cost += self._score_single_assignment(
                    string_idx, fret, prev_position
                )

            if total_cost < best_cost:
                best_cost = total_cost
                best_assignment = combo

        if best_assignment is None:
            # 無法找到有效分配（可能是因為音符太多），
            # 放寬限制：按成本逐一分配，忽略衝突
            return self._assign_chord_greedy(note_group, prev_position)

        # 建構 TabNote 列表
        tab_notes = []
        for (note, _), (string_idx, fret) in zip(all_positions, best_assignment):
            tab_note = TabNote(
                string=self.num_strings - string_idx,
                fret=fret,
                start_time=note.start_time,
                end_time=note.end_time,
                midi_pitch=note.midi_pitch,
                velocity=note.velocity,
            )
            tab_notes.append(tab_note)

        # 更新把位中心
        frets_in_use = [fret for _, fret in best_assignment if fret > 0]
        if frets_in_use:
            new_position = sum(frets_in_use) / len(frets_in_use)
        else:
            new_position = prev_position

        return tab_notes, new_position

    def _assign_chord_greedy(
        self, note_group: list, prev_position: Optional[int] = None
    ) -> tuple:
        """
        貪婪法分配弦位 (作為窮舉法的 fallback)。
        逐一為每個音符選擇當前最佳的可用弦。
        """
        used_strings = set()
        tab_notes = []

        # 按音高排序 (低音先分配到低音弦)
        sorted_notes = sorted(note_group, key=lambda n: n.midi_pitch)

        for note in sorted_notes:
            positions = self.get_possible_positions(note.midi_pitch)
            if not positions:
                continue

            best_pos = None
            best_cost = float("inf")

            for string_idx, fret in positions:
                if string_idx in used_strings:
                    continue
                cost = self._score_single_assignment(string_idx, fret, prev_position)
                if cost < best_cost:
                    best_cost = cost
                    best_pos = (string_idx, fret)

            if best_pos is None:
                # 所有弦都被佔用，跳過此音
                continue

            string_idx, fret = best_pos
            used_strings.add(string_idx)

            tab_note = TabNote(
                string=self.num_strings - string_idx,
                fret=fret,
                start_time=note.start_time,
                end_time=note.end_time,
                midi_pitch=note.midi_pitch,
                velocity=note.velocity,
            )
            tab_notes.append(tab_note)

        frets_in_use = [tn.fret for tn in tab_notes if tn.fret > 0]
        new_position = (
            sum(frets_in_use) / len(frets_in_use) if frets_in_use else prev_position
        )

        return tab_notes, new_position

    def map_notes_to_tab(self, notes: list, time_threshold: float = 0.03) -> list:
        """
        主要入口：將 NoteEvent 列表映射為 TabNote 列表。

        使用前向動態規劃，逐組分配弦位並追蹤把位。

        Args:
            notes: NoteEvent 列表 (來自 transcriber)
            time_threshold: 同時發聲判定閾值 (秒)

        Returns:
            TabNote 列表
        """
        if not notes:
            return []

        print(f"\n🎯 吉他指法分配中 (DP 最佳化)...")
        print(f"   調弦: {' '.join(self.tuning_notes)}")
        print(f"   最大格數: {self.max_fret}, 手指跨度: {self.max_hand_span}")

        # Step 1: 按時間分組
        groups = self._group_notes_by_time(notes, time_threshold)
        print(f"   時間群組數: {len(groups)} (和弦/單音)")

        # Step 2: 前向 DP 分配
        all_tab_notes = []
        current_position = None  # 當前把位中心
        skipped = 0

        for group in groups:
            tab_notes, current_position = self._assign_chord(group, current_position)
            if tab_notes:
                all_tab_notes.extend(tab_notes)
            else:
                skipped += len(group)

        print(f"   ✅ 成功分配 {len(all_tab_notes)} 個音符到六線譜")
        if skipped > 0:
            print(f"   ⚠️ 跳過 {skipped} 個超出吉他音域的音符")

        # Step 3: 吉他技巧標記 (Second Pass)
        self._annotate_techniques(all_tab_notes)

        return all_tab_notes

    def _annotate_techniques(self, tab_notes: list):
        """
        掃描分配好弦位的音符，透過啟發式規則標記吉他技巧。
        包含 Hammer-On (HO), Pull-Off (PO), Slide (SLIDE), Tap (TAP)。
        """
        if not tab_notes:
            return

        # 依照弦號與時間排序，以便分析同一根弦上的連續音符
        tab_notes.sort(key=lambda n: (n.string, n.start_time))

        for i in range(1, len(tab_notes)):
            prev = tab_notes[i - 1]
            curr = tab_notes[i]

            # 必須在同一根弦上，且時間間距夠短
            if prev.string == curr.string:
                time_gap = curr.start_time - prev.end_time
                if time_gap <= 0.15: # 允許稍微長一點的間隔，因為清理合併後音符變長了
                    fret_diff = curr.fret - prev.fret
                    
                    if fret_diff == 0:
                        continue # 同格連彈不標記

                    if abs(fret_diff) > 4:
                        # 距離過大：可能是滑音或點弦
                        if curr.fret > 12 and prev.fret <= 7 and curr.duration < 0.15:
                            curr.technique = "TAP"
                        else:
                            curr.technique = "SLIDE"
                    else:
                        # 距離在跨度內：擊弦或勾弦
                        if fret_diff > 0:
                            curr.technique = "HO"
                        else:
                            curr.technique = "PO"

        # 恢復按時間排序
        tab_notes.sort(key=lambda n: n.start_time)

    def format_tab_text(self, tab_notes: list, beats_per_bar: int = 4) -> str:
        """
        將 TabNote 列表格式化為 ASCII 六線譜文字。
        (用於快速預覽，非最終產出)

        Returns:
            ASCII 六線譜字串
        """
        if not tab_notes:
            return "（無音符）"

        # 按時間排序
        sorted_notes = sorted(tab_notes, key=lambda n: n.start_time)

        # 建立時間軸
        time_slots = []
        current_slot = []
        last_time = -1

        for note in sorted_notes:
            if abs(note.start_time - last_time) > 0.03:
                if current_slot:
                    time_slots.append(current_slot)
                current_slot = [note]
                last_time = note.start_time
            else:
                current_slot.append(note)
        if current_slot:
            time_slots.append(current_slot)

        # 弦名 (由高到低顯示)
        string_names = ["e", "B", "G", "D", "A", "E"]
        if self.tuning_notes != TUNINGS["standard"]:
            # 非標準調弦，用實際音名
            string_names = [n[0] for n in reversed(self.tuning_notes)]

        # 建構 ASCII Tab
        lines = {i: f"{string_names[i-1]}|" for i in range(1, 7)}

        for slot in time_slots:
            slot_dict = {note.string: note.fret for note in slot}
            for s in range(1, 7):
                if s in slot_dict:
                    fret_str = str(slot_dict[s])
                    lines[s] += fret_str.ljust(3, "-")
                else:
                    lines[s] += "---"

        result = "\n".join(lines[s] + "|" for s in range(1, 7))
        return result
