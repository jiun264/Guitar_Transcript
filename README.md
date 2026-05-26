# 🎸 AI Guitar Tab Transcription Pipeline

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![MusicXML](https://img.shields.io/badge/Format-MusicXML-green.svg)](https://www.w3.org/2000/09/dbm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

一個全自動、端到端（End-to-End）的**吉他六線譜（Guitar Tab）人工智慧轉譜工具**。

本專案融合了開源社群頂尖的 **Meta Demucs v4 音軌分離**、**Spotify Basic Pitch 多聲部音高偵測**，以及**自研基於動態規劃 (Dynamic Programming) 的指法最佳化分弦演算法**，能將任何吉他演奏音訊（MP3/WAV/FLAC）精準剥離、分析並轉譯為高品質的 MusicXML 標準吉他譜，在 MuseScore 4 等軟體中完美呈現**「五線譜 + 六線譜」**雙軌對照。

---

## 🚀 專案核心技術突破與特色

1. **🎸 專業級音軌分離 (Meta Demucs v4)**：
   - 內建 `htdemucs_6s` 六聲道分離模型，自動從複雜混音中剔除人聲、鼓點、貝斯和鋼琴，僅提取純淨的**吉他單聲軌**。
   - 徹底杜絕背景噪音與其他樂器對音高偵測的干擾。

2. **⚡ 高靈敏多聲部與延音偵測 (Spotify Basic Pitch)**：
   - 採用 Spotify 最強多聲部音高識別模型，不僅能精準抓取和弦（Polyphonic），還支援細微的音高過渡、彎音（Pitch Bend）及力度（Velocity）偵測。

3. **🧹 智慧音符過濾與降噪 (Smart Note Cleanup)**：
   - **微小音符剔除**：自動消除小於 `0.06 秒` 且力度極弱的雜音與殘響。
   - **同音去重疊**：相鄰同音高音符時間間距小於 `0.08 秒` 時自動合併，避免樂譜上出現反覆同格碎連擊，使譜面更乾淨。

4. **🧠 自研動態規劃 (DP) 最佳化指法分配器**：
   - **物理限制模擬**：自動避開人手物理跨度（預設最大跨 5 格）無法彈奏的指法，且同根弦在同一時間絕不衝突。
   - **把位平滑懲罰**：利用 Viterbi 演算法概念，計算換把位的物理成本，自動偏好開放弦與低把位，生成極度符合吉他演奏人體工學的指法。

5. **🔍 啟發式吉他演奏技巧自動標記**：
   - 自動在同一根弦的連續音符中偵測並標註：
     - **擊弦 (Hammer-On, HO)** & **勾弦 (Pull-Off, PO)**：自動根據音高上行/下行及格數差標記，並繪製 Slur 圓滑線。
     - **滑音 (Slide)**：自動根據格數跳躍與時間差標記並繪製 Glissando 斜線。
     - **點弦 (Tapping, TAP)**：辨識高把位突發音符並標記 Fret Tap。

6. **💻 Windows 全環境相容防護**：
   - 內建控制台輸出編碼 UTF-8 重構防護，在 Windows 預設 CP950/CP936 繁簡體主控台下印出表情符號與圖形介面時，**保證絕不因 UnicodeEncodeError 崩潰**。

---

## 📋 系統架構與工作流程 (Pipeline Architecture)

以下是音訊從輸入到生成 MuseScore 樂譜的完整資料流向：

```mermaid
graph TD
    A["原始音訊 (MP3 / WAV / FLAC)"] --> B["Meta Demucs v4 (htdemucs_6s)"]
    B -->|"提取"| C["純吉他音軌 (guitar.wav)"]
    C --> D["音訊預處理 (Librosa 重採樣 22050Hz + 振幅 Peak 標準化)"]
    D --> E["Spotify Basic Pitch 推論 (多聲部音高 & 力度偵測)"]
    E --> F["音符去重降噪 (Note Cleanup Filter)"]
    F --> G["DP 指法分配器 (人體工學 & 把位最佳化規劃)"]
    G --> H["吉他技巧二次掃描 (HO / PO / Slide / Tap 啟發式偵測)"]
    H --> I["music21 MusicXML 標準封裝 (<technical> 弦格標籤)"]
    I --> J["MuseScore 4 / Guitar Pro 渲染 (雙軌五線譜 + 六線譜)"]
```

---

## 🛠 系統需求

- **作業系統**：Windows 10/11 (已完整測試相容)、macOS、Linux
- **顯示卡**：推薦使用具備 CUDA 支援的 NVIDIA GPU 以加速 Demucs 分離與 Basic Pitch 推論（若無 GPU，程式會自動 Fallback 至 CPU 模式執行）
- **Python 版本**：Python 3.12 (推薦)
- **外部依賴**：FFmpeg（**專案根目錄已內建 `ffmpeg.exe`**，Windows 使用者免手動安裝或設定系統環境變數，開箱即用！）

---

## 🚀 快速開始

### 1. 複製專案與建立虛擬環境

打開您的終端機（推薦使用 PowerShell），依序執行：

```powershell
# 1. 建立 Python 3.12 虛擬環境
py -3.12 -m venv .venv

# 2. 啟用虛擬環境 (PowerShell)
.venv\Scripts\activate

# 3. 安裝 PyTorch (支援 CUDA 加速) 與所有核心 AI 依賴套件
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

> [!NOTE]
> 如果您沒有 NVIDIA 顯示卡，可以直接執行 `pip install -r requirements.txt` 即可。

### 2. 一鍵轉譜指令範例

您可以將任何 MP3 / WAV 檔案放入專案目錄中，然後執行：

```powershell
# 1. 標準調弦轉譜 (預設會自動執行 Demucs 音軌分離)
python guitar_pipeline.py --input your_song.mp3

# 2. 跳過音軌分離以加速 (若輸入已經是純吉他音訊)
python guitar_pipeline.py --input your_song.mp3 --no-separate

# 3. 支援 Drop D 調弦 (Drop D tuning: D2 A2 D3 G3 B3 E4)
python guitar_pipeline.py --input your_song.mp3 --tuning drop_d

# 4. 同時導出 MusicXML 以及標準 MIDI 檔案
python guitar_pipeline.py --input your_song.mp3 --save-midi --bpm 120
```

---

## ⚙️ 參數微調指南 (`config/default.yaml`)

專案的設定檔位於 `config/default.yaml`。您可以根據樂曲風格、彈奏速度等物理特性自由微調：

```yaml
separation:
  model: htdemucs_6s      # Demucs 模型 (htdemucs_6s 支援吉他軌)
  device: cuda             # cuda (GPU) 或 cpu
  shifts: 1                # 位移次數，越高越精準但越慢 (1-5)

transcription:
  onset_threshold: 0.5     # 起始音強度門檻 (0.0-1.0)。快速點弦/掃弦建議調低至 0.4；慢歌防雜音可調高至 0.6
  frame_threshold: 0.3     # 延音門檻 (0.0-1.0)。控制音符長度的精確度
  min_note_length_ms: 58   # 最短音符長度限制 (毫秒)
  min_frequency: 75.0      # 最低偵測頻率 (吉他最低音 E2 約為 82Hz)
  max_frequency: 1400.0    # 最高偵測頻率 (吉他最高音 E6 約為 1318Hz)

tab_mapping:
  tuning:                  # 預設吉他調弦 (由低到高: 6弦 → 1弦)
    - E2
    - A2
    - D3
    - G3
    - B3
    - E4
  max_fret: 22             # 吉他最高可用格數
  max_hand_span: 5         # 左手最大手指物理跨度 (格數)
  prefer_open_strings: true # 是否偏好開放弦 (Open Strings)
  position_change_penalty: 2.0  # 換把位懲罰權重。值越高，指法排列越集中，手移動越少
```

---

## 📐 吉他技巧自動識別演算法原理

系統在 DP 指法分配完成後，會針對**同一根吉他弦**上的相鄰音符事件 $(n_{prev}, n_{curr})$ 進行物理時空掃描：

1. **時間差約束**：技巧判定必須在音符間距緊湊時觸發：
   $$\text{time\_gap} = n_{curr}.\text{start\_time} - n_{prev}.\text{end\_time} \le 0.15 \text{ 秒}$$
2. **擊弦 (Hammer-On, HO)**：
   - 條件：$n_{curr}.\text{fret} > n_{prev}.\text{fret}$ 且格數差 $\le 4$ 格。
   - 效果：在 MusicXML 中自動為兩者加上 `<slur>` 圓滑線，並為 $n_{curr}$ 加上 `<hammer-on>` 標記。
3. **勾弦 (Pull-Off, PO)**：
   - 條件：$n_{curr}.\text{fret} < n_{prev}.\text{fret}$ 且格數差 $\le 4$ 格。
   - 效果：加上 `<slur>` 圓滑線，並標註 `<pull-off>`。
4. **滑音 (Slide)**：
   - 條件：同一根弦上，格數差 $> 4$ 格。
   - 效果：在兩音符間繪製 `<glissando slide="yes">` 連線。
5. **點弦 (Tapping, TAP)**：
   - 條件：$n_{curr}.\text{fret} > 12$ 且 $n_{prev}.\text{fret} \le 7$，且音符極短。
   - 效果：標記吉他專屬的 `<tap>` 符號。

---

## 📂 專案目錄結構

```
transcrpt/
├── .venv/                  # Python 3.12 虛擬環境 (Git已忽略)
├── config/
│   └── default.yaml        # 預設參數設定檔 (包含閾值、指法懲罰權重)
├── src/
│   ├── __init__.py
│   ├── separator.py        # Meta Demucs v4 音軌分離模組
│   ├── preprocessor.py     # 音訊預處理 (重採樣 22050Hz + 振幅 Peak 標準化)
│   ├── transcriber.py      # Basic Pitch 音高偵測 → 音符過濾去重
│   ├── tab_mapper.py       # 動態規劃指法分配器 + 吉他技巧偵測 Pass
│   ├── musicxml_exporter.py# music21 MusicXML 標準格式封裝匯出器
│   └── utils.py            # 設定檔載入與 GPU/CUDA 環境偵測
├── output/                 # 轉譜產出目錄 (包含 MusicXML & MIDI)
├── separated/              # Demucs 音軌分離暫存區
├── ffmpeg.exe              # 本地 FFmpeg 執行檔
├── requirements.txt        # 核心相容性套件依賴清單
└── guitar_pipeline.py      # CLI 主程式入口
```

---

## 🎼 樂譜渲染與編輯 (MuseScore 4 推薦)

生成的 `.musicxml` 建議搭配免費開源的 **[MuseScore 4](https://musescore.org/)** 使用：
1. 直接將輸出路徑中的 `your_song_tab.musicxml` 拖曳進 MuseScore 4。
2. 軟體會自動渲染出專業排版的**「上方五線譜 + 下方六線譜」雙軌對照**。
3. 您將能在樂譜上看到完美的擊弦、勾弦圓滑線（Slurs）與滑音斜線（Slides），且格數與弦號清晰無誤！
4. 支援即時發聲播放，您可以邊播邊聽，對照轉譜的精準度與彈奏流暢感。

---

## 📄 開源授權

本專案採用 **[MIT License](LICENSE)** 開源授權，歡迎自由修改與商業應用。
# 📈 未來更新方向

本專案的下一步開發計畫分為多個階段，旨在提升譜面品質、擴增功能與增強使用者體驗。以下為目前規劃的路線圖：

## Phase 1 – 節拍校正與量化
- 引入 **beat‑tracking**（如 madmom）偵測節拍，並使用 **Dynamic Time Warping (DTW)** 將音符對齊至 1/16、1/32 等節拍格子。
- 在 `TabNote` 中加入 `quantized_start` 與 `duration`，確保譜面節奏不會漂移。

## Phase 2 – 吉他技巧深度偵測
- 訓練小型 **CNN / RNN** 模型辨識 **Bend、Vibrato、Tap** 等技巧，並於 `tab_mapper.py` 中加入 `detect_technique` 呼叫。
- 更新 MusicXML 標籤，使譜面能正確呈現這些高級演奏技巧。

## Phase 3 – 多模態對位 (Audio + Tab Database)
- 建置本地 **FAISS** 向量索引，儲存既有吉他譜段的音符特徵。
- 轉譜後比對資料庫，使用 **DTW** 進行微調，提升音高與和弦的正確率。

## Phase 4 – 後處理 Transformer
- 開發 `post_processor.py`，採用 **Transformer**（Music Transformer）對音符序列進行語意化優化。
- 結合音樂理論知識圖，修正不合理的指法與節奏安排。

## Phase 5 – CI、測試與使用者回饋迴路
- 在 GitHub Actions 中加入自動化 **MusicXML** 比對測試，使用 BLEU / F1 評分。
- UI 新增「手動校正 → 提交回饋」功能，收集使用者校正資料以持續微調模型。

---
