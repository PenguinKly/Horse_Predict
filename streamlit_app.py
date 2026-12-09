import html
import os
import warnings
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

from app import (
    _detect_hk_venue,
    api_get_status,
    api_get_weights,
    api_predict_hk,
    api_predict_jp,
)
from backtest_ai import run_single_day_backtest
from racing_engine import create_http_session

st.set_page_config(
    page_title="TurfQuant AI · Private Turf Club",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ===== 奢華黑金 × 玻璃擬態 · 手機原生級 CSS =====
st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700;800&family=Noto+Sans+TC:wght@400;500;700;900&family=Plus+Jakarta+Sans:wght@500;700;800&display=swap');

  :root {
    --bg-obsidian: #07090f;
    --glass: rgba(17, 22, 35, 0.78);
    --glass-2: rgba(24, 31, 49, 0.85);
    --border-fine: rgba(255, 255, 255, 0.08);
    --border-gold: rgba(212, 175, 55, 0.36);
    --gold: #e6c66e;
    --gold-bright: #f7dfa0;
    --emerald: #34d399;
    --rose: #fb7185;
    --sky: #7dd3fc;
    --muted: #8b9bb4;
    --text: #f3f5f9;
  }

  /* 隱藏 Streamlit 原生頂欄與頁尾，打造純淨原生 App 視覺 */
  #MainMenu, footer, header[data-testid="stHeader"], .stDeployButton {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
  }

  html, body, [data-testid="stAppViewContainer"] {
    background:
      radial-gradient(ellipse 80% 45% at 50% -10%, rgba(212, 175, 55, 0.13), transparent 65%),
      radial-gradient(ellipse 60% 35% at 95% 15%, rgba(16, 185, 129, 0.09), transparent 60%),
      var(--bg-obsidian) !important;
    color: var(--text) !important;
    font-family: 'Plus Jakarta Sans', 'Noto Sans TC', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased;
  }

  .block-container {
    padding-top: 0.75rem !important;
    padding-bottom: 3rem !important;
    max-width: 960px !important;
  }
  @media (max-width: 768px) {
    .block-container {
      padding-left: 0.7rem !important;
      padding-right: 0.7rem !important;
      padding-top: 0.55rem !important;
    }
  }

  /* 奢華頂部品牌欄 */
  .tq-brand {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 16px;
    margin-bottom: 12px;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(22, 28, 45, 0.92), rgba(12, 16, 26, 0.95));
    border: 1px solid var(--border-gold);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.07);
    backdrop-filter: blur(16px);
  }
  .tq-brand-left {
    display: flex;
    align-items: center;
    gap: 11px;
  }
  .tq-logo-orb {
    width: 38px;
    height: 38px;
    border-radius: 12px;
    background: linear-gradient(135deg, #f5d07a 0%, #b88a22 100%);
    color: #0b0e14;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    font-weight: 900;
    box-shadow: 0 4px 14px rgba(212, 175, 55, 0.35);
    flex-shrink: 0;
  }
  .tq-brand-title {
    font-size: 1.08rem;
    font-weight: 900;
    letter-spacing: 0.02em;
    background: linear-gradient(90deg, #ffffff 0%, #f5d88a 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.2;
  }
  .tq-brand-sub {
    font-size: 0.70rem;
    color: var(--muted);
    letter-spacing: 0.04em;
    margin-top: 2px;
  }
  .tq-live-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.32);
    color: #6ee7b7;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    white-space: nowrap;
  }
  .tq-live-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 8px #34d399;
  }

  /* 改裝 Streamlit Tabs 為浮動玻璃分頁膠囊 */
  .stTabs [data-baseweb="tab-list"] {
    gap: 6px !important;
    background: rgba(15, 20, 32, 0.85) !important;
    padding: 5px !important;
    border-radius: 15px !important;
    border: 1px solid var(--border-fine) !important;
    margin-bottom: 12px !important;
  }
  .stTabs [data-baseweb="tab"] {
    flex: 1 1 0 !important;
    justify-content: center !important;
    height: 38px !important;
    border-radius: 11px !important;
    padding: 0 8px !important;
    font-size: 0.84rem !important;
    font-weight: 700 !important;
    color: #94a3b8 !important;
    background: transparent !important;
    border: none !important;
    transition: all 0.2s ease !important;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(212, 175, 55, 0.22), rgba(212, 175, 55, 0.08)) !important;
    color: var(--gold-bright) !important;
    border: 1px solid rgba(212, 175, 55, 0.38) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
  }
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
    display: none !important;
  }

  /* 改裝水平 Radio 為 iOS 風格可滑動膠囊選單 */
  div[role="radiogroup"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    gap: 6px !important;
    padding: 4px 2px 6px !important;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
  }
  div[role="radiogroup"]::-webkit-scrollbar { display: none; }
  div[role="radiogroup"] > label {
    background: rgba(20, 26, 42, 0.88) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 999px !important;
    padding: 6px 13px !important;
    margin: 0 !important;
    flex: 0 0 auto !important;
    cursor: pointer !important;
    transition: all 0.16s ease !important;
  }
  div[role="radiogroup"] > label > div:first-child {
    display: none !important;
  }
  div[role="radiogroup"] > label p {
    font-size: 0.80rem !important;
    font-weight: 700 !important;
    color: #cbd5e1 !important;
    white-space: nowrap !important;
    margin: 0 !important;
  }
  div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, #e5c365, #b98b24) !important;
    border-color: #f7dfa0 !important;
    box-shadow: 0 4px 14px rgba(212, 175, 55, 0.32) !important;
  }
  div[role="radiogroup"] > label:has(input:checked) p {
    color: #0b0e14 !important;
    font-weight: 800 !important;
  }

  /* 奢華按鈕系統 */
  .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #e7c568 0%, #c69628 55%, #a87b18 100%) !important;
    color: #090c12 !important;
    border: 1px solid rgba(255, 232, 165, 0.5) !important;
    border-radius: 14px !important;
    min-height: 46px !important;
    font-size: 0.94rem !important;
    font-weight: 900 !important;
    letter-spacing: 0.03em !important;
    box-shadow: 0 8px 22px rgba(212, 175, 55, 0.26), inset 0 1px 0 rgba(255, 255, 255, 0.45) !important;
    transition: transform 0.12s ease, box-shadow 0.2s ease !important;
  }
  .stButton > button[kind="primary"]:active {
    transform: scale(0.985) !important;
  }
  .stButton > button[kind="secondary"] {
    background: rgba(20, 26, 42, 0.85) !important;
    color: #dbe4f3 !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 12px !important;
    min-height: 36px !important;
    padding: 4px 10px !important;
    font-size: 0.76rem !important;
    font-weight: 700 !important;
  }
  .stButton > button[kind="secondary"]:hover {
    border-color: var(--border-gold) !important;
    color: var(--gold-bright) !important;
  }

  /* 輸入框與摺疊區質感 */
  [data-testid="stDateInput"] input, [data-testid="stTextInput"] input {
    background: rgba(15, 20, 32, 0.92) !important;
    border: 1px solid rgba(255, 255, 255, 0.11) !important;
    border-radius: 12px !important;
    color: #f8fafc !important;
    font-weight: 600 !important;
  }
  [data-testid="stExpander"] {
    background: rgba(15, 20, 32, 0.65) !important;
    border: 1px solid var(--border-fine) !important;
    border-radius: 14px !important;
    overflow: hidden;
  }

  /* 等寬數字，如金融終端般精準對齊 */
  .mono {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
  }

  /* 4欄永不換行的玻璃 KPI 條（手機也完美橫排） */
  .tq-kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 7px;
    margin: 8px 0 12px;
  }
  .tq-kpi-cell {
    background: var(--glass);
    border: 1px solid var(--border-fine);
    border-radius: 13px;
    padding: 9px 6px;
    text-align: center;
    backdrop-filter: blur(12px);
  }
  .tq-kpi-lbl {
    font-size: 0.66rem;
    color: var(--muted);
    margin-bottom: 3px;
  }
  .tq-kpi-val {
    font-size: 0.94rem;
    font-weight: 800;
    color: #f8fafc;
    font-family: 'JetBrains Mono', monospace;
  }
  .tq-kpi-gold { color: var(--gold-bright); }
  .tq-kpi-green { color: var(--emerald); }

  /* 賽事主卡片 */
  .tq-card {
    background: linear-gradient(165deg, rgba(21, 27, 43, 0.92) 0%, rgba(12, 16, 26, 0.96) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 20px;
    padding: 15px 14px;
    margin-bottom: 14px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  }
  .tq-race-hdr {
    display: flex;
    flex-direction: column;
    gap: 7px;
    padding-bottom: 11px;
    margin-bottom: 11px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
  }
  .tq-race-title-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
  }
  .tq-race-title {
    font-size: 1.06rem;
    font-weight: 900;
    color: #ffffff;
    line-height: 1.25;
  }
  .tq-meta {
    font-size: 0.76rem;
    color: var(--muted);
  }
  .tq-badges-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: center;
  }

  /* 徽章系統 */
  .tq-badge {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.01em;
    background: rgba(255, 255, 255, 0.06);
    color: #cbd5e1;
    border: 1px solid rgba(255, 255, 255, 0.08);
  }
  .b-hk { background: rgba(16, 185, 129, 0.14); color: #6ee7b7; border-color: rgba(52, 211, 153, 0.32); }
  .b-jp { background: rgba(244, 63, 94, 0.14); color: #fda4af; border-color: rgba(251, 113, 133, 0.34); }
  .b-g1 { background: linear-gradient(135deg, rgba(245, 208, 122, 0.24), rgba(184, 138, 34, 0.14)); color: #fde68a; border-color: rgba(245, 208, 122, 0.45); }
  .b-dirt { background: rgba(180, 83, 9, 0.22); color: #fdba74; border-color: rgba(251, 146, 60, 0.36); }
  .b-blue { background: rgba(59, 130, 246, 0.14); color: #93c5fd; border-color: rgba(96, 165, 250, 0.34); }
  .b-going-fast { background: rgba(245, 158, 11, 0.15); color: #fcd34d; border-color: rgba(245, 158, 11, 0.36); }
  .b-going-good { background: rgba(16, 185, 129, 0.14); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.32); }
  .b-going-yield { background: rgba(56, 189, 248, 0.15); color: #7dd3fc; border-color: rgba(56, 189, 248, 0.36); }

  /* VIP 策略摘要卡 */
  .tq-strat {
    background: linear-gradient(135deg, rgba(212, 175, 55, 0.08), rgba(16, 185, 129, 0.05));
    border: 1px solid rgba(212, 175, 55, 0.22);
    border-left: 3px solid var(--gold);
    border-radius: 13px;
    padding: 10px 12px;
    margin: 0 0 12px;
    font-size: 0.81rem;
    line-height: 1.6;
    color: #e2e8f0;
  }
  .tq-strat-jp {
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.09), rgba(212, 175, 55, 0.05));
    border-color: rgba(244, 63, 94, 0.24);
    border-left-color: #fb7185;
  }
  .tq-strat-verdict {
    font-weight: 800;
    color: var(--gold-bright);
    margin-bottom: 3px;
  }

  /* 馬匹奢華卡片 */
  .tq-runner {
    background: rgba(13, 17, 29, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 15px;
    padding: 12px 12px 11px;
    margin-bottom: 9px;
    position: relative;
    overflow: hidden;
  }
  .tq-runner-p1 {
    border-color: rgba(212, 175, 55, 0.52);
    background: linear-gradient(145deg, rgba(212, 175, 55, 0.13) 0%, rgba(14, 19, 32, 0.95) 55%);
    box-shadow: 0 6px 20px rgba(212, 175, 55, 0.10);
  }
  .tq-runner-p1-jp {
    border-color: rgba(251, 113, 133, 0.52);
    background: linear-gradient(145deg, rgba(244, 63, 94, 0.14) 0%, rgba(14, 19, 32, 0.95) 55%);
    box-shadow: 0 6px 20px rgba(244, 63, 94, 0.10);
  }
  .tq-runner-p2 {
    border-color: rgba(147, 197, 253, 0.26);
    background: linear-gradient(145deg, rgba(59, 130, 246, 0.08) 0%, rgba(13, 17, 29, 0.92) 55%);
  }
  .tq-runner-p3 {
    border-color: rgba(251, 191, 36, 0.22);
  }
  .tq-runner-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .tq-horse-wrap {
    display: flex;
    align-items: center;
    gap: 7px;
    min-width: 0;
  }
  .tq-num-pill {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #fff;
    font-size: 0.78rem;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    font-family: 'JetBrains Mono', monospace;
  }
  .tq-horse-name {
    font-size: 0.98rem;
    font-weight: 800;
    color: #ffffff;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .tq-win-big {
    font-size: 1.18rem;
    font-weight: 900;
    font-family: 'JetBrains Mono', monospace;
    color: var(--emerald);
    line-height: 1;
    flex-shrink: 0;
  }
  .tq-runner-p1 .tq-win-big { color: var(--gold-bright); }
  .tq-runner-p1-jp .tq-win-big { color: #fda4af; }

  /* 勝率能量條 */
  .tq-prob-track {
    width: 100%;
    height: 4px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.06);
    margin: 7px 0 8px;
    overflow: hidden;
  }
  .tq-prob-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #10b981, #34d399);
  }
  .tq-prob-fill-gold {
    background: linear-gradient(90deg, #c69628, #f7dfa0);
  }
  .tq-prob-fill-jp {
    background: linear-gradient(90deg, #e11d48, #fb7185);
  }

  .tq-stats-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 5px;
  }
  .tq-stat-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.04);
    border-radius: 9px;
    padding: 5px 4px;
    text-align: center;
  }
  .tq-stat-lbl { font-size: 0.63rem; color: var(--muted); }
  .tq-stat-val {
    font-size: 0.82rem;
    font-weight: 800;
    color: #f1f5f9;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 1px;
  }

  .tq-shap {
    margin-top: 7px;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .tq-pro {
    font-size: 0.67rem;
    color: #6ee7b7;
    background: rgba(16, 185, 129, 0.10);
    border: 1px solid rgba(52, 211, 153, 0.22);
    padding: 1px 7px;
    border-radius: 999px;
  }
  .tq-con {
    font-size: 0.67rem;
    color: #fca5a5;
    background: rgba(239, 68, 68, 0.10);
    border: 1px solid rgba(248, 113, 113, 0.22);
    padding: 1px 7px;
    border-radius: 999px;
  }

  .tq-exotic-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
  }
  .tq-exotic-chip {
    background: rgba(212, 175, 55, 0.11);
    border: 1px solid rgba(212, 175, 55, 0.30);
    color: #fde68a;
    border-radius: 10px;
    padding: 4px 9px;
    font-size: 0.74rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
  }

  /* 2D 沙盤 */
  .tq-pace-box {
    position: relative;
    height: 185px;
    background: linear-gradient(90deg, rgba(212, 175, 55, 0.08) 0%, rgba(13, 18, 30, 0.65) 50%, rgba(59, 130, 246, 0.09) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    margin-top: 6px;
    overflow: hidden;
  }
  .tq-pace-lbl {
    position: absolute;
    font-size: 0.65rem;
    color: #8b9bb4;
    font-weight: 700;
  }
  .tq-pace-dot {
    position: absolute;
    transform: translate(-50%, -50%);
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 800;
    white-space: nowrap;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.55);
  }

  /* 提示橫幅 */
  .tq-banner {
    background: rgba(20, 27, 45, 0.85);
    border: 1px solid rgba(96, 165, 250, 0.25);
    border-radius: 13px;
    padding: 9px 12px;
    margin-bottom: 9px;
    font-size: 0.79rem;
    line-height: 1.5;
    color: #dbeafe;
  }
  .tq-banner-warn {
    background: rgba(245, 158, 11, 0.10);
    border-color: rgba(245, 158, 11, 0.34);
    color: #fef3c7;
  }
  .tq-banner-ok {
    background: rgba(16, 185, 129, 0.10);
    border-color: rgba(52, 211, 153, 0.34);
    color: #d1fae5;
  }
  .tq-sec-lbl {
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--muted);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin: 2px 0 5px;
  }
  .tq-footer-note {
    text-align: center;
    font-size: 0.72rem;
    color: #64748b;
    padding: 14px 6px 4px;
  }
</style>
""",
    unsafe_allow_html=True,
)

WAKU_COLORS = {
    1: ("#f8fafc", "#0f172a"),
    2: ("#1e293b", "#f8fafc"),
    3: ("#dc2626", "#ffffff"),
    4: ("#2563eb", "#ffffff"),
    5: ("#eab308", "#0f172a"),
    6: ("#16a34a", "#ffffff"),
    7: ("#ea580c", "#ffffff"),
    8: ("#ec4899", "#ffffff"),
}

HK_SPECIAL_DATES = {
    "2026-12-09": "🌟 騎師賽",
    "2026-12-13": "🏆 浪琴國際賽",
}
JP_SPECIAL_DATES = {
    "2026-12-13": "🌸 阪神JF",
    "2026-12-20": "⚡ 朝日盃",
    "2026-12-27": "👑 有馬紀念",
}


def _esc(val) -> str:
    return html.escape(str(val)) if val is not None else ""


def _hk_today() -> date:
    """永遠以香港時間 (UTC+8) 取得今日日期，避免雲端主機 UTC 時差偏移"""
    return datetime.now(timezone(timedelta(hours=8))).date()


def _upcoming_hk_dates(count: int = 3):
    today = _hk_today()
    out = []
    for i in range(0, 18):
        d = today + timedelta(days=i)
        if d.weekday() in (2, 6):
            iso = d.strftime("%Y-%m-%d")
            md = d.strftime("%m/%d")
            lbl = HK_SPECIAL_DATES.get(iso) or (f"{'🔥' if d == today else '🏇'} {md} {'谷草' if d.weekday() == 2 else '沙田'}")
            if iso in HK_SPECIAL_DATES:
                lbl = f"{HK_SPECIAL_DATES[iso].split(' ')[0]} {md} {HK_SPECIAL_DATES[iso].split(' ')[1]}"
            out.append((d, lbl))
            if len(out) >= count:
                break
    return out


def _upcoming_jp_dates(count: int = 3):
    today = _hk_today()
    out = []
    if today.weekday() == 5:
        out.append((today, f"🐎 {today.strftime('%m/%d')} 週六"))
    for i in range(0, 25):
        d = today + timedelta(days=i)
        if d.weekday() == 6:
            iso = d.strftime("%Y-%m-%d")
            md = d.strftime("%m/%d")
            sp = JP_SPECIAL_DATES.get(iso)
            lbl = f"{sp.split(' ')[0]} {md} {sp.split(' ')[1]}" if sp else f"🏆 {md} 週日重賞"
            out.append((d, lbl))
            if len(out) >= count:
                break
    return out


def _default_hk_race_date() -> date:
    ups = _upcoming_hk_dates(1)
    return ups[0][0] if ups else _hk_today()


def _default_jp_race_date() -> date:
    ups = _upcoming_jp_dates(1)
    return ups[0][0] if ups else _hk_today()


def _default_bt_hk_date() -> date:
    today = _hk_today()
    for i in range(1, 8):
        d = today - timedelta(days=i)
        if d.weekday() in (2, 6):
            return d
    return today - timedelta(days=1)


def _set_date_state(key: str, val: date):
    st.session_state[key] = val


def _fmt_odds(val) -> str:
    if val is None:
        return "--"
    try:
        return f"{float(val):.1f}"
    except Exception:
        return "--"


def _fmt_ev(val) -> str:
    if val is None:
        return "--"
    try:
        v = float(val)
        color = "#34d399" if v >= 1.06 else ("#f7dfa0" if v >= 0.95 else "#94a3b8")
        return f"<span style='color:{color}'>{v:.2f}</span>"
    except Exception:
        return "--"


def _render_pace_map_html(pace_map: dict, is_jp: bool = False) -> str:
    if not pace_map or not pace_map.get("points"):
        return ""
    dots = []
    for pt in pace_map["points"]:
        rk = pt.get("rank", 9)
        if rk == 1:
            bg, fg = ("#f43f5e", "#fff") if is_jp else ("#e6c66e", "#090c12")
        elif rk <= 3:
            bg, fg = "#34d399", "#052e16"
        elif rk <= 5:
            bg, fg = "#3b82f6", "#ffffff"
        else:
            bg, fg = "#334155", "#cbd5e1"
        label = f"#{pt['horse_no']}"
        if rk <= 3:
            label += f" {str(pt['name'])[:4]}"
        dots.append(
            f"<div class='tq-pace-dot' style='left:{pt['x']}%;top:{pt['y']}%;background:{bg};color:{fg};'>"
            f"{_esc(label)}</div>"
        )
    regime = _esc(pace_map.get("regime", ""))
    return (
        f"<div style='font-size:0.78rem;color:#cbd5e1;margin-bottom:5px;'>{regime}</div>"
        "<div class='tq-pace-box'>"
        "<div class='tq-pace-lbl' style='left:8px;top:6px;'>⬅️ 領放 · 內欄</div>"
        "<div class='tq-pace-lbl' style='right:8px;top:6px;'>後追 · 內欄 ➡️</div>"
        "<div class='tq-pace-lbl' style='left:8px;bottom:6px;'>⬅️ 領放 · 外疊</div>"
        "<div class='tq-pace-lbl' style='right:8px;bottom:6px;'>後追 · 外疊 ➡️</div>"
        + "".join(dots)
        + "</div>"
    )


def _render_runner_card(r: dict, max_prob: float, is_jp: bool = False) -> str:
    rk = r.get("rank", 99)
    rank_icon = {1: "🥇", 2: "🥈", 3: "🥉", 4: "④"}.get(rk, f"#{rk}")
    if rk == 1:
        top_cls = "tq-runner-p1-jp" if is_jp else "tq-runner-p1"
        bar_cls = "tq-prob-fill-jp" if is_jp else "tq-prob-fill-gold"
    elif rk == 2:
        top_cls, bar_cls = "tq-runner-p2", ("tq-prob-fill-jp" if is_jp else "")
    elif rk == 3:
        top_cls, bar_cls = "tq-runner-p3", ("tq-prob-fill-jp" if is_jp else "")
    else:
        top_cls, bar_cls = "", ("tq-prob-fill-jp" if is_jp else "")

    num_style = ""
    if is_jp and r.get("waku"):
        bg, fg = WAKU_COLORS.get(int(r["waku"]), ("#334155", "#fff"))
        num_style = f"background:{bg};color:{fg};border-color:rgba(255,255,255,0.22);"

    badges = []
    if r.get("smart_money"):
        badges.append("<span class='tq-badge b-g1'>⚡落飛</span>")
    if r.get("strong_jockey_up"):
        badges.append("<span class='tq-badge b-blue'>🔼強配</span>")
    if (r.get("kelly_pct") or 0) > 0:
        badges.append(f"<span class='tq-badge b-hk'>💰凱利 {r['kelly_pct']:.1f}%</span>")
    elif r.get("ev") is not None and r["ev"] >= 1.06:
        badges.append(f"<span class='tq-badge b-hk'>💎EV {r['ev']:.2f}</span>")

    sub_parts = [f"{_esc(r.get('jockey', '--'))}"]
    if is_jp:
        sub_parts.append(f"{r.get('waku', '-')}枠 · {_esc(r.get('sex_age', ''))} · {r.get('weight', '--')}kg")
    else:
        sub_parts.append(f"{r.get('draw', '--')}檔 · {int(round(r.get('weight', 0)))}磅 · 評分 {_esc(r.get('rating', '--'))}")

    shap = r.get("shap") or {}
    pros = shap.get("pros") or []
    cons = shap.get("cons") or []
    shap_html = ""
    if pros or cons:
        p_txt = "".join(f"<span class='tq-pro'>▲ {_esc(p['feature'])}</span>" for p in pros[:3])
        c_txt = "".join(f"<span class='tq-con'>▼ {_esc(c['feature'])}</span>" for c in cons[:2])
        shap_html = f"<div class='tq-shap'>{p_txt}{c_txt}</div>"

    wp = float(r.get("win_prob", 0.0))
    wp_pct = wp * 100.0
    pp_pct = float(r.get("place_prob", 0.0)) * 100.0
    bar_w = min(100.0, max(6.0, (wp / max(max_prob, 0.15)) * 100.0))
    live_od = _fmt_odds(r.get("live_odds"))
    fair_od = _fmt_odds(r.get("fair_odds"))
    ev_html = _fmt_ev(r.get("ev"))
    badge_row = f"<div style='display:flex;gap:4px;flex-wrap:wrap;margin-top:5px;'>{''.join(badges)}</div>" if badges else ""

    return (
        f"<div class='tq-runner {top_cls}'>"
        f"<div class='tq-runner-top'>"
        f"<div class='tq-horse-wrap'>"
        f"<span style='font-size:0.95rem;'>{rank_icon}</span>"
        f"<span class='tq-num-pill' style='{num_style}'>{r.get('horse_no')}</span>"
        f"<div style='min-width:0;'>"
        f"<div class='tq-horse-name'>{_esc(r.get('name'))}</div>"
        f"<div class='tq-meta'>{' · '.join(sub_parts)}</div>"
        f"</div>"
        f"</div>"
        f"<div class='tq-win-big'>{wp_pct:.1f}%</div>"
        f"</div>"
        f"<div class='tq-prob-track'><div class='tq-prob-fill {bar_cls}' style='width:{bar_w:.1f}%;'></div></div>"
        f"<div class='tq-stats-grid'>"
        f"<div class='tq-stat-box'><div class='tq-stat-lbl'>入位率</div><div class='tq-stat-val'>{pp_pct:.0f}%</div></div>"
        f"<div class='tq-stat-box'><div class='tq-stat-lbl'>合理賠率</div><div class='tq-stat-val'>{fair_od}</div></div>"
        f"<div class='tq-stat-box'><div class='tq-stat-lbl'>即時獨贏</div><div class='tq-stat-val' style='color:#f7dfa0;'>{live_od}</div></div>"
        f"<div class='tq-stat-box'><div class='tq-stat-lbl'>價值 EV</div><div class='tq-stat-val'>{ev_html}</div></div>"
        f"</div>"
        f"{badge_row}"
        f"{shap_html}"
        f"</div>"
    )


def _render_race_card(rc: dict, is_jp: bool = False):
    badges = []
    if rc.get("is_g1"):
        badges.append("<span class='tq-badge b-g1'>🏆 G1 國際大賽</span>")
    if rc.get("is_dirt"):
        badges.append("<span class='tq-badge b-dirt'>泥地</span>")

    going_txt = rc.get("going") or "待公佈"
    going_bkt = rc.get("going_bucket") or "GOOD"
    if going_txt == "待公佈":
        badges.append("<span class='tq-badge'>☁️ 場地待公佈</span>")
    elif going_bkt == "YIELD":
        badges.append(f"<span class='tq-badge b-going-yield'>🌧️ {_esc(going_txt)}</span>")
    elif going_bkt == "FAST":
        badges.append(f"<span class='tq-badge b-going-fast'>☀️ {_esc(going_txt)}</span>")
    else:
        badges.append(f"<span class='tq-badge b-going-good'>🌿 {_esc(going_txt)}</span>")

    if rc.get("benter_active"):
        badges.append(f"<span class='tq-badge b-blue'>⚖️ 融合 {int(round(rc.get('market_weight', 0)*100))}%</span>")
    else:
        badges.append("<span class='tq-badge b-hk'>🎯 純AI基本面</span>")

    if rc.get("bias_applied"):
        badges.append("<span class='tq-badge b-g1'>🧭 已套用偏差</span>")
    if is_jp and rc.get("source_tag"):
        badges.append(f"<span class='tq-badge b-jp'>{_esc(rc['source_tag'])}</span>")

    lr = rc.get("live_result")
    res_banner = ""
    if lr:
        hit_tags = []
        if lr.get("hit_win"):
            hit_tags.append("🎯 命中獨贏")
        elif lr.get("hit_top3_win"):
            hit_tags.append("✅ 前3涵蓋頭馬")
        if lr.get("hit_quinella"):
            hit_tags.append("💎 命中連贏膽拖")
        hit_str = " · ".join(hit_tags) if hit_tags else f"頭馬 AI 排 #{lr.get('winner_ai_rank', '--')}"
        w_odds = f" [{lr['winner_odds']}倍]" if lr.get("winner_odds") else ""
        res_banner = (
            f"<div class='tq-banner tq-banner-ok'>"
            f"🏁 <b>官方賽果</b>：🥇({lr['winner_no']}){_esc(lr['winner_name'])}{w_odds} · "
            f"🥈{_esc(lr.get('second_str',''))} · 🥉{_esc(lr.get('third_str',''))}<br>"
            f"<b>對帳</b>：{_esc(hit_str)}</div>"
        )

    strat = rc.get("strategy") or {}
    strat_cls = "tq-strat tq-strat-jp" if is_jp else "tq-strat"

    exotic = rc.get("exotic_ev") or {}
    ex_html = ""
    qin_list = exotic.get("qin") or []
    qpl_list = exotic.get("qpl") or []
    if qin_list or qpl_list:
        chips = [
            f"<span class='tq-exotic-chip'>連贏 {item['pair']} · {item['odds']}倍 (EV {item['ev']:.2f})</span>"
            for item in qin_list[:3]
        ] + [
            f"<span class='tq-exotic-chip'>位置Q {item['pair']} · {item['odds']}倍 (EV {item['ev']:.2f})</span>"
            for item in qpl_list[:3]
        ]
        ex_html = (
            "<div style='margin:2px 0 11px;'>"
            "<div style='font-size:0.72rem;color:#f7dfa0;font-weight:800;letter-spacing:0.03em;'>💎 高價值連贏 / 位置Q 掃描</div>"
            f"<div class='tq-exotic-row'>{''.join(chips)}</div></div>"
        )

    runners = rc.get("runners") or []
    max_prob = max((float(r.get("win_prob", 0.0)) for r in runners), default=0.25)
    top_cards_html = "".join(_render_runner_card(r, max_prob=max_prob, is_jp=is_jp) for r in runners[:4])

    st.markdown(
        f"<div class='tq-card'>"
        f"<div class='tq-race-hdr'>"
        f"<div class='tq-race-title-row'>"
        f"<div><div class='tq-race-title'>{_esc(rc.get('title'))}</div>"
        f"<div class='tq-meta'>{_esc(rc.get('surface_label'))} · {rc.get('distance')}米 · {_esc(rc.get('class_label'))}</div></div>"
        f"</div>"
        f"<div class='tq-badges-row'>{''.join(badges)}</div>"
        f"</div>"
        f"{res_banner}"
        f"<div class='{strat_cls}'>"
        f"<div class='tq-strat-verdict'>{_esc(strat.get('verdict', ''))}</div>"
        f"<div>📋 <b>連贏膽拖</b>：{_esc(strat.get('quinella', '--'))}</div>"
        f"<div>🎲 <b>四連環</b>：{_esc(strat.get('tierce', '--'))}</div>"
        f"<div>{_esc(strat.get('kelly_pick', '--'))}</div>"
        f"</div>"
        f"{ex_html}"
        f"{top_cards_html}"
        f"</div>",
        unsafe_allow_html=True,
    )

    with st.expander(f"📋 完整出馬表 ({len(runners)} 匹)  &  🗺️ 2D 步速沙盤", expanded=False):
        st.markdown(_render_pace_map_html(rc.get("pace_map") or {}, is_jp=is_jp), unsafe_allow_html=True)
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        rows = []
        for r in runners:
            row = {
                "排": r.get("rank"),
                "號": r.get("horse_no"),
                "馬名": r.get("name"),
                "騎師": r.get("jockey"),
                "勝率%": round(r.get("win_prob", 0.0) * 100.0, 1),
                "入位%": round(r.get("place_prob", 0.0) * 100.0, 1),
                "合理": r.get("fair_odds"),
                "獨贏": r.get("live_odds"),
                "EV": r.get("ev"),
            }
            if not is_jp:
                row["檔"] = r.get("draw")
                row["評分"] = r.get("rating")
            else:
                row["枠"] = r.get("waku")
                row["負磅"] = r.get("weight")
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ===== 頂部奢華品牌欄 =====
st.markdown(
    """
<div class="tq-brand">
  <div class="tq-brand-left">
    <div class="tq-logo-orb">🏇</div>
    <div>
      <div class="tq-brand-title">TURFQUANT AI</div>
      <div class="tq-brand-sub">HKJC × JRA 私人量化賽馬終端</div>
    </div>
  </div>
  <div class="tq-live-pill"><span class="tq-live-dot"></span>3-MODEL LIVE</div>
</div>
""",
    unsafe_allow_html=True,
)

tab_hk, tab_jp, tab_bt, tab_stat = st.tabs(["🇭🇰 香港", "🇯🇵 日本", "📊 回測", "🧠 模型"])

# ==================== TAB 1: 香港賽馬 ====================
with tab_hk:
    if "hk_date_pick" not in st.session_state:
        st.session_state["hk_date_pick"] = _default_hk_race_date()

    hk_ups = _upcoming_hk_dates(3)
    if hk_ups:
        q_cols = st.columns(len(hk_ups))
        for idx, (d_opt, lbl_opt) in enumerate(hk_ups):
            with q_cols[idx]:
                st.button(
                    lbl_opt,
                    key=f"hk_q_{idx}",
                    use_container_width=True,
                    on_click=_set_date_state,
                    args=("hk_date_pick", d_opt),
                )

    c_date, c_mode = st.columns([1.05, 1.95])
    with c_date:
        hk_date_obj = st.date_input("賽事日期", key="hk_date_pick", label_visibility="collapsed")
        hk_date_str = hk_date_obj.strftime("%Y/%m/%d")
    with c_mode:
        hk_mode_lbl = st.radio(
            "策略模式",
            ["🧠 AI主導 15%", "🎯 純AI 0%", "⚖️ 市場平衡 35%"],
            horizontal=True,
            label_visibility="collapsed",
            key="hk_mode_radio",
        )
        hk_mw_map = {"🧠 AI主導 15%": 15, "🎯 純AI 0%": 0, "⚖️ 市場平衡 35%": 35}
        hk_mw_pct = hk_mw_map[hk_mode_lbl]

    with st.expander("⚙️ 進階調參（跑道偏差 / 忽視騎練 / 自訂權重）", expanded=False):
        a1, a2 = st.columns(2)
        with a1:
            hk_apply_bias = st.toggle("🧭 套用今日跑道偏差微調", value=True, key="hk_bias")
        with a2:
            hk_ignore_jockey = st.toggle("🚫 忽視騎練（純馬匹實力）", value=False, key="hk_ig")
        hk_custom_mw = st.slider("微調市場融合權重 (%)", 0, 55, hk_mw_pct, 5, key="hk_mw_custom")
        if hk_custom_mw != hk_mw_pct:
            hk_mw_pct = hk_custom_mw

    if st.button("🚀 開始香港預測 · 同步即時賠率與場地", type="primary", use_container_width=True, key="btn_hk"):
        with st.spinner(f"正在連線馬會取得 {hk_date_str} 排位、場地狀況與即時賠率..."):
            try:
                res = api_predict_hk(
                    hk_date_str,
                    ignore_jockey=hk_ignore_jockey,
                    market_weight=hk_mw_pct / 100.0,
                    apply_bias=hk_apply_bias,
                )
                st.session_state["hk_result"] = res
                st.session_state["hk_updated_at"] = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M:%S")
                # 自動預設選中第一場未開跑場次
                if res.get("ok") and res.get("races"):
                    unrun_idx = next((i for i, r in enumerate(res["races"]) if not r.get("live_result")), 0)
                    r0 = res["races"][unrun_idx]
                    ico = " 🏆" if r0.get("is_g1") else ""
                    st.session_state["hk_race_pill"] = f"R{r0['race_no']}{ico}"
            except Exception as e:
                st.session_state["hk_result"] = {"ok": False, "error": f"系統執行錯誤：{e}", "races": []}

    hk_res = st.session_state.get("hk_result")
    if hk_res:
        if not hk_res.get("ok"):
            st.error(hk_res.get("error") or "無法取得排位表")
        else:
            races = hk_res["races"]
            venue_cn = "沙田 ST" if hk_res.get("venue") == "ST" else "跑馬地 HV"
            benter_cnt = sum(1 for r in races if r.get("benter_active"))
            sc = hk_res.get("scorecard") or {}

            st.markdown(
                f"<div class='tq-kpi-strip'>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>賽場 / 場次</div><div class='tq-kpi-val'>{venue_cn} · {len(races)}R</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>即時賠率</div><div class='tq-kpi-val {'tq-kpi-green' if benter_cnt else ''}'>{benter_cnt}/{len(races)}</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>已完 / 獨贏</div><div class='tq-kpi-val tq-kpi-gold'>{sc.get('completed',0)} / {sc.get('win_hits',0)}</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>更新時間</div><div class='tq-kpi-val'>{st.session_state.get('hk_updated_at', '--')}</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if hk_mw_pct > 0 and benter_cnt == 0:
                st.markdown(
                    "<div class='tq-banner tq-banner-warn'>⚠️ <b>未取得即時賠率（目前為純 AI 預測）</b>："
                    "可能尚未開盤（馬會通常賽前一天中午開盤），或雲端主機 IP 受限。</div>",
                    unsafe_allow_html=True,
                )

            tb = hk_res.get("track_bias") or {}
            if tb.get("active") and tb.get("summary"):
                st.markdown(f"<div class='tq-banner tq-banner-warn'>🧭 <b>今日跑道偏差</b>：{_esc(tb['summary'])}</div>", unsafe_allow_html=True)

            parlays = hk_res.get("parlays") or []
            if parlays:
                with st.expander("🔗 跨場次過關組合推薦 (2串1 / 3串1)", expanded=False):
                    p_lines = "".join(
                        f"<div style='margin-bottom:6px;'><b style='color:#f7dfa0;'>{_esc(p['type'])}</b>：{_esc(p['legs'])}<br>"
                        f"<span style='font-size:0.75rem;color:#94a3b8;'>{_esc(p['note'])}</span></div>"
                        for p in parlays
                    )
                    st.markdown(f"<div class='tq-banner' style='margin:0;'>{p_lines}</div>", unsafe_allow_html=True)

            # 單指橫向膠囊選場次（預設只顯示單場，避免手機瘋狂滑動）
            pill_labels = []
            pill_map = {}
            for r in races:
                ico = " 🏆" if r.get("is_g1") else ""
                if r.get("live_result"):
                    ico += " 🎯" if r["live_result"].get("hit_win") else " ✓"
                lbl = f"R{r['race_no']}{ico}"
                pill_labels.append(lbl)
                pill_map[lbl] = r
            pill_labels.append("全部")

            st.markdown("<div class='tq-sec-lbl'>點選場次（可左右滑動）</div>", unsafe_allow_html=True)
            if st.session_state.get("hk_race_pill") not in pill_labels:
                st.session_state["hk_race_pill"] = pill_labels[0]
            picked_pill = st.radio(
                "選擇場次",
                pill_labels,
                horizontal=True,
                label_visibility="collapsed",
                key="hk_race_pill",
            )

            if picked_pill == "全部":
                for rc in races:
                    _render_race_card(rc, is_jp=False)
            else:
                _render_race_card(pill_map[picked_pill], is_jp=False)
    else:
        st.markdown(
            "<div class='tq-banner'>✨ 點選上方快捷賽馬日，按下 <b>「開始香港預測」</b> 即可取得 31 維三模型勝率、場地狀況、EV 價值馬與連贏膽拖。</div>",
            unsafe_allow_html=True,
        )

# ==================== TAB 2: 日本 JRA ====================
with tab_jp:
    if "jp_date_pick" not in st.session_state:
        st.session_state["jp_date_pick"] = _default_jp_race_date()

    jp_ups = _upcoming_jp_dates(3)
    if jp_ups:
        jq_cols = st.columns(len(jp_ups))
        for idx, (d_opt, lbl_opt) in enumerate(jp_ups):
            with jq_cols[idx]:
                st.button(
                    lbl_opt,
                    key=f"jp_q_{idx}",
                    use_container_width=True,
                    on_click=_set_date_state,
                    args=("jp_date_pick", d_opt),
                )

    j1, j2 = st.columns([1.05, 1.95])
    with j1:
        jp_date_obj = st.date_input("JRA 賽事日期", key="jp_date_pick", label_visibility="collapsed")
        jp_date_str = jp_date_obj.strftime("%Y/%m/%d")
    with j2:
        jp_mode_lbl = st.radio(
            "JRA策略模式",
            ["🧠 AI主導 15%", "🎯 純AI 0%", "⚖️ 市場平衡 35%"],
            horizontal=True,
            label_visibility="collapsed",
            key="jp_mode_radio",
        )
        jp_mw_pct = {"🧠 AI主導 15%": 15, "🎯 純AI 0%": 0, "⚖️ 市場平衡 35%": 35}[jp_mode_lbl]

    with st.expander("⚙️ 進階設定（指定 Race ID / 忽視騎練）", expanded=False):
        jp_race_id = st.text_input("指定 netkeiba 12碼 Race ID（選填）", value="", placeholder="例如 202609050411", key="jp_rid")
        jp_ignore_jockey = st.toggle("🚫 忽視騎練權重", value=False, key="jp_ig")

    if st.button("🚀 開始日本重賞 / G1 預測", type="primary", use_container_width=True, key="btn_jp"):
        with st.spinner(f"正在連線 netkeiba / Yahoo 競馬 / 馬會繁中資料，執行 29 維三模型推演..."):
            try:
                res = api_predict_jp(
                    jp_date_str,
                    race_id_raw=jp_race_id.strip(),
                    ignore_jockey=jp_ignore_jockey,
                    market_weight=jp_mw_pct / 100.0,
                )
                st.session_state["jp_result"] = res
                st.session_state["jp_updated_at"] = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M:%S")
            except Exception as e:
                st.session_state["jp_result"] = {"ok": False, "error": f"系統執行錯誤：{e}", "races": []}

    jp_res = st.session_state.get("jp_result")
    if jp_res:
        if not jp_res.get("ok"):
            st.error(jp_res.get("error") or "找不到 JRA 賽事")
        else:
            jp_races = jp_res["races"]
            jp_benter_cnt = sum(1 for r in jp_races if r.get("benter_active"))
            st.markdown(
                f"<div class='tq-kpi-strip'>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>JRA 重賞</div><div class='tq-kpi-val tq-kpi-gold'>{len(jp_races)} 場</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>賠率融合</div><div class='tq-kpi-val {'tq-kpi-green' if jp_benter_cnt else ''}'>{jp_benter_cnt}/{len(jp_races)}</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>市場權重</div><div class='tq-kpi-val'>{jp_mw_pct}%</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>更新時間</div><div class='tq-kpi-val'>{st.session_state.get('jp_updated_at', '--')}</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if jp_mw_pct > 0 and jp_benter_cnt == 0:
                st.markdown(
                    "<div class='tq-banner tq-banner-warn'>⚠️ <b>目前未取得 JRA 即時賠率（已自動退回純 AI 預測）</b>："
                    "JRA 通常於週五晚間／週六早上開盤。</div>",
                    unsafe_allow_html=True,
                )
            for rc in jp_races:
                _render_race_card(rc, is_jp=True)
    else:
        st.markdown(
            "<div class='tq-banner'>🌸 選擇週六／週日重賞快捷鍵，按下 <b>「開始日本重賞 / G1 預測」</b> 即可自動同步繁中馬名、海外強馬評分與馬場狀況。</div>",
            unsafe_allow_html=True,
        )

# ==================== TAB 3: 單日回測 ====================
with tab_bt:
    b1, b2 = st.columns([1.2, 1.4])
    with b1:
        bt_date_obj = st.date_input("回測日期", value=_default_bt_hk_date(), key="bt_date_pick")
        bt_date_str = bt_date_obj.strftime("%Y/%m/%d")
    with b2:
        bt_venue = st.selectbox("賽事場地", ["AUTO (自動偵測)", "ST (沙田)", "HV (跑馬地)"], key="bt_venue")
    bt_ig = st.toggle("🚫 忽視騎練權重", value=False, key="bt_ig")

    if st.button("📊 執行香港單日無洩漏回測", type="primary", use_container_width=True, key="btn_bt"):
        with st.spinner(f"正在對 {bt_date_str} 執行嚴格無洩漏歷史回測..."):
            try:
                v_code = bt_venue.split(" ")[0]
                if v_code == "AUTO":
                    v_code = _detect_hk_venue(bt_date_str, create_http_session(4))
                if not v_code:
                    st.warning(f"找不到 {bt_date_str} 的香港賽事資料。")
                else:
                    stats = run_single_day_backtest(bt_date_str, v_code, ignore_jockey=bt_ig, quiet_mode=True)
                    st.session_state["bt_stats"] = (bt_date_str, v_code, stats)
            except Exception as e:
                st.error(f"回測失敗：{e}")

    if "bt_stats" in st.session_state:
        d_s, v_c, stats = st.session_state["bt_stats"]
        if not stats or stats.get("races", 0) == 0:
            st.warning(f"找不到 {d_s} [{v_c}] 的完賽資料。")
        else:
            n_r = stats["races"]
            roi = ((stats["flat_ret"] - stats["flat_cost"]) / stats["flat_cost"] * 100.0) if stats["flat_cost"] > 0 else 0.0
            st.markdown(
                f"<div class='tq-banner tq-banner-ok'>✅ <b>{d_s} [{v_c}]</b> 共完成 {n_r} 場嚴格樣本外回測</div>"
                f"<div class='tq-kpi-strip'>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>獨贏命中</div><div class='tq-kpi-val tq-kpi-gold'>{stats['top1']}/{n_r} ({stats['top1']/n_r*100:.0f}%)</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>前三涵蓋</div><div class='tq-kpi-val tq-kpi-green'>{stats['top3']}/{n_r} ({stats['top3']/n_r*100:.0f}%)</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>前四命中</div><div class='tq-kpi-val'>{stats['top4_sum']/n_r:.2f}/4</div></div>"
                f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>平注 ROI</div><div class='tq-kpi-val {'tq-kpi-green' if roi >= 0 else ''}'>{roi:+.1f}%</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

# ==================== TAB 4: 模型狀態與權重 ====================
with tab_stat:
    status = api_get_status()
    hk_s = status.get("hk", {})
    jp_s = status.get("jp", {})

    st.markdown("<div class='tq-sec-lbl'>🇭🇰 香港 31 維三模型 · 嚴格樣本外表現</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='tq-kpi-strip'>"
        f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>最新賽日</div><div class='tq-kpi-val'>{_esc(hk_s.get('latest_date','--'))[5:]}</div></div>"
        f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>純AI 獨/三</div><div class='tq-kpi-val'>{hk_s.get('top1','0')}/{hk_s.get('top3','0')}%</div></div>"
        f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>混合 獨/三</div><div class='tq-kpi-val tq-kpi-gold'>{hk_s.get('hybrid_top1','--')}/{hk_s.get('hybrid_top3','--')}%</div></div>"
        f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>凱利 ROI</div><div class='tq-kpi-val tq-kpi-green'>{_esc(hk_s.get('kelly_roi','--'))}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='tq-sec-lbl'>🇯🇵 日本 JRA 29 維三模型 · 嚴格樣本外表現</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='tq-kpi-strip'>"
        f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>重賞樣本</div><div class='tq-kpi-val'>{jp_s.get('races',0)} 場</div></div>"
        f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>G1 樣本</div><div class='tq-kpi-val'>{jp_s.get('g1_cnt',0)} 場</div></div>"
        f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>G1 獨贏</div><div class='tq-kpi-val tq-kpi-gold'>{jp_s.get('g1_top1','0')}%</div></div>"
        f"<div class='tq-kpi-cell'><div class='tq-kpi-lbl'>G1 ROI</div><div class='tq-kpi-val tq-kpi-green'>{_esc(jp_s.get('g1_roi','+0.0%'))}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    weights = api_get_weights()
    w1, w2 = st.columns(2)
    with w1:
        with st.expander("🇭🇰 香港模型 Top 12 特徵權重", expanded=False):
            hk_w = weights.get("hk") or []
            if hk_w:
                st.bar_chart(pd.DataFrame(hk_w[:12]).set_index("name")["weight"], color="#e6c66e")
    with w2:
        with st.expander("🇯🇵 日本 JRA Top 12 特徵權重", expanded=False):
            jp_w = weights.get("jp") or []
            if jp_w:
                st.bar_chart(pd.DataFrame(jp_w[:12]).set_index("name")["weight"], color="#fb7185")

st.markdown(
    "<div class='tq-footer-note'>📱 iPhone 點 Safari 底部「分享」➔「加入主畫面」，即享全螢幕原生 App 體驗</div>",
    unsafe_allow_html=True,
)
