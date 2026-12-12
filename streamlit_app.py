import html
import math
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
    api_get_horse_detail,
    api_get_status,
    api_get_weights,
    api_predict_hk,
    api_predict_jp,
)
from backtest_ai import run_single_day_backtest
from racing_engine import create_http_session

st.set_page_config(
    page_title="TurfQuant",
    page_icon="🏇",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ===== Authentic iOS 18 Dark Mode (Apple HIG) CSS =====
st.markdown(
    """
<style>
  :root {
    --ios-bg: #000000;
    --ios-card: #1C1C1E;
    --ios-card-elev: #2C2C2E;
    --ios-fill: rgba(118, 118, 128, 0.24);
    --ios-sep: rgba(84, 84, 88, 0.55);
    --ios-label: #FFFFFF;
    --ios-label-2: rgba(235, 235, 245, 0.62);
    --ios-label-3: rgba(235, 235, 245, 0.36);
    --ios-blue: #0A84FF;
    --ios-green: #30D158;
    --ios-orange: #FF9F0A;
    --ios-red: #FF453A;
    --ios-pink: #FF375F;
    --ios-cyan: #64D2FF;
    --ios-indigo: #5E5CE6;
  }

  /* 隱藏 Streamlit 原生列，呈現純淨 iOS 全螢幕體驗 */
  #MainMenu, footer, header[data-testid="stHeader"], .stDeployButton {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
  }

  html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
    background-color: var(--ios-bg) !important;
    color: var(--ios-label) !important;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "PingFang TC", "Helvetica Neue", sans-serif !important;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden !important;
    max-width: 100vw !important;
  }

  .block-container {
    padding-top: 0.6rem !important;
    padding-bottom: 3rem !important;
    max-width: 820px !important;
    overflow-x: hidden !important;
  }
  @media (max-width: 768px) {
    .block-container {
      padding-left: 0.85rem !important;
      padding-right: 0.85rem !important;
      padding-top: 0.45rem !important;
    }
  }

  /* iOS Navigation Large Title Header */
  .ios-nav {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    padding: 4px 2px 12px;
  }
  .ios-large-title {
    font-size: 1.78rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--ios-label);
    line-height: 1.1;
  }
  .ios-nav-sub {
    font-size: 0.78rem;
    color: var(--ios-label-2);
    margin-top: 3px;
    font-weight: 400;
  }
  .ios-live-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 10px;
    border-radius: 999px;
    background: var(--ios-card);
    color: var(--ios-green);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.01em;
  }
  .ios-live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ios-green);
  }

  /* iOS Segmented Control (Tabs) */
  .stTabs [data-baseweb="tab-list"] {
    gap: 2px !important;
    background: var(--ios-fill) !important;
    padding: 3px !important;
    border-radius: 10px !important;
    border: none !important;
    margin-bottom: 14px !important;
  }
  .stTabs [data-baseweb="tab"] {
    flex: 1 1 0 !important;
    justify-content: center !important;
    height: 32px !important;
    border-radius: 8px !important;
    padding: 0 6px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: var(--ios-label-2) !important;
    background: transparent !important;
    border: none !important;
    transition: all 0.18s ease !important;
  }
  .stTabs [aria-selected="true"] {
    background: #636366 !important;
    color: #FFFFFF !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.32), 0 0.5px 1px rgba(0, 0, 0, 0.2) !important;
  }
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
    display: none !important;
  }

  /* iOS 原生膠囊 (st.pills / st.segmented_control) 樣式 */
  [data-testid="stButtonGroup"] {
    width: 100% !important;
    max-width: 100% !important;
  }
  [data-testid="stButtonGroup"] button {
    border-radius: 999px !important;
    padding: 5px 12px !important;
    min-height: 34px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    border: none !important;
  }
  button[kind="pills"], button[kind="segmented_control"] {
    background: var(--ios-card) !important;
    color: var(--ios-label-2) !important;
  }
  button[kind="pillsActive"], button[kind="segmented_controlActive"] {
    background: var(--ios-blue) !important;
    color: #FFFFFF !important;
  }

  /* 舊版 Streamlit Radio 備援防擁擠樣式 */
  div[role="radiogroup"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
    max-width: 100% !important;
  }
  div[role="radiogroup"] label {
    white-space: nowrap !important;
  }

  /* iOS Primary & Secondary Buttons */
  .stButton > button[kind="primary"] {
    background: var(--ios-blue) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 14px !important;
    min-height: 48px !important;
    font-size: 0.96rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    box-shadow: none !important;
    transition: opacity 0.12s ease, transform 0.12s ease !important;
  }
  .stButton > button[kind="primary"]:active {
    opacity: 0.78 !important;
    transform: scale(0.985) !important;
  }
  .stButton > button[kind="secondary"] {
    background: var(--ios-card) !important;
    color: var(--ios-label) !important;
    border: none !important;
    border-radius: 12px !important;
    min-height: 38px !important;
    padding: 4px 10px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
  }
  .stButton > button[kind="secondary"]:active {
    background: var(--ios-card-elev) !important;
  }

  /* iOS 輸入欄位 & Expander */
  [data-testid="stDateInput"] input, [data-testid="stTextInput"] input {
    background: var(--ios-card) !important;
    border: none !important;
    border-radius: 11px !important;
    color: #FFFFFF !important;
    font-weight: 500 !important;
  }
  [data-testid="stExpander"] {
    background: var(--ios-card) !important;
    border: none !important;
    border-radius: 14px !important;
    overflow: hidden;
  }

  /* iOS Section Header */
  .ios-sec-hdr {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--ios-label-2);
    text-transform: uppercase;
    letter-spacing: 0.02em;
    padding: 6px 4px 6px;
  }

  /* iOS Inset Grouped 4-Column Metric Strip */
  .ios-kpi-group {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--ios-card);
    border-radius: 14px;
    overflow: hidden;
    margin: 8px 0 12px;
  }
  .ios-kpi-item {
    padding: 10px 6px;
    text-align: center;
    position: relative;
  }
  .ios-kpi-item:not(:last-child)::after {
    content: "";
    position: absolute;
    right: 0;
    top: 18%;
    height: 64%;
    width: 0.5px;
    background: var(--ios-sep);
  }
  .ios-kpi-lbl {
    font-size: 0.68rem;
    color: var(--ios-label-2);
    margin-bottom: 3px;
  }
  .ios-kpi-val {
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--ios-label);
    font-variant-numeric: tabular-nums;
  }
  .c-blue { color: var(--ios-blue) !important; }
  .c-green { color: var(--ios-green) !important; }
  .c-orange { color: var(--ios-orange) !important; }
  .c-pink { color: var(--ios-pink) !important; }
  .c-cyan { color: var(--ios-cyan) !important; }

  /* iOS Inset Grouped Card */
  .ios-card {
    background: var(--ios-card);
    border-radius: 16px;
    overflow: hidden;
    margin-bottom: 14px;
  }
  .ios-card-pad {
    padding: 14px 16px;
  }
  .ios-race-title {
    font-size: 1.12rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ios-label);
    line-height: 1.25;
  }
  .ios-race-sub {
    font-size: 0.80rem;
    color: var(--ios-label-2);
    margin-top: 3px;
  }
  .ios-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 9px;
  }
  .ios-pill {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    background: var(--ios-card-elev);
    color: var(--ios-label);
  }
  .p-blue { background: rgba(10, 132, 255, 0.18); color: #409CFF; }
  .p-green { background: rgba(48, 209, 88, 0.18); color: #30D158; }
  .p-orange { background: rgba(255, 159, 10, 0.18); color: #FFB340; }
  .p-pink { background: rgba(255, 55, 95, 0.18); color: #FF6482; }
  .p-cyan { background: rgba(100, 210, 255, 0.18); color: #64D2FF; }

  /* iOS 策略列表區（細線分隔） */
  .ios-strat-box {
    border-top: 0.5px solid var(--ios-sep);
    padding: 11px 16px;
    background: rgba(255, 255, 255, 0.02);
    font-size: 0.82rem;
    line-height: 1.6;
    color: rgba(235, 235, 245, 0.85);
  }
  .ios-strat-head {
    font-weight: 700;
    color: var(--ios-label);
    margin-bottom: 2px;
  }

  /* Apple Stocks 風格馬匹列表列（Inset Grouped Rows） */
  .ios-runner-row {
    padding: 13px 16px;
    border-top: 0.5px solid var(--ios-sep);
  }
  .ios-runner-row.is-top1 {
    background: rgba(10, 132, 255, 0.07);
  }
  .ios-runner-row.is-top1-jp {
    background: rgba(255, 55, 95, 0.07);
  }
  .ios-r-main {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .ios-r-left {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }
  .ios-num-squircle {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    background: var(--ios-card-elev);
    color: #FFFFFF;
    font-size: 0.88rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    font-variant-numeric: tabular-nums;
  }
  .ios-num-top1 {
    background: var(--ios-blue);
    color: #FFFFFF;
  }
  .ios-num-top1-jp {
    background: var(--ios-pink);
    color: #FFFFFF;
  }
  .ios-h-name {
    font-size: 1.0rem;
    font-weight: 700;
    color: var(--ios-label);
    letter-spacing: -0.015em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .ios-h-sub {
    font-size: 0.76rem;
    color: var(--ios-label-2);
    margin-top: 1px;
  }
  .ios-r-right {
    text-align: right;
    flex-shrink: 0;
  }
  .ios-win-num {
    font-size: 1.15rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    color: var(--ios-label);
    line-height: 1.1;
  }
  .ios-odds-pill {
    display: inline-block;
    margin-top: 3px;
    padding: 2px 7px;
    border-radius: 6px;
    font-size: 0.72rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    background: var(--ios-card-elev);
    color: var(--ios-label-2);
  }
  .ios-odds-ev-hi { background: var(--ios-green); color: #000000; }
  .ios-odds-ev-mid { background: rgba(255, 159, 10, 0.24); color: #FFB340; }

  /* Apple Health 風格細長進度條 */
  .ios-bar-bg {
    width: 100%;
    height: 3.5px;
    border-radius: 999px;
    background: rgba(118, 118, 128, 0.28);
    margin: 9px 0 8px;
    overflow: hidden;
  }
  .ios-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--ios-blue);
  }
  .ios-bar-jp { background: var(--ios-pink); }
  .ios-bar-muted { background: #636366; }

  .ios-mini-metrics {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.75rem;
    color: var(--ios-label-2);
    font-variant-numeric: tabular-nums;
  }
  .ios-mini-metrics b {
    color: var(--ios-label);
    font-weight: 600;
  }

  .ios-shap-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 7px;
  }
  .ios-tag-pro {
    font-size: 0.69rem;
    font-weight: 500;
    color: var(--ios-green);
    background: rgba(48, 209, 88, 0.14);
    padding: 2px 8px;
    border-radius: 6px;
  }
  .ios-tag-con {
    font-size: 0.69rem;
    font-weight: 500;
    color: var(--ios-red);
    background: rgba(255, 69, 58, 0.14);
    padding: 2px 8px;
    border-radius: 6px;
  }

  /* iOS 提示卡片 */
  .ios-notice {
    background: var(--ios-card);
    border-radius: 14px;
    padding: 11px 14px;
    margin-bottom: 10px;
    font-size: 0.81rem;
    line-height: 1.5;
    color: var(--ios-label-2);
  }
  .ios-notice b { color: var(--ios-label); }
  .ios-notice-warn {
    background: rgba(255, 159, 10, 0.14);
    color: #FFD480;
  }
  .ios-notice-ok {
    background: rgba(48, 209, 88, 0.14);
    color: #A5F3BC;
  }

  /* 2D 沙盤 */
  .ios-pace-box {
    position: relative;
    height: 185px;
    background: #141416;
    border: 0.5px solid var(--ios-sep);
    border-radius: 14px;
    margin-top: 6px;
    overflow: hidden;
  }
  .ios-pace-lbl {
    position: absolute;
    font-size: 0.66rem;
    color: var(--ios-label-3);
    font-weight: 600;
  }
  .ios-pace-dot {
    position: absolute;
    transform: translate(-50%, -50%);
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 700;
    white-space: nowrap;
  }
  .ios-footer {
    text-align: center;
    font-size: 0.72rem;
    color: var(--ios-label-3);
    padding: 16px 8px 4px;
  }
  .ios-kv-list {
    background: #141416;
    border-radius: 12px;
    overflow: hidden;
    margin: 8px 0 10px;
  }
  .ios-kv-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 8px 12px;
    font-size: 0.80rem;
    border-top: 0.5px solid var(--ios-sep);
  }
  .ios-kv-row:first-child { border-top: none; }
  .ios-kv-k { color: var(--ios-label-2); flex-shrink: 0; }
  .ios-kv-v { color: var(--ios-label); font-weight: 600; text-align: right; }
  .ios-ext-btn {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(10, 132, 255, 0.18);
    color: #409CFF !important;
    font-size: 0.76rem;
    font-weight: 600;
    text-decoration: none;
    margin-right: 6px;
    margin-top: 6px;
  }
</style>
""",
    unsafe_allow_html=True,
)

WAKU_COLORS = {
    1: ("#FFFFFF", "#000000"),
    2: ("#2C2C2E", "#FFFFFF"),
    3: ("#FF453A", "#FFFFFF"),
    4: ("#0A84FF", "#FFFFFF"),
    5: ("#FFD60A", "#000000"),
    6: ("#30D158", "#000000"),
    7: ("#FF9F0A", "#000000"),
    8: ("#FF375F", "#FFFFFF"),
}

HK_SPECIAL_DATES = {
    "2026-12-09": "騎師賽",
    "2026-12-13": "浪琴國際賽",
}
JP_SPECIAL_DATES = {
    "2026-12-13": "阪神JF",
    "2026-12-20": "朝日盃",
    "2026-12-27": "有馬紀念",
}


def _esc(val) -> str:
    return html.escape(str(val)) if val is not None else ""


def _hk_today() -> date:
    """永遠以香港時間 (UTC+8) 取得今日日期"""
    return datetime.now(timezone(timedelta(hours=8))).date()


def _upcoming_hk_dates(count: int = 3):
    today = _hk_today()
    out = []
    for i in range(0, 18):
        d = today + timedelta(days=i)
        if d.weekday() in (2, 6):
            iso = d.strftime("%Y-%m-%d")
            md = d.strftime("%m/%d")
            sp = HK_SPECIAL_DATES.get(iso)
            lbl = f"{md} {sp}" if sp else f"{md} {'谷草' if d.weekday() == 2 else '沙田'}"
            out.append((d, lbl))
            if len(out) >= count:
                break
    return out


def _upcoming_jp_dates(count: int = 3):
    today = _hk_today()
    out = []
    if today.weekday() == 5:
        out.append((today, f"{today.strftime('%m/%d')} 週六"))
    for i in range(0, 25):
        d = today + timedelta(days=i)
        if d.weekday() == 6:
            iso = d.strftime("%Y-%m-%d")
            md = d.strftime("%m/%d")
            sp = JP_SPECIAL_DATES.get(iso)
            lbl = f"{md} {sp}" if sp else f"{md} 週日"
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


def _ios_pills(label: str, options: list, default_val: str, key: str) -> str:
    """使用原生 st.pills 呈現無圓點、自動整齊換行的 iOS 膠囊選單（相容舊版 Streamlit）"""
    if st.session_state.get(key) not in options:
        st.session_state[key] = default_val
    if hasattr(st, "pills"):
        val = st.pills(label, options, selection_mode="single", label_visibility="collapsed", key=key)
        return val if val in options else default_val
    return st.selectbox(label, options, label_visibility="collapsed", key=key)


def _fmt_odds(val) -> str:
    if val is None:
        return "--"
    try:
        return f"{float(val):.1f}"
    except Exception:
        return "--"


def _render_pace_map_html(pace_map: dict, is_jp: bool = False) -> str:
    if not pace_map or not pace_map.get("points"):
        return ""
    dots = []
    for pt in pace_map["points"]:
        rk = pt.get("rank", 9)
        if rk == 1:
            bg, fg = ("#FF375F", "#FFFFFF") if is_jp else ("#0A84FF", "#FFFFFF")
        elif rk <= 3:
            bg, fg = "#30D158", "#000000"
        elif rk <= 5:
            bg, fg = "#FF9F0A", "#000000"
        else:
            bg, fg = "#3A3A3C", "#EBEBF5"
        label = f"#{pt['horse_no']}"
        if rk <= 3:
            label += f" {str(pt['name'])[:4]}"
        dots.append(
            f"<div class='ios-pace-dot' style='left:{pt['x']}%;top:{pt['y']}%;background:{bg};color:{fg};'>"
            f"{_esc(label)}</div>"
        )
    regime = _esc(pace_map.get("regime", ""))
    return (
        f"<div style='font-size:0.78rem;color:rgba(235,235,245,0.75);margin-bottom:5px;'>{regime}</div>"
        "<div class='ios-pace-box'>"
        "<div class='ios-pace-lbl' style='left:10px;top:7px;'>領放 · 內欄</div>"
        "<div class='ios-pace-lbl' style='right:10px;top:7px;'>後追 · 內欄</div>"
        "<div class='ios-pace-lbl' style='left:10px;bottom:7px;'>領放 · 外疊</div>"
        "<div class='ios-pace-lbl' style='right:10px;bottom:7px;'>後追 · 外疊</div>"
        + "".join(dots)
        + "</div>"
    )


def _render_runner_row(r: dict, max_prob: float, is_jp: bool = False) -> str:
    rk = r.get("rank", 99)
    row_cls = ("is-top1-jp" if is_jp else "is-top1") if rk == 1 else ""
    num_cls = ("ios-num-top1-jp" if is_jp else "ios-num-top1") if rk == 1 else ""
    bar_cls = ("ios-bar-jp" if is_jp else "") if rk <= 3 else "ios-bar-muted"

    num_style = ""
    if is_jp and r.get("waku"):
        bg, fg = WAKU_COLORS.get(int(r["waku"]), ("#2C2C2E", "#FFFFFF"))
        num_style = f"background:{bg};color:{fg};"
        num_cls = ""

    sub_parts = [f"{_esc(r.get('jockey', '--'))}"]
    if is_jp:
        sub_parts.append(f"{r.get('waku', '-')}枠 · {_esc(r.get('sex_age', ''))} · {r.get('weight', '--')}kg")
    else:
        sub_parts.append(f"{r.get('draw', '--')}檔 · {int(round(r.get('weight', 0)))}磅 · 評分 {_esc(r.get('rating', '--'))}")

    wp = float(r.get("win_prob", 0.0))
    wp_pct = wp * 100.0
    pp_pct = float(r.get("place_prob", 0.0)) * 100.0
    bar_w = min(100.0, max(5.0, (wp / max(max_prob, 0.15)) * 100.0))
    live_od = _fmt_odds(r.get("live_odds"))
    fair_od = _fmt_odds(r.get("fair_odds"))
    ev = r.get("ev")

    # Apple Stocks 風格右側賠率/EV 膠囊
    if ev is not None and ev >= 1.06:
        pill_cls, pill_txt = "ios-odds-ev-hi", f"{live_od}倍 · EV {ev:.2f}"
    elif ev is not None and ev >= 0.95:
        pill_cls, pill_txt = "ios-odds-ev-mid", f"{live_od}倍 · EV {ev:.2f}"
    elif r.get("live_odds") is not None:
        pill_cls, pill_txt = "", f"獨贏 {live_od}倍"
    else:
        pill_cls, pill_txt = "", f"合理 {fair_od}倍"

    tags = []
    if r.get("is_overseas"):
        tags.append("<span class='ios-pill p-orange'>🌍海外</span>")
    if r.get("intl_rating"):
        tags.append(f"<span class='ios-pill p-cyan'>國際分 {int(r['intl_rating'])}</span>")
    if r.get("trial"):
        tr = r["trial"]
        t_cls = "p-cyan" if tr.get("score", 0) >= 0.2 else ""
        tags.append(f"<span class='ios-pill {t_cls}'>🏃試閘 {tr.get('pos')}/{tr.get('field_size')}</span>")
    if r.get("smart_money"):
        tags.append("<span class='ios-pill p-orange'>⚡落飛</span>")
    if r.get("strong_jockey_up"):
        tags.append("<span class='ios-pill p-blue'>🔼強配</span>")
    if (r.get("kelly_pct") or 0) > 0:
        tags.append(f"<span class='ios-pill p-green'>凱利 {r['kelly_pct']:.1f}%</span>")

    shap = r.get("shap") or {}
    pros = shap.get("pros") or []
    cons = shap.get("cons") or []
    shap_items = "".join(f"<span class='ios-tag-pro'>+{_esc(p['feature'])}</span>" for p in pros[:3])
    shap_items += "".join(f"<span class='ios-tag-con'>-{_esc(c['feature'])}</span>" for c in cons[:2])
    tags_html = f"<div class='ios-shap-row'>{''.join(tags)}{shap_items}</div>" if (tags or shap_items) else ""

    rk_lbl = {1: "首選", 2: "次選", 3: "三選", 4: "四選"}.get(rk, f"#{rk}")
    win_color = "c-pink" if (rk == 1 and is_jp) else ("c-blue" if rk == 1 else "")

    return (
        f"<div class='ios-runner-row {row_cls}'>"
        f"<div class='ios-r-main'>"
        f"<div class='ios-r-left'>"
        f"<span class='ios-num-squircle {num_cls}' style='{num_style}'>{r.get('horse_no')}</span>"
        f"<div style='min-width:0;'>"
        f"<div class='ios-h-name'>{_esc(r.get('name'))}</div>"
        f"<div class='ios-h-sub'>{rk_lbl} · {' · '.join(sub_parts)}</div>"
        f"</div>"
        f"</div>"
        f"<div class='ios-r-right'>"
        f"<div class='ios-win-num {win_color}'>{wp_pct:.1f}%</div>"
        f"<span class='ios-odds-pill {pill_cls}'>{pill_txt}</span>"
        f"</div>"
        f"</div>"
        f"<div class='ios-bar-bg'><div class='ios-bar-fill {bar_cls}' style='width:{bar_w:.1f}%;'></div></div>"
        f"<div class='ios-mini-metrics'>"
        f"<span>入位率 <b>{pp_pct:.0f}%</b></span>"
        f"<span>合理 <b>{fair_od}倍</b></span>"
        f"<span>即時 <b>{live_od}倍</b></span>"
        f"<span>EV <b>{f'{ev:.2f}' if ev is not None else '--'}</b></span>"
        f"</div>"
        f"{tags_html}"
        f"</div>"
    )


def _render_race_card(rc: dict, is_jp: bool = False):
    pills = []
    if rc.get("is_g1"):
        pills.append("<span class='ios-pill p-orange'>G1 一級賽</span>")
    if rc.get("is_dirt"):
        pills.append("<span class='ios-pill p-orange'>泥地</span>")

    going_txt = rc.get("going") or "待公佈"
    going_bkt = rc.get("going_bucket") or "GOOD"
    if going_txt == "待公佈":
        pills.append("<span class='ios-pill'>場地待公佈</span>")
    elif going_bkt == "YIELD":
        pills.append(f"<span class='ios-pill p-cyan'>🌧 {_esc(going_txt)}</span>")
    elif going_bkt == "FAST":
        pills.append(f"<span class='ios-pill p-orange'>☀ {_esc(going_txt)}</span>")
    else:
        pills.append(f"<span class='ios-pill p-green'>🌿 {_esc(going_txt)}</span>")

    if rc.get("benter_active"):
        pills.append(f"<span class='ios-pill p-blue'>市場融合 {int(round(rc.get('market_weight', 0)*100))}%</span>")
    else:
        pills.append("<span class='ios-pill'>純AI實力</span>")

    if rc.get("bias_applied"):
        pills.append("<span class='ios-pill p-orange'>已套用偏差</span>")
    if is_jp and rc.get("source_tag"):
        pills.append(f"<span class='ios-pill p-pink'>{_esc(rc['source_tag'])}</span>")

    lr = rc.get("live_result")
    res_html = ""
    if lr:
        hit_tags = []
        if lr.get("hit_win"):
            hit_tags.append("命中獨贏")
        elif lr.get("hit_top3_win"):
            hit_tags.append("前3涵蓋頭馬")
        if lr.get("hit_quinella"):
            hit_tags.append("命中連贏膽拖")
        hit_str = " · ".join(hit_tags) if hit_tags else f"頭馬 AI 排 #{lr.get('winner_ai_rank', '--')}"
        w_odds = f" ({lr['winner_odds']}倍)" if lr.get("winner_odds") else ""
        res_html = (
            f"<div class='ios-notice ios-notice-ok' style='margin:0 16px 12px;'>"
            f"<b>官方賽果</b>：🥇({lr['winner_no']}){_esc(lr['winner_name'])}{w_odds} · "
            f"🥈{_esc(lr.get('second_str',''))} · 🥉{_esc(lr.get('third_str',''))}<br>"
            f"<b>戰績</b>：{_esc(hit_str)}</div>"
        )

    strat = rc.get("strategy") or {}
    exotic = rc.get("exotic_ev") or {}
    qin_list = exotic.get("qin") or []
    qpl_list = exotic.get("qpl") or []
    ex_html = ""
    if qin_list or qpl_list:
        ex_pills = [
            f"<span class='ios-pill p-orange'>連贏 {item['pair']} · {item['odds']}倍 (EV {item['ev']:.2f})</span>"
            for item in qin_list[:3]
        ] + [
            f"<span class='ios-pill p-green'>位置Q {item['pair']} · {item['odds']}倍 (EV {item['ev']:.2f})</span>"
            for item in qpl_list[:3]
        ]
        ex_html = (
            "<div class='ios-strat-box'>"
            "<div class='ios-strat-head'>高期望值連贏 / 位置Q</div>"
            f"<div class='ios-pills' style='margin-top:5px;'>{''.join(ex_pills)}</div></div>"
        )

    runners = rc.get("runners") or []
    max_prob = max((float(r.get("win_prob", 0.0)) for r in runners), default=0.25)
    rows_html = "".join(_render_runner_row(r, max_prob=max_prob, is_jp=is_jp) for r in runners[:4])

    st.markdown(
        f"<div class='ios-card'>"
        f"<div class='ios-card-pad'>"
        f"<div class='ios-race-title'>{_esc(rc.get('title'))}</div>"
        f"<div class='ios-race-sub'>{_esc(rc.get('surface_label'))} · {rc.get('distance')}米 · {_esc(rc.get('class_label'))}</div>"
        f"<div class='ios-pills'>{''.join(pills)}</div>"
        f"</div>"
        f"{res_html}"
        f"<div class='ios-strat-box'>"
        f"<div class='ios-strat-head'>{_esc(strat.get('verdict', ''))}</div>"
        f"<div>連贏膽拖：{_esc(strat.get('quinella', '--'))}</div>"
        f"<div>四連環：{_esc(strat.get('tierce', '--'))}</div>"
        f"<div style='color:#30D158;'>{_esc(strat.get('kelly_pick', '--'))}</div>"
        f"</div>"
        f"{ex_html}"
        f"{rows_html}"
        f"</div>",
        unsafe_allow_html=True,
    )

    with st.expander(f"完整出馬表（{len(runners)} 匹）與 2D 步速沙盤", expanded=False):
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

    _render_dual_radar_expander(rc, runners, is_jp=is_jp)
    _render_horse_detail_expander(rc, runners, is_jp=is_jp)


def _build_ios_dual_radar_svg(r_a: dict, r_b: dict) -> str:
    rad_a = r_a.get("radar") or {"labels": ["速度", "末腳", "騎練", "檔位", "適性", "近況"], "values": [60] * 6}
    rad_b = r_b.get("radar") or {"labels": rad_a["labels"], "values": [60] * 6}
    labels = rad_a["labels"]
    cx, cy, rad = 130.0, 118.0, 76.0

    def _pt(idx, frac):
        ang = (-math.pi / 2.0) + (idx * 2.0 * math.pi / 6.0)
        return cx + rad * frac * math.cos(ang), cy + rad * frac * math.sin(ang)

    rings = []
    for f in (0.33, 0.66, 1.0):
        pts = " ".join(f"{_pt(i, f)[0]:.1f},{_pt(i, f)[1]:.1f}" for i in range(6))
        rings.append(f"<polygon points='{pts}' fill='none' stroke='rgba(235,235,245,0.16)' stroke-width='1'/>")

    axes = []
    for i in range(6):
        x, y = _pt(i, 1.0)
        lx, ly = _pt(i, 1.25)
        axes.append(
            f"<line x1='{cx:.1f}' y1='{cy:.1f}' x2='{x:.1f}' y2='{y:.1f}' stroke='rgba(235,235,245,0.14)' stroke-width='1'/>"
            f"<text x='{lx:.1f}' y='{ly+4:.1f}' text-anchor='middle' fill='rgba(235,235,245,0.82)' font-size='11' font-weight='600'>{_esc(labels[i])}</text>"
        )

    pts_a = " ".join(f"{_pt(i, v / 100.0)[0]:.1f},{_pt(i, v / 100.0)[1]:.1f}" for i, v in enumerate(rad_a["values"]))
    pts_b = " ".join(f"{_pt(i, v / 100.0)[0]:.1f},{_pt(i, v / 100.0)[1]:.1f}" for i, v in enumerate(rad_b["values"]))
    return (
        "<svg viewBox='0 0 260 236' style='width:100%;max-width:255px;height:auto;display:block;margin:0 auto;'>"
        + "".join(rings)
        + "".join(axes)
        + f"<polygon points='{pts_b}' fill='rgba(255,159,10,0.22)' stroke='#FF9F0A' stroke-width='2'/>"
        + f"<polygon points='{pts_a}' fill='rgba(10,132,255,0.26)' stroke='#0A84FF' stroke-width='2.2'/>"
        + "</svg>"
    )


def _render_dual_radar_expander(rc: dict, runners: list, is_jp: bool = False):
    if len(runners) < 2:
        return
    mode = "jp" if is_jp else "hk"
    rk_key = f"{mode}_{rc.get('date','')}_{rc.get('race_no', 0)}"
    with st.expander("⚔️ 雙馬 PK 六維雷達對比", expanded=False):
        opts = [f"#{r.get('rank')} ({r.get('horse_no')}) {r.get('name')} · {r.get('win_prob',0)*100:.1f}%" for r in runners]
        c1, c2 = st.columns(2)
        with c1:
            sel_a = st.selectbox("藍方馬 A", opts, index=0, key=f"rpk_a_{rk_key}")
        with c2:
            sel_b = st.selectbox("橙方馬 B", opts, index=min(1, len(opts) - 1), key=f"rpk_b_{rk_key}")

        r_a = runners[opts.index(sel_a)]
        r_b = runners[opts.index(sel_b)]
        if not r_a.get("radar") or not r_b.get("radar"):
            st.markdown(
                "<div class='ios-notice ios-notice-warn'>💡 目前畫面為升級前的快取結果，請點上方 <b>「開始預測」</b> 重新運算一次，即可顯示最新六維雷達與試閘數據！</div>",
                unsafe_allow_html=True,
            )
            return
        rad_a = r_a["radar"]
        rad_b = r_b["radar"]

        st.markdown(_build_ios_dual_radar_svg(r_a, r_b), unsafe_allow_html=True)

        a_wins, b_wins = 0, 0
        dim_rows = []
        for lbl, va, vb in zip(rad_a["labels"], rad_a["values"], rad_b["values"]):
            if va > vb + 2:
                a_wins += 1
            elif vb > va + 2:
                b_wins += 1
            ca = "c-blue" if va >= vb else ""
            cb = "c-orange" if vb >= va else ""
            dim_rows.append(
                f"<div class='ios-kv-row'>"
                f"<span class='ios-kv-v {ca}' style='width:36px;text-align:left;'>{va}</span>"
                f"<span class='ios-kv-k' style='flex:1;text-align:center;'>{_esc(lbl)}</span>"
                f"<span class='ios-kv-v {cb}' style='width:36px;text-align:right;'>{vb}</span>"
                f"</div>"
            )

        wp_a, wp_b = r_a.get("win_prob", 0) * 100.0, r_b.get("win_prob", 0) * 100.0
        if wp_a >= wp_b + 4.0:
            v_txt = f"<b>({r_a['horse_no']}){_esc(r_a['name'])}</b> 勝率領先（{wp_a:.1f}% vs {wp_b:.1f}%），較適合做<b>單膽</b>；<b>({r_b['horse_no']}){_esc(r_b['name'])}</b> 作主要拖腳。"
        elif wp_b >= wp_a + 4.0:
            v_txt = f"<b>({r_b['horse_no']}){_esc(r_b['name'])}</b> 勝率佔優（{wp_b:.1f}% vs {wp_a:.1f}%），較適合做<b>單膽</b>；<b>({r_a['horse_no']}){_esc(r_a['name'])}</b> 作主要拖腳。"
        else:
            v_txt = f"兩匹實力極接近（{wp_a:.1f}% vs {wp_b:.1f}%），建議<b>雙膽互串連贏／位置Q</b>！"

        st.markdown(
            f"<div class='ios-kv-list'>"
            f"<div class='ios-kv-row'><span class='ios-kv-v c-blue'>● ({r_a['horse_no']}){_esc(r_a['name'])}</span>"
            f"<span class='ios-kv-v c-orange'>● ({r_b['horse_no']}){_esc(r_b['name'])}</span></div>"
            + "".join(dim_rows)
            + "</div>"
            + f"<div class='ios-notice'>{v_txt}（六維 {a_wins} 勝 vs {b_wins} 勝）</div>",
            unsafe_allow_html=True,
        )


def _render_horse_detail_expander(rc: dict, runners: list, is_jp: bool = False):
    if not runners:
        return
    mode = "jp" if is_jp else "hk"
    race_key = f"{mode}_{rc.get('date','')}_{rc.get('race_no', 0)}"
    with st.expander("🔍 馬匹深度檔案（血統、適性與海外往績）", expanded=False):
        opts = []
        opt_map = {}
        for r in runners:
            ov_tag = " 🌍海外" if r.get("is_overseas") else ""
            lbl = f"#{r.get('rank')} ({r.get('horse_no')}) {r.get('name')}{ov_tag} · {r.get('win_prob',0)*100:.1f}%"
            opts.append(lbl)
            opt_map[lbl] = r

        picked_lbl = st.selectbox(
            "選擇馬匹",
            opts,
            key=f"hdet_sel_{race_key}",
            label_visibility="collapsed",
        )
        r = opt_map[picked_lbl]
        car = r.get("career") or {}
        suit = r.get("suitability") or {}

        bw_txt = f"{int(r['body_weight'])}磅" if r.get("body_weight") else "--"
        rest_txt = f"{int(r['rest_days'])}天" if r.get("rest_days") is not None else "--"

        kv_items = [
            ("騎師 / 練馬師", f"{r.get('jockey','--')} / {r.get('trainer') or '--'}"),
            (
                "枠番 / 性齢 / 負磅" if is_jp else "檔位 / 實磅 / 體重",
                f"{r.get('waku','-')}枠 · {r.get('sex_age','--')} · {r.get('weight','--')}kg"
                if is_jp
                else f"{r.get('draw','-')}檔 · {int(round(r.get('weight',0)))}磅 · {bw_txt}",
            ),
        ]
        if r.get("intl_rating"):
            kv_items.append(("🌐 國際評分", f"{int(r['intl_rating'])} 分"))
        if r.get("trial"):
            tr = r["trial"]
            kv_items.append(("🏃 近期試閘（已並入分析）", f"{tr.get('label','')}（評分 {tr.get('score',0):+.2f}）"))
            if tr.get("comment"):
                kv_items.append(("📝 試閘走勢評述", tr["comment"]))
        if not is_jp:
            kv_items.append(("配備 / 近6績", f"{r.get('gear') or '無'} / {r.get('form6') or '--'}"))
            kv_items.append(("休賽天數 / 最佳時間", f"{rest_txt} / {r.get('best_time') or '--'}"))
            kv_items.append((
                "同場 / 同程 / 同濕入位",
                f"場 {suit.get('track_top3',0)}/{suit.get('track_runs',0)} · 程 {suit.get('dist_top3',0)}/{suit.get('dist_runs',0)} · 濕 {suit.get('going_top3',0)}/{suit.get('going_runs',0)}",
            ))
        else:
            if r.get("name_jp") and r.get("name_jp") != r.get("name"):
                kv_items.append(("日文原名", r["name_jp"]))
            kv_items.append(("近仗末腳 3F", f"{r.get('agari_z', 0):+.2f}"))
        kv_items.append((
            "資料庫紀錄",
            f"{car.get('runs',0)} 戰 {car.get('wins',0)} 冠 {car.get('top3',0)} 入位"
            if car.get("runs")
            else ("海外遠征馬（點擊下方載入海外往績）" if r.get("is_overseas") else "初出或新馬"),
        ))

        kv_html = "".join(
            f"<div class='ios-kv-row'><span class='ios-kv-k'>{_esc(k)}</span><span class='ios-kv-v'>{_esc(v)}</span></div>"
            for k, v in kv_items
        )
        st.markdown(f"<div class='ios-kv-list'>{kv_html}</div>", unsafe_allow_html=True)

        cache_dict = st.session_state.setdefault("horse_detail_cache", {})
        c_key = f"{mode}:{r.get('horse_id') or r.get('name')}"
        if st.button("🌐 載入官方血統與海外／近期往績", key=f"btn_hdet_{race_key}_{r.get('horse_no')}", use_container_width=True):
            with st.spinner("正在同步馬會 / JRA 官方檔案與海外往績..."):
                cache_dict[c_key] = api_get_horse_detail(
                    mode,
                    r.get("horse_id") or "",
                    name=(r.get("name_jp") or r.get("name") or "") if is_jp else (r.get("name") or ""),
                    is_overseas=bool(r.get("is_overseas")),
                )

        det = cache_dict.get(c_key)
        if det:
            if det.get("note"):
                st.markdown(f"<div class='ios-notice ios-notice-warn'>🌐 {_esc(det['note'])}</div>", unsafe_allow_html=True)

            prof = det.get("profile") or {}
            if prof:
                p_html = "".join(
                    f"<div class='ios-kv-row'><span class='ios-kv-k'>{_esc(k)}</span><span class='ios-kv-v'>{_esc(v)}</span></div>"
                    for k, v in prof.items()
                )
                st.markdown(f"<div class='ios-sec-hdr'>官方血統與背景</div><div class='ios-kv-list'>{p_html}</div>", unsafe_allow_html=True)

            def _show_runs_df(runs_list, title_txt):
                if not runs_list:
                    return
                st.markdown(f"<div class='ios-sec-hdr'>{title_txt}</div>", unsafe_allow_html=True)
                df_r = pd.DataFrame([
                    {
                        "日期": x.get("date", ""),
                        "場地": x.get("venue", ""),
                        "賽事": x.get("race_name", ""),
                        "途程": x.get("dist", ""),
                        "名次": x.get("pos", ""),
                        "騎師": x.get("jockey", ""),
                        "賠率": x.get("odds", ""),
                    }
                    for x in runs_list
                ])
                st.dataframe(df_r, hide_index=True, use_container_width=True)

            _show_runs_df(det.get("overseas_runs"), "🌍 海外遠征大賽官方往績")
            _show_runs_df(det.get("recent_runs"), "🏆 日本重賞戰績" if is_jp else "🇭🇰 香港近 10 仗戰績")

            if is_jp and not det.get("recent_runs") and r.get("past5"):
                p5_rows = [
                    {
                        "date": p.get("date", ""),
                        "venue": p.get("venue", "JRA/海外"),
                        "race_name": p.get("race_name", ""),
                        "dist": f"{p.get('dist')}m" if p.get("dist") else "",
                        "pos": str(p.get("pos", "")),
                        "jockey": p.get("jockey", ""),
                        "odds": f"{p.get('odds')}倍" if p.get("odds") else "",
                    }
                    for p in r["past5"]
                ]
                _show_runs_df(p5_rows, "🏇 近 5 仗即時馬柱")

            links = det.get("official_links") or []
            if links:
                l_html = "".join(
                    f"<a class='ios-ext-btn' href='{_esc(l['url'])}' target='_blank' rel='noopener'>{_esc(l['label'])}</a>"
                    for l in links
                )
                st.markdown(f"<div style='margin-top:4px;'>{l_html}</div>", unsafe_allow_html=True)


# ===== iOS Large Title Navigation Header =====
st.markdown(
    """
<div class="ios-nav">
  <div>
    <div class="ios-large-title">TurfQuant</div>
    <div class="ios-nav-sub">港日賽馬 AI 量化決策</div>
  </div>
  <div class="ios-live-chip"><span class="ios-live-dot"></span>AI 就緒</div>
</div>
""",
    unsafe_allow_html=True,
)

tab_hk, tab_jp, tab_rec, tab_bt, tab_stat = st.tabs(["香港", "日本", "推薦", "回測", "模型"])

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

    c_date, c_mode = st.columns([1.0, 2.0])
    with c_date:
        hk_date_obj = st.date_input("賽事日期", key="hk_date_pick", label_visibility="collapsed")
        hk_date_str = hk_date_obj.strftime("%Y/%m/%d")
    with c_mode:
        hk_mode_opts = ["AI主導 15%", "純AI 0%", "市場平衡 35%"]
        hk_mode_lbl = _ios_pills("策略模式", hk_mode_opts, "AI主導 15%", "hk_mode_pill")
        hk_mw_pct = {"AI主導 15%": 15, "純AI 0%": 0, "市場平衡 35%": 35}[hk_mode_lbl]

    with st.expander("進階選項", expanded=False):
        a1, a2 = st.columns(2)
        with a1:
            hk_apply_bias = st.toggle("套用今日跑道偏差", value=True, key="hk_bias")
        with a2:
            hk_ignore_jockey = st.toggle("忽視騎練（純馬匹）", value=False, key="hk_ig")
        hk_custom_mw = st.slider("自訂市場融合權重 (%)", 0, 55, hk_mw_pct, 5, key="hk_mw_custom")
        if hk_custom_mw != hk_mw_pct:
            hk_mw_pct = hk_custom_mw

    if st.button("開始香港預測", type="primary", use_container_width=True, key="btn_hk"):
        with st.spinner(f"正在連線馬會取得 {hk_date_str} 排位、場地狀況與即時賠率..."):
            try:
                res = api_predict_hk(
                    hk_date_str,
                    ignore_jockey=hk_ignore_jockey,
                    market_weight=hk_mw_pct / 100.0,
                    apply_bias=hk_apply_bias,
                )
                st.session_state["hk_result"] = res
                st.session_state["hk_updated_at"] = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M")
                if res.get("ok") and res.get("races"):
                    unrun_idx = next((i for i, r in enumerate(res["races"]) if not r.get("live_result")), 0)
                    r0 = res["races"][unrun_idx]
                    ico = "★" if r0.get("is_g1") else ""
                    st.session_state["hk_race_pill"] = f"R{r0['race_no']}{ico}"
            except Exception as e:
                st.session_state["hk_result"] = {"ok": False, "error": f"系統執行錯誤：{e}", "races": []}

    hk_res = st.session_state.get("hk_result")
    if hk_res:
        if not hk_res.get("ok"):
            st.error(hk_res.get("error") or "無法取得排位表")
        else:
            races = hk_res["races"]
            venue_cn = "沙田" if hk_res.get("venue") == "ST" else "跑馬地"
            benter_cnt = sum(1 for r in races if r.get("benter_active"))
            sc = hk_res.get("scorecard") or {}

            st.markdown(
                f"<div class='ios-kpi-group'>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>賽場</div><div class='ios-kpi-val'>{venue_cn} {len(races)}場</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>即時賠率</div><div class='ios-kpi-val {'c-green' if benter_cnt else ''}'>{benter_cnt}/{len(races)}</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>獨贏/完賽</div><div class='ios-kpi-val c-blue'>{sc.get('win_hits',0)}/{sc.get('completed',0)}</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>更新</div><div class='ios-kpi-val'>{st.session_state.get('hk_updated_at', '--')}</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if hk_mw_pct > 0 and benter_cnt == 0:
                st.markdown(
                    "<div class='ios-notice ios-notice-warn'><b>尚未取得即時賠率（目前為純 AI 預測）</b><br>"
                    "可能是該賽日尚未開盤（馬會通常賽前一天中午開盤），或雲端 IP 受限。</div>",
                    unsafe_allow_html=True,
                )

            tb = hk_res.get("track_bias") or {}
            if tb.get("active") and tb.get("summary"):
                st.markdown(f"<div class='ios-notice ios-notice-warn'><b>今日跑道偏差</b>：{_esc(tb['summary'])}</div>", unsafe_allow_html=True)

            parlays = hk_res.get("parlays") or []
            if parlays:
                with st.expander("過關組合推薦（2串1 / 3串1）", expanded=False):
                    p_lines = "".join(
                        f"<div style='margin-bottom:6px;'><b>{_esc(p['type'])}</b>：{_esc(p['legs'])}<br>"
                        f"<span style='font-size:0.74rem;color:rgba(235,235,245,0.6);'>{_esc(p['note'])}</span></div>"
                        for p in parlays
                    )
                    st.markdown(f"<div class='ios-notice' style='margin:0;'>{p_lines}</div>", unsafe_allow_html=True)

            pill_labels = []
            pill_map = {}
            for r in races:
                ico = "★" if r.get("is_g1") else ""
                lbl = f"R{r['race_no']}{ico}"
                pill_labels.append(lbl)
                pill_map[lbl] = r
            pill_labels.append("全部")

            st.markdown("<div class='ios-sec-hdr'>選擇場次</div>", unsafe_allow_html=True)
            picked_pill = _ios_pills("選擇場次", pill_labels, pill_labels[0], "hk_race_pill")

            if picked_pill == "全部":
                for rc in races:
                    _render_race_card(rc, is_jp=False)
            else:
                _render_race_card(pill_map[picked_pill], is_jp=False)
    else:
        st.markdown(
            "<div class='ios-notice'>選擇上方賽馬日後，點擊 <b>開始香港預測</b> 即可取得 31 維三模型勝率、場地狀況與即時 EV 價值馬。</div>",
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

    j1, j2 = st.columns([1.0, 2.0])
    with j1:
        jp_date_obj = st.date_input("JRA 賽事日期", key="jp_date_pick", label_visibility="collapsed")
        jp_date_str = jp_date_obj.strftime("%Y/%m/%d")
    with j2:
        jp_mode_opts = ["AI主導 15%", "純AI 0%", "市場平衡 35%"]
        jp_mode_lbl = _ios_pills("JRA策略模式", jp_mode_opts, "AI主導 15%", "jp_mode_pill")
        jp_mw_pct = {"AI主導 15%": 15, "純AI 0%": 0, "市場平衡 35%": 35}[jp_mode_lbl]

    with st.expander("進階選項（Race ID / 騎練）", expanded=False):
        jp_race_id = st.text_input("指定 netkeiba 12碼 Race ID（選填）", value="", placeholder="例如 202609050411", key="jp_rid")
        jp_ignore_jockey = st.toggle("忽視騎練權重", value=False, key="jp_ig")

    if st.button("開始日本重賞預測", type="primary", use_container_width=True, key="btn_jp"):
        with st.spinner("正在連線 netkeiba / Yahoo 競馬 / 馬會繁中資料..."):
            try:
                res = api_predict_jp(
                    jp_date_str,
                    race_id_raw=jp_race_id.strip(),
                    ignore_jockey=jp_ignore_jockey,
                    market_weight=jp_mw_pct / 100.0,
                )
                st.session_state["jp_result"] = res
                st.session_state["jp_updated_at"] = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M")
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
                f"<div class='ios-kpi-group'>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>JRA 重賞</div><div class='ios-kpi-val c-pink'>{len(jp_races)} 場</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>賠率融合</div><div class='ios-kpi-val {'c-green' if jp_benter_cnt else ''}'>{jp_benter_cnt}/{len(jp_races)}</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>市場權重</div><div class='ios-kpi-val'>{jp_mw_pct}%</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>更新</div><div class='ios-kpi-val'>{st.session_state.get('jp_updated_at', '--')}</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if jp_mw_pct > 0 and jp_benter_cnt == 0:
                st.markdown(
                    "<div class='ios-notice ios-notice-warn'><b>尚未取得 JRA 即時賠率（目前為純 AI 預測）</b><br>"
                    "JRA 通常於週五晚間／週六早上開盤。</div>",
                    unsafe_allow_html=True,
                )
            for rc in jp_races:
                _render_race_card(rc, is_jp=True)
    else:
        st.markdown(
            "<div class='ios-notice'>選擇週末重賞日期後，點擊 <b>開始日本重賞預測</b> 即可同步繁中馬名、海外評分與馬場狀況。</div>",
            unsafe_allow_html=True,
        )

# ==================== TAB 2B: 多風格投注推薦 ====================
with tab_rec:
    rec_src = _ios_pills("推薦來源", ["香港推薦", "日本推薦"], "香港推薦", "rec_src_pill")
    rec_style = _ios_pills(
        "推薦風格",
        ["⚖️ 黃金平衡", "🎯 位置Q專區", "🛡️ 市場共識", "💎 高EV狙擊", "🔥 複式膽拖", "全部"],
        "⚖️ 黃金平衡",
        "rec_style_pill",
    )

    is_rec_jp = (rec_src == "日本推薦")
    rec_data = st.session_state.get("jp_result" if is_rec_jp else "hk_result")

    if not rec_data or not rec_data.get("ok") or not rec_data.get("races"):
        st.markdown(
            f"<div class='ios-notice'>尚未載入<b>{'日本' if is_rec_jp else '香港'}</b>賽事資料，點擊下方按鈕即可自動生成多風格推薦與位置Q矩陣。</div>",
            unsafe_allow_html=True,
        )
        if st.button(f"立即同步{'日本' if is_rec_jp else '香港'}投注推薦", type="primary", use_container_width=True, key="btn_rec_sync"):
            with st.spinner("正在計算多風格投注組合與位置Q矩陣..."):
                try:
                    if is_rec_jp:
                        d_s = st.session_state.get("jp_date_pick", _default_jp_race_date()).strftime("%Y/%m/%d")
                        r_new = api_predict_jp(d_s, market_weight=0.15)
                        st.session_state["jp_result"] = r_new
                        st.session_state["jp_updated_at"] = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M")
                    else:
                        d_s = st.session_state.get("hk_date_pick", _default_hk_race_date()).strftime("%Y/%m/%d")
                        r_new = api_predict_hk(d_s, market_weight=0.15, apply_bias=True)
                        st.session_state["hk_result"] = r_new
                        st.session_state["hk_updated_at"] = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M")
                    st.rerun()
                except Exception as e:
                    st.error(f"同步失敗：{e}")
    else:
        races = rec_data["races"]
        bh = rec_data.get("bet_highlights") or {}

        # 全日精華卡片（黃金平衡 Top 3 + 位置Q 2串1）
        bal_top = bh.get("balanced_singles") or []
        qpl_p = bh.get("qpl_parlay")
        if bal_top or qpl_p:
            hi_rows = []
            for x in bal_top[:3]:
                od_s = f"{x['odds']}倍" if x.get("odds") else f"合理{x.get('fair_odds','--')}倍"
                ev_s = f" · EV {x['ev']}" if x.get("ev") is not None else ""
                hi_rows.append(
                    f"<div class='ios-kv-row'>"
                    f"<span class='ios-kv-k'><b>{_esc(x['race_lbl'])} ({x['horse_no']}){_esc(x['name'])}</b></span>"
                    f"<span class='ios-kv-v c-green'>{x['win_prob']}% · {od_s}{ev_s}</span></div>"
                )
            if qpl_p:
                est_s = f" · 約{qpl_p['est_odds']}倍" if qpl_p.get("est_odds") else ""
                hi_rows.append(
                    f"<div class='ios-kv-row'>"
                    f"<span class='ios-kv-k'>🔗 <b>位置Q 2串1</b></span>"
                    f"<span class='ios-kv-v c-blue'>{_esc(qpl_p['legs'])} ({qpl_p['joint_prob']}%{est_s})</span></div>"
                )
            st.markdown(
                "<div class='ios-sec-hdr'>全日精華推薦</div>"
                f"<div class='ios-kv-list'>{''.join(hi_rows)}</div>",
                unsafe_allow_html=True,
            )

        rec_pills = [f"R{r['race_no']}{'★' if r.get('is_g1') else ''}" for r in races] + ["全部"]
        rec_pmap = {f"R{r['race_no']}{'★' if r.get('is_g1') else ''}": r for r in races}
        st.markdown("<div class='ios-sec-hdr'>選擇場次</div>", unsafe_allow_html=True)
        picked_rp = _ios_pills("推薦場次", rec_pills, rec_pills[0], f"rec_rp_{'jp' if is_rec_jp else 'hk'}")
        target_rs = races if picked_rp == "全部" else [rec_pmap[picked_rp]]

        def _ios_pair_rows(items, empty_txt="本場暫無達標組合"):
            if not items:
                return f"<div style='font-size:0.78rem;color:var(--ios-label-3);padding:4px 0;'>{empty_txt}</div>"
            out = []
            for x in items:
                od_s = f"{x['odds']:.1f}倍" if x.get("odds") is not None else f"合理{x.get('fair_odds','--')}倍"
                ev_val = x.get("ev")
                ev_cls = "c-green" if (ev_val is not None and ev_val >= 1.08) else ("c-orange" if (ev_val is not None and ev_val >= 0.95) else "")
                ev_s = f" · EV {ev_val:.2f}" if ev_val is not None else ""
                out.append(
                    f"<div class='ios-kv-row'>"
                    f"<span class='ios-kv-k'><span class='ios-pill p-blue' style='margin-right:5px;'>{_esc(x['pair'])}</span>{_esc(x['label'])}</span>"
                    f"<span class='ios-kv-v {ev_cls}'>{x['prob']}% · {od_s}{ev_s}</span></div>"
                )
            return f"<div class='ios-kv-list' style='margin:6px 0 8px;'>{''.join(out)}</div>"

        def _ios_single_rows(items, empty_txt="本場暫無達標單馬"):
            if not items:
                return f"<div style='font-size:0.78rem;color:var(--ios-label-3);padding:4px 0;'>{empty_txt}</div>"
            out = []
            for x in items:
                od_s = f"{x['odds']:.1f}倍" if x.get("odds") is not None else f"合理{x.get('fair_odds','--')}倍"
                ev_val = x.get("ev")
                ev_s = f" · EV {ev_val:.2f}" if ev_val is not None else ""
                out.append(
                    f"<div class='ios-kv-row'>"
                    f"<span class='ios-kv-k'><b>({x['horse_no']}){_esc(x['name'])}</b><br>"
                    f"<span style='font-size:0.70rem;color:var(--ios-label-3);'>{_esc(x.get('reason',''))}</span></span>"
                    f"<span class='ios-kv-v c-green'>{od_s}{ev_s}</span></div>"
                )
            return f"<div class='ios-kv-list' style='margin:6px 0 8px;'>{''.join(out)}</div>"

        show_all_st = (rec_style == "全部")
        for rc in target_rs:
            rec = rc.get("recommendations") or {}
            bal = rec.get("balanced") or {}
            mkt = rec.get("market_consensus") or {}
            hev = rec.get("high_ev") or {}
            qm = rec.get("qpl_matrix") or {}
            ml = rec.get("multi_leg") or {}

            blocks = []
            if show_all_st or rec_style == "⚖️ 黃金平衡":
                blocks.append(
                    "<div class='ios-strat-box'>"
                    "<div class='ios-strat-head c-orange'>⚖️ EV × 勝率黃金平衡（最推薦）</div>"
                    "<div style='font-size:0.74rem;color:var(--ios-label-2);margin-bottom:4px;'>兼顧高命中率與正期望值，剔除過熱大熱與超低命中大冷門</div>"
                    + _ios_single_rows(bal.get("singles"))
                    + "<div style='font-size:0.74rem;font-weight:700;color:#FFB340;margin-top:4px;'>平衡連贏 (QIN)</div>"
                    + _ios_pair_rows(bal.get("qin"))
                    + "<div style='font-size:0.74rem;font-weight:700;color:#30D158;margin-top:4px;'>平衡位置Q (QPL)</div>"
                    + _ios_pair_rows(bal.get("qpl"))
                    + "</div>"
                )

            if show_all_st or rec_style == "🎯 位置Q專區":
                blocks.append(
                    "<div class='ios-strat-box'>"
                    "<div class='ios-strat-head c-green'>🎯 位置Q (QPL) 四大打法矩陣</div>"
                    "<div style='font-size:0.74rem;font-weight:700;color:#409CFF;margin-top:6px;'>🔒 1. 保本鐵膽位置Q（最高雙雙入圍率）</div>"
                    + _ios_pair_rows(qm.get("safe"))
                    + "<div style='font-size:0.74rem;font-weight:700;color:#30D158;margin-top:6px;'>⚖️ 2. 黃金平衡位置Q（命中率×賠率最優）</div>"
                    + _ios_pair_rows(qm.get("balanced"))
                    + "<div style='font-size:0.74rem;font-weight:700;color:#FFB340;margin-top:6px;'>💥 3. 刀仔鋸大樹（AI穩膽 × 中冷伏兵）</div>"
                    + _ios_pair_rows(qm.get("upset_anchor"), "本場格局偏熱，無顯著冷配熱組合")
                    + "<div style='font-size:0.74rem;font-weight:700;color:#FF6482;margin-top:6px;'>🌪️ 4. 雙冷門高倍位置Q（小注博高倍）</div>"
                    + _ios_pair_rows(qm.get("double_longshot"), "本場暫無達標雙冷門正值組合")
                    + "</div>"
                )

            if show_all_st or rec_style == "🛡️ 市場共識":
                blocks.append(
                    "<div class='ios-strat-box'>"
                    "<div class='ios-strat-head c-blue'>🛡️ 市場共識穩健組合（高命中防守）</div>"
                    "<div style='font-size:0.74rem;color:var(--ios-label-2);margin-bottom:4px;'>AI 與大眾資金高度一致，適合穩健收息與過關做膽</div>"
                    + _ios_single_rows(mkt.get("singles"))
                    + "<div style='font-size:0.74rem;font-weight:700;color:#409CFF;margin-top:4px;'>高命中連贏 (QIN)</div>"
                    + _ios_pair_rows(mkt.get("qin"))
                    + "<div style='font-size:0.74rem;font-weight:700;color:#30D158;margin-top:4px;'>高命中位置Q (QPL)</div>"
                    + _ios_pair_rows(mkt.get("qpl"))
                    + "</div>"
                )

            if show_all_st or rec_style == "💎 高EV狙擊":
                blocks.append(
                    "<div class='ios-strat-box'>"
                    "<div class='ios-strat-head c-pink'>💎 高 EV 價值狙擊（冷門／低估博值）</div>"
                    "<div style='font-size:0.74rem;color:var(--ios-label-2);margin-bottom:4px;'>鎖定 EV ≥ 1.05 被市場低估馬匹與彩池配對</div>"
                    + _ios_single_rows(hev.get("singles"), "本場獨贏/位置暫無顯著正 EV")
                    + "<div style='font-size:0.74rem;font-weight:700;color:#FF6482;margin-top:4px;'>高 EV 連贏狙擊</div>"
                    + _ios_pair_rows(hev.get("qin"), "本場連贏暫無高 EV 配對")
                    + "<div style='font-size:0.74rem;font-weight:700;color:#FFB340;margin-top:4px;'>高 EV 位置Q 狙擊</div>"
                    + _ios_pair_rows(hev.get("qpl"), "本場位置Q 暫無高 EV 配對")
                    + "</div>"
                )

            if show_all_st or rec_style == "🔥 複式膽拖":
                blocks.append(
                    "<div class='ios-strat-box'>"
                    "<div class='ios-strat-head'>🔥 複式膽拖 & 三重彩／四連環</div>"
                    f"<div style='margin-top:4px;'><b>連贏單膽拖：</b>{_esc(ml.get('qin_banker','--'))}</div>"
                    f"<div><b>位置Q單膽拖：</b>{_esc(ml.get('qpl_banker','--'))}</div>"
                    f"<div><b>三重彩雙膽：</b>{_esc(ml.get('trio_double_banker','--'))}</div>"
                    f"<div><b>四連環複式：</b>{_esc(ml.get('quartet_box','--'))}</div>"
                    "</div>"
                )

            st.markdown(
                f"<div class='ios-card'>"
                f"<div class='ios-card-pad'>"
                f"<div class='ios-race-title'>{_esc(rc.get('title'))}</div>"
                f"<div class='ios-race-sub'>{_esc(rc.get('surface_label'))} · {rc.get('distance')}米 · {_esc(rc.get('going',''))}</div>"
                f"</div>"
                + "".join(blocks)
                + "</div>",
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
    bt_ig = st.toggle("忽視騎練權重", value=False, key="bt_ig")

    if st.button("執行香港單日回測", type="primary", use_container_width=True, key="btn_bt"):
        with st.spinner(f"正在對 {bt_date_str} 執行嚴格無洩漏回測..."):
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
                f"<div class='ios-notice ios-notice-ok'><b>{d_s} [{v_c}]</b> 共完成 {n_r} 場嚴格樣本外回測</div>"
                f"<div class='ios-kpi-group'>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>獨贏</div><div class='ios-kpi-val c-blue'>{stats['top1']}/{n_r}</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>前三涵蓋</div><div class='ios-kpi-val c-green'>{stats['top3']}/{n_r}</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>前四命中</div><div class='ios-kpi-val'>{stats['top4_sum']/n_r:.2f}/4</div></div>"
                f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>平注 ROI</div><div class='ios-kpi-val {'c-green' if roi >= 0 else ''}'>{roi:+.1f}%</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

# ==================== TAB 4: 模型狀態與權重 ====================
with tab_stat:
    status = api_get_status()
    hk_s = status.get("hk", {})
    jp_s = status.get("jp", {})

    st.markdown("<div class='ios-sec-hdr'>香港 31 維三模型 · 樣本外驗證</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='ios-kpi-group'>"
        f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>最新賽日</div><div class='ios-kpi-val'>{_esc(hk_s.get('latest_date','--'))[5:]}</div></div>"
        f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>純AI 獨/三</div><div class='ios-kpi-val'>{hk_s.get('top1','0')}/{hk_s.get('top3','0')}%</div></div>"
        f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>混合 獨/三</div><div class='ios-kpi-val c-blue'>{hk_s.get('hybrid_top1','--')}/{hk_s.get('hybrid_top3','--')}%</div></div>"
        f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>凱利 ROI</div><div class='ios-kpi-val c-green'>{_esc(hk_s.get('kelly_roi','--'))}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='ios-sec-hdr'>日本 JRA 29 維三模型 · 樣本外驗證</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='ios-kpi-group'>"
        f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>重賞樣本</div><div class='ios-kpi-val'>{jp_s.get('races',0)}</div></div>"
        f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>G1 樣本</div><div class='ios-kpi-val'>{jp_s.get('g1_cnt',0)}</div></div>"
        f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>G1 獨贏</div><div class='ios-kpi-val c-pink'>{jp_s.get('g1_top1','0')}%</div></div>"
        f"<div class='ios-kpi-item'><div class='ios-kpi-lbl'>G1 ROI</div><div class='ios-kpi-val c-green'>{_esc(jp_s.get('g1_roi','+0.0%'))}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    weights = api_get_weights()
    w1, w2 = st.columns(2)
    with w1:
        with st.expander("香港模型 Top 12 特徵權重", expanded=False):
            hk_w = weights.get("hk") or []
            if hk_w:
                st.bar_chart(pd.DataFrame(hk_w[:12]).set_index("name")["weight"], color="#0A84FF")
    with w2:
        with st.expander("日本 JRA Top 12 特徵權重", expanded=False):
            jp_w = weights.get("jp") or []
            if jp_w:
                st.bar_chart(pd.DataFrame(jp_w[:12]).set_index("name")["weight"], color="#FF375F")

st.markdown(
    "<div class='ios-footer'>在 Safari 點擊底部「分享」➔「加入主畫面」，即享原生 iOS App 全螢幕體驗</div>",
    unsafe_allow_html=True,
)
