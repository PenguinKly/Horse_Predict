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
    page_title="TurfQuant AI · 港日賽馬量化決策",
    page_icon="🏇",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ===== 手機優先暗黑量化風格 CSS =====
st.markdown(
    """
<style>
  .block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1180px;
  }
  @media (max-width: 768px) {
    .block-container {
      padding-left: 0.75rem !important;
      padding-right: 0.75rem !important;
      padding-top: 0.75rem !important;
    }
    h1 { font-size: 1.35rem !important; }
    h2 { font-size: 1.15rem !important; }
    h3 { font-size: 1.02rem !important; }
  }
  .tq-hero {
    background: linear-gradient(135deg, rgba(16,185,129,0.16), rgba(59,130,246,0.12));
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 12px;
  }
  .tq-hero-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 0;
  }
  .tq-hero-sub {
    font-size: 0.82rem;
    color: #94a3b8;
    margin-top: 4px;
  }
  .tq-card {
    background: #161c2c;
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 12px;
  }
  .tq-race-hdr {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }
  .tq-race-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #f8fafc;
  }
  .tq-meta {
    font-size: 0.80rem;
    color: #94a3b8;
  }
  .tq-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    margin-right: 4px;
    margin-bottom: 2px;
  }
  .b-hk { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }
  .b-jp { background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(244,63,94,0.35); }
  .b-g1 { background: rgba(245,158,11,0.22); color: #fbbf24; border: 1px solid rgba(245,158,11,0.45); }
  .b-dirt { background: rgba(180,83,9,0.25); color: #fdba74; border: 1px solid rgba(251,146,60,0.4); }
  .b-blue { background: rgba(59,130,246,0.18); color: #60a5fa; border: 1px solid rgba(59,130,246,0.35); }
  .b-red { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }
  .b-going-fast { background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.38); }
  .b-going-good { background: rgba(16,185,129,0.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.34); }
  .b-going-yield { background: rgba(56,189,248,0.18); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.38); }

  .tq-strat {
    background: #1c2438;
    border-left: 3px solid #10b981;
    border-radius: 10px;
    padding: 10px 12px;
    margin: 8px 0 12px;
    font-size: 0.86rem;
    line-height: 1.55;
    color: #e2e8f0;
  }
  .tq-strat-jp { border-left-color: #f43f5e; }

  .tq-runner {
    background: #111622;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 11px 12px;
    margin-bottom: 8px;
  }
  .tq-runner-top1 {
    border-color: rgba(16,185,129,0.50);
    background: linear-gradient(135deg, rgba(16,185,129,0.10), #111622 65%);
  }
  .tq-runner-top1-jp {
    border-color: rgba(244,63,94,0.50);
    background: linear-gradient(135deg, rgba(244,63,94,0.10), #111622 65%);
  }
  .tq-runner-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .tq-horse-name {
    font-size: 0.98rem;
    font-weight: 800;
    color: #f8fafc;
  }
  .tq-stats-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 6px;
    margin-top: 8px;
  }
  .tq-stat-box {
    background: rgba(255,255,255,0.03);
    border-radius: 8px;
    padding: 5px 6px;
    text-align: center;
  }
  .tq-stat-lbl { font-size: 0.68rem; color: #8a99b5; }
  .tq-stat-val { font-size: 0.88rem; font-weight: 800; color: #f1f5f9; }
  .tq-shap {
    margin-top: 7px;
    font-size: 0.74rem;
    line-height: 1.5;
  }
  .tq-pro { color: #34d399; margin-right: 8px; }
  .tq-con { color: #f87171; margin-right: 8px; }

  .tq-exotic-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
  }
  .tq-exotic-chip {
    background: rgba(245,158,11,0.12);
    border: 1px solid rgba(245,158,11,0.32);
    color: #fde68a;
    border-radius: 8px;
    padding: 4px 8px;
    font-size: 0.78rem;
  }
  .tq-pace-box {
    position: relative;
    height: 185px;
    background: linear-gradient(90deg, rgba(16,185,129,0.10) 0%, rgba(15,23,42,0.5) 50%, rgba(59,130,246,0.10) 100%);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 12px;
    margin-top: 6px;
    overflow: hidden;
  }
  .tq-pace-lbl {
    position: absolute;
    font-size: 0.68rem;
    color: #94a3b8;
    font-weight: 700;
  }
  .tq-pace-dot {
    position: absolute;
    transform: translate(-50%, -50%);
    padding: 2px 6px;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 800;
    white-space: nowrap;
    box-shadow: 0 2px 8px rgba(0,0,0,0.45);
  }
  .tq-banner {
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.32);
    border-radius: 12px;
    padding: 10px 12px;
    margin-bottom: 10px;
    font-size: 0.85rem;
    color: #dbeafe;
  }
  .tq-banner-warn {
    background: rgba(245,158,11,0.14);
    border-color: rgba(245,158,11,0.40);
    color: #fef3c7;
  }
  .tq-banner-ok {
    background: rgba(16,185,129,0.14);
    border-color: rgba(16,185,129,0.40);
    color: #d1fae5;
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


def _esc(val) -> str:
    return html.escape(str(val)) if val is not None else ""


def _hk_today() -> date:
    """永遠以香港時間 (UTC+8) 取得今日日期，避免雲端主機 UTC 時差偏移"""
    return datetime.now(timezone(timedelta(hours=8))).date()


def _default_hk_race_date() -> date:
    """若今天為香港賽馬日(週三=2/週日=6)則選今天，否則自動選最近一個新賽馬日"""
    today = _hk_today()
    for i in range(0, 15):
        d = today + timedelta(days=i)
        if d.weekday() in (2, 6):
            return d
    return today


def _default_jp_race_date() -> date:
    """若今天為週六(5)/週日(6)則選今天，否則自動選最近一個週日重賞日"""
    today = _hk_today()
    if today.weekday() in (5, 6):
        return today
    for i in range(1, 8):
        d = today + timedelta(days=i)
        if d.weekday() == 6:
            return d
    return today


def _default_bt_hk_date() -> date:
    """自動預設為最近一個已完賽的香港賽馬日（昨天或之前的週三/週日）"""
    today = _hk_today()
    for i in range(1, 8):
        d = today - timedelta(days=i)
        if d.weekday() in (2, 6):
            return d
    return today - timedelta(days=1)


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
        color = "#34d399" if v >= 1.06 else ("#fbbf24" if v >= 0.95 else "#94a3b8")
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
            bg, fg = ("#f43f5e", "#fff") if is_jp else ("#10b981", "#052e16")
        elif rk <= 3:
            bg, fg = "#f59e0b", "#1e1b4b"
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
        f"<div style='font-size:0.80rem;color:#cbd5e1;margin-bottom:4px;'>{regime}</div>"
        "<div class='tq-pace-box'>"
        "<div class='tq-pace-lbl' style='left:8px;top:6px;'>⬅️ 領放 · 內欄</div>"
        "<div class='tq-pace-lbl' style='right:8px;top:6px;'>後追 · 內欄 ➡️</div>"
        "<div class='tq-pace-lbl' style='left:8px;bottom:6px;'>⬅️ 領放 · 外疊</div>"
        "<div class='tq-pace-lbl' style='right:8px;bottom:6px;'>後追 · 外疊 ➡️</div>"
        + "".join(dots)
        + "</div>"
    )


def _render_runner_card(r: dict, is_jp: bool = False) -> str:
    rk = r.get("rank", 99)
    rank_icon = {1: "🥇", 2: "🥈", 3: "🥉", 4: "4️⃣"}.get(rk, f"#{rk}")
    top_cls = ("tq-runner-top1-jp" if is_jp else "tq-runner-top1") if rk == 1 else ""

    waku_html = ""
    if is_jp and r.get("waku"):
        bg, fg = WAKU_COLORS.get(int(r["waku"]), ("#475569", "#fff"))
        waku_html = (
            f"<span style='display:inline-block;padding:1px 6px;border-radius:5px;"
            f"background:{bg};color:{fg};font-size:0.72rem;font-weight:800;margin-right:5px;'>"
            f"{int(r['waku'])}枠</span>"
        )

    badges = []
    if r.get("smart_money"):
        badges.append("<span class='tq-badge b-g1'>⚡落飛異動</span>")
    if r.get("strong_jockey_up"):
        badges.append("<span class='tq-badge b-blue'>🏇騎師強配</span>")
    if (r.get("kelly_pct") or 0) > 0:
        badges.append(f"<span class='tq-badge b-hk'>💰凱利 {r['kelly_pct']:.1f}%</span>")
    if r.get("ev") is not None and r["ev"] >= 1.06:
        badges.append(f"<span class='tq-badge b-hk'>EV {r['ev']:.2f}</span>")

    sub_parts = [f"騎師 {_esc(r.get('jockey', '--'))}"]
    if is_jp:
        sub_parts.append(f"{_esc(r.get('sex_age', ''))} · {r.get('weight', '--')}kg")
    else:
        sub_parts.append(f"{r.get('draw', '--')}檔 · {r.get('weight', '--')}磅 · 評分 {_esc(r.get('rating', '--'))}")

    shap = r.get("shap") or {}
    pros = shap.get("pros") or []
    cons = shap.get("cons") or []
    shap_html = ""
    if pros or cons:
        p_txt = "".join(f"<span class='tq-pro'>▲ {_esc(p['feature'])}</span>" for p in pros[:3])
        c_txt = "".join(f"<span class='tq-con'>▼ {_esc(c['feature'])}</span>" for c in cons[:2])
        shap_html = f"<div class='tq-shap'>{p_txt}{c_txt}</div>"

    wp_pct = r.get("win_prob", 0.0) * 100.0
    pp_pct = r.get("place_prob", 0.0) * 100.0
    live_od = _fmt_odds(r.get("live_odds"))
    fair_od = _fmt_odds(r.get("fair_odds"))
    ev_html = _fmt_ev(r.get("ev"))

    return (
        f"<div class='tq-runner {top_cls}'>"
        f"<div class='tq-runner-row'>"
        f"<div>{rank_icon} {waku_html}<span class='tq-horse-name'>({r.get('horse_no')}) {_esc(r.get('name'))}</span></div>"
        f"<div>{''.join(badges)}</div>"
        f"</div>"
        f"<div class='tq-meta' style='margin-top:3px;'>{' ｜ '.join(sub_parts)}</div>"
        f"<div class='tq-stats-grid'>"
        f"<div class='tq-stat-box'><div class='tq-stat-lbl'>勝率 / 入位</div>"
        f"<div class='tq-stat-val'>{wp_pct:.1f}% / {pp_pct:.0f}%</div></div>"
        f"<div class='tq-stat-box'><div class='tq-stat-lbl'>合理賠率</div>"
        f"<div class='tq-stat-val'>{fair_od}</div></div>"
        f"<div class='tq-stat-box'><div class='tq-stat-lbl'>即時獨贏</div>"
        f"<div class='tq-stat-val'>{live_od}</div></div>"
        f"<div class='tq-stat-box'><div class='tq-stat-lbl'>期望值 EV</div>"
        f"<div class='tq-stat-val'>{ev_html}</div></div>"
        f"</div>"
        f"{shap_html}"
        f"</div>"
    )


def _render_race_card(rc: dict, is_jp: bool = False):
    badges = []
    if rc.get("is_g1"):
        badges.append("<span class='tq-badge b-g1'>🏆 G1大賽</span>")
    if rc.get("is_dirt"):
        badges.append("<span class='tq-badge b-dirt'>泥地</span>")
    going_txt = rc.get("going") or "待公佈"
    going_bkt = rc.get("going_bucket") or "GOOD"
    if going_txt == "待公佈":
        badges.append("<span class='tq-badge'>☁️ 場地：待公佈</span>")
    elif going_bkt == "YIELD":
        badges.append(f"<span class='tq-badge b-going-yield'>🌧️ {_esc(going_txt)}</span>")
    elif going_bkt == "FAST":
        badges.append(f"<span class='tq-badge b-going-fast'>☀️ {_esc(going_txt)}</span>")
    else:
        badges.append(f"<span class='tq-badge b-going-good'>🌿 {_esc(going_txt)}</span>")
    if rc.get("benter_active"):
        badges.append(f"<span class='tq-badge b-blue'>市場融合 {int(round(rc.get('market_weight', 0)*100))}%</span>")
    else:
        badges.append("<span class='tq-badge b-hk'>🎯 純AI實力</span>")
    if rc.get("bias_applied"):
        badges.append("<span class='tq-badge b-g1'>已套用跑道偏差</span>")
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
        hit_str = " · ".join(hit_tags) if hit_tags else f"頭馬 AI 排第 {lr.get('winner_ai_rank', '--')} 名"
        w_odds = f" ({lr['winner_odds']}倍)" if lr.get("winner_odds") else ""
        res_banner = (
            f"<div class='tq-banner tq-banner-ok' style='margin-top:6px;'>"
            f"🏁 <b>官方賽果</b>：冠軍 ({lr['winner_no']}){_esc(lr['winner_name'])}{w_odds} · "
            f"亞軍 {_esc(lr.get('second_str',''))} · 季軍 {_esc(lr.get('third_str',''))}<br>"
            f"<b>戰績</b>：{_esc(hit_str)}</div>"
        )

    strat = rc.get("strategy") or {}
    strat_cls = "tq-strat tq-strat-jp" if is_jp else "tq-strat"

    exotic = rc.get("exotic_ev") or {}
    ex_html = ""
    qin_list = exotic.get("qin") or []
    qpl_list = exotic.get("qpl") or []
    if qin_list or qpl_list:
        chips = []
        for item in qin_list[:3]:
            chips.append(
                f"<span class='tq-exotic-chip'>連贏 {item['pair']} · {item['odds']}倍 (EV {item['ev']:.2f})</span>"
            )
        for item in qpl_list[:3]:
            chips.append(
                f"<span class='tq-exotic-chip'>位置Q {item['pair']} · {item['odds']}倍 (EV {item['ev']:.2f})</span>"
            )
        ex_html = (
            "<div style='margin:6px 0 10px;'>"
            "<div style='font-size:0.78rem;color:#fbbf24;font-weight:700;'>🔥 高期望值連贏 / 位置Q 掃描</div>"
            f"<div class='tq-exotic-row'>{''.join(chips)}</div></div>"
        )

    runners = rc.get("runners") or []
    top_cards_html = "".join(_render_runner_card(r, is_jp=is_jp) for r in runners[:4])

    st.markdown(
        f"<div class='tq-card'>"
        f"<div class='tq-race-hdr'>"
        f"<div><div class='tq-race-title'>{_esc(rc.get('title'))}</div>"
        f"<div class='tq-meta'>{_esc(rc.get('surface_label'))} · {rc.get('distance')}米 · {_esc(rc.get('class_label'))}</div></div>"
        f"<div>{''.join(badges)}</div>"
        f"</div>"
        f"{res_banner}"
        f"<div class='{strat_cls}'>"
        f"<div><b>{_esc(strat.get('verdict', ''))}</b></div>"
        f"<div>📋 <b>連贏膽拖</b>：{_esc(strat.get('quinella', '--'))}</div>"
        f"<div>🎲 <b>四連環/三重彩</b>：{_esc(strat.get('tierce', '--'))}</div>"
        f"<div>{_esc(strat.get('kelly_pick', '--'))}</div>"
        f"</div>"
        f"{ex_html}"
        f"{top_cards_html}"
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.expander(f"📋 完整出馬表 ({len(runners)} 匹)", expanded=False):
            rows = []
            for r in runners:
                row = {
                    "排": r.get("rank"),
                    "馬號": r.get("horse_no"),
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
    with c2:
        with st.expander("🗺️ 2D 步速與檔位沙盤", expanded=False):
            st.markdown(_render_pace_map_html(rc.get("pace_map") or {}, is_jp=is_jp), unsafe_allow_html=True)


# ===== 頂部標題 =====
st.markdown(
    """
<div class="tq-hero">
  <div class="tq-hero-title">🏇 TurfQuant AI · 港日賽馬量化決策系統</div>
  <div class="tq-hero-sub">XGBoost + LightGBM 三模型異質集成 · 即時賠率融合 · 跑道偏差偵測 · 連贏 EV / 凱利注碼</div>
</div>
""",
    unsafe_allow_html=True,
)

tab_hk, tab_jp, tab_bt, tab_stat = st.tabs(
    ["🇭🇰 香港賽馬", "🇯🇵 日本 JRA", "📊 單日回測", "🧠 模型狀態"]
)

# ==================== TAB 1: 香港賽馬 ====================
with tab_hk:
    c_date, c_mw = st.columns([1.2, 1.8])
    with c_date:
        hk_date_obj = st.date_input("賽事日期", value=_default_hk_race_date(), key="hk_date_pick")
        hk_date_str = hk_date_obj.strftime("%Y/%m/%d")
    with c_mw:
        hk_mw_pct = st.slider(
            "市場賠率融合權重 (%)",
            min_value=0,
            max_value=55,
            value=15,
            step=5,
            help="0% 為純 AI 基本面；建議 15%~25% 兼顧 AI 獨立見解與臨場市場智慧",
            key="hk_mw",
        )

    t1, t2 = st.columns(2)
    with t1:
        hk_ignore_jockey = st.toggle("🚫 忽視騎練權重 (純馬匹實力)", value=False, key="hk_ig")
    with t2:
        hk_apply_bias = st.toggle("🧭 套用今日跑道偏差修正", value=False, key="hk_bias")

    if st.button("🚀 開始香港賽馬預測 / 更新即時賠率", type="primary", use_container_width=True, key="btn_hk"):
        with st.spinner(f"正在抓取 {hk_date_str} 香港排位表、即時獨贏/連贏賠率與三模型運算..."):
            try:
                res = api_predict_hk(
                    hk_date_str,
                    ignore_jockey=hk_ignore_jockey,
                    market_weight=hk_mw_pct / 100.0,
                    apply_bias=hk_apply_bias,
                )
                st.session_state["hk_result"] = res
                st.session_state["hk_updated_at"] = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M:%S")
            except Exception as e:
                st.session_state["hk_result"] = {"ok": False, "error": f"系統執行錯誤：{e}", "races": []}

    hk_res = st.session_state.get("hk_result")
    if hk_res:
        if not hk_res.get("ok"):
            st.error(hk_res.get("error") or "無法取得排位表")
        else:
            venue_cn = "沙田 (ST)" if hk_res.get("venue") == "ST" else "跑馬地 (HV)"
            benter_cnt = sum(1 for r in hk_res["races"] if r.get("benter_active"))
            odds_cnt = sum(1 for r in hk_res["races"] if any(x.get("live_odds") is not None for x in (r.get("runners") or [])))
            st.caption(f"📍 場地：{venue_cn} ｜ 共 {len(hk_res['races'])} 場 ｜ 即時賠率：{odds_cnt}/{len(hk_res['races'])} 場 ｜ 更新時間：{st.session_state.get('hk_updated_at', '')}")

            if hk_mw_pct > 0 and benter_cnt == 0:
                st.markdown(
                    "<div class='tq-banner tq-banner-warn'>⚠️ <b>目前未取得馬會即時賠率（已自動退回純 AI 實力預測）</b>："
                    "可能是該賽日尚未開盤（馬會通常於賽前一天中午過後開盤），或雲端主機 IP 遭馬會賠率 API 地區限流。</div>",
                    unsafe_allow_html=True,
                )
            elif benter_cnt > 0:
                st.markdown(
                    f"<div class='tq-banner tq-banner-ok'>✅ <b>已即時連線馬會賠率</b>："
                    f"共 {benter_cnt}/{len(hk_res['races'])} 場已套用市場賠率融合（權重 {hk_mw_pct}%）與即時 EV 計算。</div>",
                    unsafe_allow_html=True,
                )

            sc = hk_res.get("scorecard") or {}
            if sc.get("completed", 0) > 0:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("已完賽", f"{sc['completed']}/{sc['total_races']}")
                m2.metric("命中獨贏", f"{sc['win_hits']} 場")
                m3.metric("前3涵蓋頭馬", f"{sc['top3_hits']} 場")
                m4.metric("命中連贏膽拖", f"{sc['quinella_hits']} 場")

            tb = hk_res.get("track_bias") or {}
            if tb.get("summary"):
                cls = "tq-banner tq-banner-warn" if tb.get("active") else "tq-banner"
                st.markdown(f"<div class='{cls}'>🧭 <b>當日跑道偏差</b>：{_esc(tb['summary'])}</div>", unsafe_allow_html=True)

            parlays = hk_res.get("parlays") or []
            if parlays:
                p_lines = "".join(
                    f"<div><b>{_esc(p['type'])}</b>：{_esc(p['legs'])}<br>"
                    f"<span style='font-size:0.78rem;color:#94a3b8;'>{_esc(p['note'])}</span></div>"
                    for p in parlays
                )
                st.markdown(f"<div class='tq-banner'>{p_lines}</div>", unsafe_allow_html=True)

            race_options = ["全部場次"] + [f"第 {r['race_no']} 場 ({r['distance']}m)" for r in hk_res["races"]]
            picked = st.selectbox("快速跳轉場次", options=race_options, key="hk_race_filter")

            for rc in hk_res["races"]:
                lbl = f"第 {rc['race_no']} 場 ({rc['distance']}m)"
                if picked != "全部場次" and picked != lbl:
                    continue
                _render_race_card(rc, is_jp=False)
    else:
        st.info("選擇賽事日期後，點擊上方「開始香港賽馬預測」即可取得即時賠率、EV 價值馬與彩池策略。")

# ==================== TAB 2: 日本 JRA ====================
with tab_jp:
    j1, j2 = st.columns([1.2, 1.8])
    with j1:
        jp_date_obj = st.date_input("JRA 賽事日期", value=_default_jp_race_date(), key="jp_date_pick")
        jp_date_str = jp_date_obj.strftime("%Y/%m/%d")
    with j2:
        jp_race_id = st.text_input(
            "指定 Race ID（可留空自動搜尋當日重賞）",
            value="",
            placeholder="例如 202605021211",
            key="jp_rid",
        )

    j3, j4 = st.columns([1.8, 1.2])
    with j3:
        jp_mw_pct = st.slider("市場賠率融合權重 (%)", 0, 55, 15, 5, key="jp_mw")
    with j4:
        st.write("")
        jp_ignore_jockey = st.toggle("🚫 忽視騎練權重", value=False, key="jp_ig")

    if st.button("🚀 抓取日本 JRA 賽事並預測", type="primary", use_container_width=True, key="btn_jp"):
        with st.spinner(f"正在連線 netkeiba / Yahoo 競馬 / 馬會越洋資料並執行 JRA 模型運算..."):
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
            jp_benter_cnt = sum(1 for r in jp_res["races"] if r.get("benter_active"))
            st.caption(f"🇯🇵 共找到 {len(jp_res['races'])} 場 JRA 賽事 ｜ 賠率融合：{jp_benter_cnt}/{len(jp_res['races'])} 場 ｜ 更新時間：{st.session_state.get('jp_updated_at', '')}")
            if jp_mw_pct > 0 and jp_benter_cnt == 0:
                st.markdown(
                    "<div class='tq-banner tq-banner-warn'>⚠️ <b>目前未取得 JRA 即時賠率（已自動退回純 AI 實力預測）</b>："
                    "可能是尚未開盤（JRA 通常於週五晚間／週六早上開盤），或雲端連線暫未回傳賠率。</div>",
                    unsafe_allow_html=True,
                )
            for rc in jp_res["races"]:
                _render_race_card(rc, is_jp=True)
    else:
        st.info("選擇週六/週日 JRA 賽馬日或貼上 netkeiba Race ID，點擊按鈕即可執行預測（支援繁中馬名自動對應）。")

# ==================== TAB 3: 單日回測 ====================
with tab_bt:
    b1, b2, b3 = st.columns([1.3, 1.2, 1.2])
    with b1:
        bt_date_obj = st.date_input("回測日期", value=_default_bt_hk_date(), key="bt_date_pick")
        bt_date_str = bt_date_obj.strftime("%Y/%m/%d")
    with b2:
        bt_venue = st.selectbox("賽事場地", ["AUTO (自動偵測)", "ST (沙田)", "HV (跑馬地)"], key="bt_venue")
    with b3:
        st.write("")
        bt_ig = st.toggle("🚫 忽視騎練權重", value=False, key="bt_ig")

    if st.button("📊 執行香港單日無洩漏回測", type="primary", use_container_width=True, key="btn_bt"):
        with st.spinner(f"正在對 {bt_date_str} 執行無洩漏歷史回測..."):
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
            st.success(f"✅ {d_s} [{v_c}] 共完成 {n_r} 場回測")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("獨贏命中率", f"{stats['top1']}/{n_r}", f"{stats['top1']/n_r*100:.1f}%")
            m2.metric("前3涵蓋頭馬", f"{stats['top3']}/{n_r}", f"{stats['top3']/n_r*100:.1f}%")
            m3.metric("前4平均命中", f"{stats['top4_sum']/n_r:.2f} / 4 匹")
            m4.metric("平注獨贏 ROI", f"{roi:+.1f}%")

# ==================== TAB 4: 模型狀態與權重 ====================
with tab_stat:
    status = api_get_status()
    hk_s = status.get("hk", {})
    jp_s = status.get("jp", {})

    st.subheader("🇭🇰 香港賽馬模型指標")
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("資料庫最新日期", hk_s.get("latest_date", "--"))
    h2.metric("純 AI Top1 / Top3", f"{hk_s.get('top1', '0')}% / {hk_s.get('top3', '0')}%")
    h3.metric("混合 Top1 / Top3", f"{hk_s.get('hybrid_top1', '--')}% / {hk_s.get('hybrid_top3', '--')}%")
    h4.metric("驗證凱利 ROI / 回撤", f"{hk_s.get('kelly_roi', '--')} / {hk_s.get('kelly_max_dd', '--')}")

    st.subheader("🇯🇵 日本 JRA 模型指標")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("資料庫總場次", f"{jp_s.get('races', 0)} 場")
    j2.metric("G1 賽事樣本", f"{jp_s.get('g1_cnt', 0)} 場")
    j3.metric("G1 驗證 Top1", f"{jp_s.get('g1_top1', '0')}%")
    j4.metric("G1 驗證 ROI", f"{jp_s.get('g1_roi', '+0.0%')}")

    st.divider()
    weights = api_get_weights()
    w1, w2 = st.columns(2)
    with w1:
        st.markdown("#### 🇭🇰 香港模型 Top 15 特徵權重")
        hk_w = weights.get("hk") or []
        if hk_w:
            df_w = pd.DataFrame(hk_w[:15]).set_index("name")
            st.bar_chart(df_w["weight"])
    with w2:
        st.markdown("#### 🇯🇵 日本 JRA 模型 Top 15 特徵權重")
        jp_w = weights.get("jp") or []
        if jp_w:
            df_jw = pd.DataFrame(jp_w[:15]).set_index("name")
            st.bar_chart(df_jw["weight"])

st.divider()
st.caption("📱 iPhone 使用小技巧：在 Safari 點底部「分享」按鈕 ➔ 選擇「加入主畫面」，即可像原生 App 一樣一鍵啟動。")
