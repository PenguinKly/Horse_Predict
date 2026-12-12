import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

# 支援 pythonw 無黑框背景模式（避免 sys.stdout 為 None 導致任何第三方模組報錯）
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.path.join(BASE_DIR, "app_runtime.log"), "a", encoding="utf-8")

import re
import math
import json
import time
import socket
import pickle
import shutil
import threading
import subprocess
import webbrowser
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from racing_engine import (
    FEATURE_COLS,
    CLEAN_DB_PATH,
    MODEL_BUNDLE_PATH,
    create_http_session,
    load_model_bundle,
    load_or_build_live_snapshot,
    parse_racecard_page,
    fetch_live_hkjc_odds,
    fetch_live_exotic_pools,
    scan_top_exotic_ev_pairs,
    fetch_hkjc_live_results,
    analyze_live_track_bias,
    apply_live_track_bias_adjustment,
    fetch_hkjc_recent_barrier_trials,
    apply_barrier_trial_adjustment,
    build_race_feature_matrix,
    predict_race_probabilities,
    discounted_harville_quinella_prob,
    discounted_harville_qpl_prob,
    blend_ai_and_market_probs,
    compute_kelly_stake,
    explain_race_predictions,
)
from predict_future import enrich_missing_runners_on_the_fly
from jra_engine import (
    JRA_FEATURE_COLS,
    JRA_DB_PATH,
    JRA_BUNDLE_PATH,
    JRA_INTL_RATING_PRIORS,
    JRA_ELITE_TRAINERS,
    create_jra_session,
    load_jra_bundle,
    load_or_build_jra_snapshot,
    fetch_jra_shutuba_past,
    discover_yahoo_keiba_races_by_date,
    fetch_jra_denma_from_yahoo,
    fetch_jra_races_from_hkjc_simulcast,
    try_map_hkjc_simulcast_zh_names,
    build_jra_feature_matrix,
    predict_jra_probabilities,
    explain_jra_predictions,
)
from jra_predict import discover_jra_feature_races_with_status

UI_HTML_PATH = os.path.join(BASE_DIR, "ui_app.html")
CURRENT_PROC_LOCK = threading.Lock()
CURRENT_PROC = None
SERVER_REF = None

# 記憶體高速快取（避免每次點擊重讀大檔或重複下載 12 張排位表 HTML）
_MEM_CACHE = {
    "hk_bundle": None, "hk_bundle_mtime": 0.0,
    "hk_snap": None, "hk_snap_mtime": 0.0,
    "jp_bundle": None, "jp_bundle_mtime": 0.0,
    "jp_snap": None, "jp_snap_mtime": 0.0,
    "hk_cards": {},  # date_str -> (ts, venue, all_cards)
    "horse_details": {},  # (mode, horse_id, name) -> (ts, data)
    "hk_df": None, "hk_df_mtime": 0.0,
    "jp_df": None, "jp_df_mtime": 0.0,
    "hk_trials": None, "hk_trials_ts": 0.0,
}


def _compute_race_radar_scores(X_race, trial_details=None, is_jp=False):
    """將單場特徵矩陣轉換為 6 大直觀維度 (22~98 分)，供雙馬 PK 雷達圖使用"""
    n = len(X_race)
    if n == 0:
        return []

    def _col_z(cols, weights=None):
        arr = np.zeros(n, dtype=float)
        w_sum = 0.0
        for idx_c, c in enumerate(cols):
            if c in X_race.columns:
                v = pd.to_numeric(X_race[c], errors='coerce').fillna(0.0).values.astype(float)
                std = float(np.std(v))
                z = (v - float(np.mean(v))) / std if std > 1e-6 else np.zeros(n)
                w = weights[idx_c] if weights else 1.0
                arr += z * w
                w_sum += abs(w)
        if w_sum > 0:
            arr /= w_sum
        return np.clip(62.0 + arr * 18.0, 22.0, 98.0)

    if not is_jp:
        s_speed = _col_z(['近仗速勢EMA', '近五仗巔峰速勢', '相對同場平均評分', '讓磅修正實力值'], [0.35, 0.25, 0.25, 0.15])
        s_kick = _col_z(['近仗後上衝刺力', '近仗名次百分位EMA', '近三仗馬位分EMA'], [0.45, 0.30, 0.25])
        s_jt = _col_z(['綜合貝葉斯騎練指數', '近60日騎師手風', '近60日練馬師手風', '騎師強配升級度'], [0.40, 0.25, 0.20, 0.15])
        s_draw = _col_z(['精確檔位優勢值', '步速跑法協同指數'], [0.55, 0.45])
        s_suit = _col_z(['同場地泥草適性', '同途程適性', '場地濕度適性'], [0.40, 0.35, 0.25])
        s_form = _col_z(['狀態動能斜率', '上仗超越市場預期度', '近仗市場預期實力'], [0.35, 0.30, 0.35])
        if trial_details:
            for i, td in enumerate(trial_details):
                if td is not None:
                    s_form[i] = float(np.clip(s_form[i] * 0.55 + (60.0 + td['score'] * 34.0) * 0.45, 22.0, 98.0))
        labels = ['速度評分', '末腳衝刺', '騎練手風', '檔位步速', '場地適性', '試閘/近況']
        mats = [s_speed, s_kick, s_jt, s_draw, s_suit, s_form]
    else:
        s_speed = _col_z(['近仗速勢EMA', '近五仗巔峰速勢', '重賞實績積分', '賽事級別分'], [0.35, 0.25, 0.25, 0.15])
        s_kick = _col_z(['近仗末腳3F_EMA', '上仗末腳3F優勢'], [0.65, 0.35])
        s_jt = _col_z(['綜合JRA騎練指數', '近120日騎師手風'], [0.60, 0.40])
        s_draw = _col_z(['精確枠番檔位優勢', '步速跑法協同指數'], [0.55, 0.45])
        s_suit = _col_z(['同芝泥適性', '同距離適性', '同左右轉適性', '急坂場地適性'], [0.35, 0.35, 0.15, 0.15])
        s_form = _col_z(['狀態動能斜率', '近仗市場預期實力', '平滑歷史入位率'], [0.30, 0.40, 0.30])
        labels = ['綜合實力', '末腳 3F', '騎練戰力', '枠番步速', '距離適性', '近況動能']
        mats = [s_speed, s_kick, s_jt, s_draw, s_suit, s_form]

    out = []
    for i in range(n):
        out.append({
            "labels": labels,
            "values": [int(round(float(m[i]))) for m in mats],
        })
    return out


def _get_cached_hk_models():
    from racing_engine import SNAPSHOT_PATH
    bm = os.path.getmtime(MODEL_BUNDLE_PATH) if os.path.exists(MODEL_BUNDLE_PATH) else 0.0
    if _MEM_CACHE["hk_bundle"] is None or bm != _MEM_CACHE["hk_bundle_mtime"]:
        _MEM_CACHE["hk_bundle"] = load_model_bundle()
        _MEM_CACHE["hk_bundle_mtime"] = bm
    sm = os.path.getmtime(SNAPSHOT_PATH) if os.path.exists(SNAPSHOT_PATH) else 0.0
    if _MEM_CACHE["hk_snap"] is None or sm != _MEM_CACHE["hk_snap_mtime"]:
        _MEM_CACHE["hk_snap"] = load_or_build_live_snapshot()
        _MEM_CACHE["hk_snap_mtime"] = os.path.getmtime(SNAPSHOT_PATH) if os.path.exists(SNAPSHOT_PATH) else sm
    return _MEM_CACHE["hk_bundle"], _MEM_CACHE["hk_snap"]


def _get_cached_jp_models():
    from jra_engine import JRA_SNAPSHOT_PATH
    bm = os.path.getmtime(JRA_BUNDLE_PATH) if os.path.exists(JRA_BUNDLE_PATH) else 0.0
    if _MEM_CACHE["jp_bundle"] is None or bm != _MEM_CACHE["jp_bundle_mtime"]:
        _MEM_CACHE["jp_bundle"] = load_jra_bundle()
        _MEM_CACHE["jp_bundle_mtime"] = bm
    sm = os.path.getmtime(JRA_SNAPSHOT_PATH) if os.path.exists(JRA_SNAPSHOT_PATH) else 0.0
    if _MEM_CACHE["jp_snap"] is None or sm != _MEM_CACHE["jp_snap_mtime"]:
        _MEM_CACHE["jp_snap"] = load_or_build_jra_snapshot()
        _MEM_CACHE["jp_snap_mtime"] = os.path.getmtime(JRA_SNAPSHOT_PATH) if os.path.exists(JRA_SNAPSHOT_PATH) else sm
    return _MEM_CACHE["jp_bundle"], _MEM_CACHE["jp_snap"]


def _detect_hk_venue(date_str, session):
    dt = datetime.strptime(date_str, "%Y/%m/%d")
    cn_date = f"{dt.year}年{dt.month}月{dt.day}日"
    for venue, venue_cn in (("ST", "沙田"), ("HV", "跑馬地")):
        try:
            u_f = f"https://racing.hkjc.com/racing/information/Chinese/Racing/RaceCard.aspx?RaceDate={date_str}&Racecourse={venue}&RaceNo=1"
            rf = session.get(u_f, timeout=6)
            if "找不到" not in rf.text and "沒有賽事" not in rf.text and cn_date in rf.text:
                idx = rf.text.find(cn_date)
                if venue_cn in rf.text[max(0, idx - 50): idx + 120]:
                    return venue
        except Exception:
            pass
        try:
            u_p = f"https://racing.hkjc.com/racing/information/Chinese/Racing/LocalResults.aspx?RaceDate={date_str}&Racecourse={venue}&RaceNo=1"
            rp = session.get(u_p, timeout=6)
            if "找不到" not in rp.text and "沒有賽事" not in rp.text and date_str in rp.text:
                return venue
        except Exception:
            pass
    return None


def _build_strategy_summary(sorted_runners, place_gamma=0.81):
    if len(sorted_runners) < 4:
        return {"quinella": "--", "tierce": "--", "verdict": "參賽馬匹不足", "kelly_pick": "--"}
    h1, h2, h3, h4 = sorted_runners[0], sorted_runners[1], sorted_runners[2], sorted_runners[3]
    h5 = sorted_runners[4] if len(sorted_runners) >= 5 else None
    probs = [r['win_prob'] for r in sorted_runners]
    p1, p2 = h1['win_prob'], h2['win_prob']
    q_prob = discounted_harville_quinella_prob(probs, 0, 1, gamma=place_gamma)

    drag = f"({h2['horse_no']})、({h3['horse_no']})、({h4['horse_no']})" + (f"、({h5['horse_no']})" if h5 and p1 < 0.22 else "")
    quinella = f"({h1['horse_no']}) {h1['name']} 膽 ➔ 拖 {drag} [Harville連贏 {q_prob*100:.1f}%]"
    tierce = f"({h1['horse_no']}), ({h2['horse_no']}), ({h3['horse_no']}), ({h4['horse_no']})" + (f", ({h5['horse_no']})" if h5 else "")

    kelly_cands = [r for r in sorted_runners if (r.get('kelly_pct') or 0) > 0]
    if kelly_cands:
        kelly_cands.sort(key=lambda x: x['kelly_pct'], reverse=True)
        kp = kelly_cands[0]
        kelly_pick = f"💰 ({kp['horse_no']}) {kp['name']} · 1/4凱利建議注碼 {kp['kelly_pct']:.1f}% 本金 (EV {kp['ev']:.2f})"
    else:
        kelly_pick = "⏳ 目前無顯著正 EV 獨贏注碼（可參考下方連贏/位置Q高EV配對）"

    if p1 >= 0.25 and (p1 - p2) >= 0.07:
        verdict = "👑 超級馬膽格局：首選實力突出，主攻獨贏或單膽拖連贏"
    elif (p1 + p2) >= 0.36:
        verdict = "⚖️ 雙雄爭霸格局：前兩名優勢明顯，主攻前二連贏及雙膽三重彩"
    else:
        verdict = "🎲 群雄混戰格局：實力接近易爆冷，建議位置Q或四連環複式互串"
    return {"quinella": quinella, "tierce": tierce, "verdict": verdict, "kelly_pick": kelly_pick}


def _build_race_betting_recommendations(sorted_runners, qin_pool=None, qpl_pool=None, place_gamma=0.81):
    """
    多風格量化投注組合推薦引擎：
    1. market_consensus: 符合市場預期的高命中防守組合
    2. balanced: 高 EV 與高勝率之間的黃金平衡推薦 (Sweet Spot)
    3. high_ev: 高期望值冷門/低估狙擊組合
    4. qpl_matrix: 位置Q 四大專屬打法（保本鐵膽 / 平衡性價比 / 冷配熱刀仔鋸大樹 / 雙冷門高倍）
    5. multi_leg: 複式膽拖、三重彩與四連環結構建議
    """
    n = len(sorted_runners)
    if n < 3:
        return {}
    qin_pool = qin_pool or {}
    qpl_pool = qpl_pool or {}
    probs = [float(r['win_prob']) for r in sorted_runners]

    def _r_tag(r):
        return f"({r['horse_no']}) {r['name']}"

    # ---------- A. 單馬評估（市場共識 / 平衡 / 高 EV） ----------
    has_live_win = any(r.get('live_odds') is not None for r in sorted_runners)
    win_sorted_mkt = sorted(
        [r for r in sorted_runners if r.get('live_odds') is not None],
        key=lambda x: float(x['live_odds'])
    )
    mkt_rank_map = {r['horse_no']: idx + 1 for idx, r in enumerate(win_sorted_mkt)}

    # 1) 市場共識單馬：AI 前3 且 市場賠率前3（若無即時賠率則取 AI 前2）
    mkt_singles = []
    for r in sorted_runners[:4]:
        mrk = mkt_rank_map.get(r['horse_no'])
        if not has_live_win or (mrk is not None and mrk <= 4):
            score = r['win_prob'] * (1.25 if (mrk is not None and mrk <= 2) else 1.0)
            mkt_singles.append({
                "horse_no": r['horse_no'], "name": r['name'], "rank": r['rank'],
                "mkt_rank": mrk, "win_prob": round(r['win_prob'] * 100.0, 1),
                "place_prob": round(r['place_prob'] * 100.0, 1),
                "odds": r.get('live_odds'), "pla_odds": r.get('live_pla_odds'),
                "fair_odds": r.get('fair_odds'), "ev": r.get('ev'), "place_ev": r.get('place_ev'),
                "score": score,
                "reason": f"AI #{r['rank']}" + (f" × 市場第{mrk}熱（共識度極高）" if mrk else "（基本面最強）"),
            })
    mkt_singles.sort(key=lambda x: x["score"], reverse=True)

    # 2) EV × 勝率黃金平衡單馬：拒絕低勝率超級大冷門，也拒絕過度偏熱低 EV 馬
    bal_singles = []
    for r in sorted_runners[:7]:
        if r['win_prob'] < 0.08 and r['place_prob'] < 0.28:
            continue
        eff_ev = float(r['ev']) if r.get('ev') is not None else 1.0
        eff_pev = float(r['place_ev']) if r.get('place_ev') is not None else eff_ev
        best_ev = max(eff_ev, eff_pev)
        if has_live_win and best_ev < 0.88:
            continue
        b_score = (r['win_prob'] ** 0.65) * (max(best_ev, 0.6) ** 1.25)
        bet_type = "獨贏+位置" if (eff_ev >= 0.98 and r['win_prob'] >= 0.14) else ("位置重心" if eff_pev >= eff_ev else "獨贏博值")
        bal_singles.append({
            "horse_no": r['horse_no'], "name": r['name'], "rank": r['rank'],
            "bet_type": bet_type,
            "win_prob": round(r['win_prob'] * 100.0, 1),
            "place_prob": round(r['place_prob'] * 100.0, 1),
            "odds": r.get('live_odds'), "pla_odds": r.get('live_pla_odds'),
            "fair_odds": r.get('fair_odds'), "ev": r.get('ev'), "place_ev": r.get('place_ev'),
            "kelly_pct": r.get('kelly_pct') or 0.0,
            "b_score": round(b_score, 4),
            "reason": f"{bet_type} · 勝率 {r['win_prob']*100:.1f}% / 入位 {r['place_prob']*100:.0f}%" + (f" · EV {best_ev:.2f}" if has_live_win else ""),
        })
    bal_singles.sort(key=lambda x: x["b_score"], reverse=True)

    # 3) 高 EV 狙擊單馬
    hev_singles = []
    for r in sorted_runners[:9]:
        ev_w = r.get('ev')
        ev_p = r.get('place_ev')
        if (ev_w is not None and ev_w >= 1.05) or (ev_p is not None and ev_p >= 1.05):
            use_p = (ev_p or 0) > (ev_w or 0) and (ev_w or 0) < 1.08
            hev_singles.append({
                "horse_no": r['horse_no'], "name": r['name'], "rank": r['rank'],
                "bet_type": "位置狙擊" if use_p else "獨贏狙擊",
                "win_prob": round(r['win_prob'] * 100.0, 1),
                "place_prob": round(r['place_prob'] * 100.0, 1),
                "odds": r.get('live_odds'), "pla_odds": r.get('live_pla_odds'),
                "ev": ev_p if use_p else ev_w,
                "kelly_pct": r.get('kelly_pct') or 0.0,
                "reason": f"市場低估 · AI #{r['rank']} 合理 {r['fair_odds']}倍 vs 即時 {r.get('live_odds') or '--'}倍",
            })
    hev_singles.sort(key=lambda x: float(x.get("ev") or 0.0), reverse=True)

    # ---------- B. 全場連贏 (QIN) & 位置Q (QPL) 完整配對掃描 ----------
    all_qin = []
    all_qpl = []
    max_i = min(n, 8)
    max_j = min(n, 10)
    for i in range(max_i):
        ri = sorted_runners[i]
        for j in range(i + 1, max_j):
            rj = sorted_runners[j]
            hi, hj = int(ri['horse_no']), int(rj['horse_no'])
            pk = (min(hi, hj), max(hi, hj))
            lbl = f"({pk[0]}){ri['name'] if hi == pk[0] else rj['name']} + ({pk[1]}){rj['name'] if hj == pk[1] else ri['name']}"
            pair_s = f"{pk[0]}-{pk[1]}"

            qp = discounted_harville_quinella_prob(probs, i, j, gamma=place_gamma)
            qpp = discounted_harville_qpl_prob(probs, i, j, gamma=place_gamma)
            fair_q = round(min(150.0, 1.0 / max(qp, 0.005)), 1)
            fair_qp = round(min(80.0, 1.0 / max(qpp, 0.01)), 1)

            qo = float(qin_pool[pk]) if pk in qin_pool else None
            qpo = float(qpl_pool[pk]) if pk in qpl_pool else None
            qev = round(qp * qo, 2) if qo is not None else None
            qpev = round(qpp * qpo, 2) if qpo is not None else None

            # 幾何平衡分：命中率^0.65 × EV^1.20（無即時彩池賠率時以命中率排序）
            q_bal = (qp ** 0.65) * (max(qev if qev is not None else 1.0, 0.55) ** 1.20)
            qp_bal = (qpp ** 0.65) * (max(qpev if qpev is not None else 1.0, 0.55) ** 1.20)

            mi = mkt_rank_map.get(hi, i + 1)
            mj = mkt_rank_map.get(hj, j + 1)
            oi = float(ri.get('live_odds') or ri.get('fair_odds') or 10.0)
            oj = float(rj.get('live_odds') or rj.get('fair_odds') or 10.0)

            all_qin.append({
                "pair": pair_s, "label": lbl, "prob": round(qp * 100.0, 1),
                "odds": qo, "fair_odds": fair_q, "ev": qev, "bal_score": q_bal,
                "ai_ranks": (i + 1, j + 1), "mkt_ranks": (mi, mj), "odds_pair": (oi, oj),
            })
            all_qpl.append({
                "pair": pair_s, "label": lbl, "prob": round(qpp * 100.0, 1),
                "odds": qpo, "fair_odds": fair_qp, "ev": qpev, "bal_score": qp_bal,
                "ai_ranks": (i + 1, j + 1), "mkt_ranks": (mi, mj), "odds_pair": (oi, oj),
            })

    # 1) 市場共識連贏 & 位置Q（最高命中率且符合市場前4熱）
    mkt_qin = sorted(
        [x for x in all_qin if max(x["mkt_ranks"]) <= 5 and max(x["ai_ranks"]) <= 4],
        key=lambda x: x["prob"], reverse=True
    )[:2] or sorted(all_qin, key=lambda x: x["prob"], reverse=True)[:2]

    mkt_qpl = sorted(
        [x for x in all_qpl if max(x["mkt_ranks"]) <= 5 and max(x["ai_ranks"]) <= 4],
        key=lambda x: x["prob"], reverse=True
    )[:3] or sorted(all_qpl, key=lambda x: x["prob"], reverse=True)[:3]

    # 2) 黃金平衡連贏 & 位置Q（命中率與 EV 雙贏，排除太低機率或太爛賠率）
    bal_qin = sorted(
        [x for x in all_qin if x["prob"] >= 4.5 and (x["ev"] is None or x["ev"] >= 0.85)],
        key=lambda x: x["bal_score"], reverse=True
    )[:3] or sorted(all_qin, key=lambda x: x["bal_score"], reverse=True)[:3]

    bal_qpl = sorted(
        [x for x in all_qpl if x["prob"] >= 14.0 and (x["ev"] is None or x["ev"] >= 0.88)],
        key=lambda x: x["bal_score"], reverse=True
    )[:3] or sorted(all_qpl, key=lambda x: x["bal_score"], reverse=True)[:3]

    # 3) 高 EV 連贏 & 位置Q 狙擊
    hev_qin = sorted(
        [x for x in all_qin if x["ev"] is not None and x["ev"] >= 1.05 and x["prob"] >= 2.5 and (x["odds"] or 0) <= 120],
        key=lambda x: x["ev"], reverse=True
    )[:3]
    hev_qpl = sorted(
        [x for x in all_qpl if x["ev"] is not None and x["ev"] >= 1.05 and x["prob"] >= 8.0 and (x["odds"] or 0) <= 60],
        key=lambda x: x["ev"], reverse=True
    )[:3]

    # ---------- C. 位置Q 四大專屬打法矩陣 ----------
    # 1. 保本鐵膽位置Q：最高雙雙入圍機率
    qpl_safe = sorted(all_qpl, key=lambda x: x["prob"], reverse=True)[:2]
    # 2. 黃金平衡位置Q：bal_qpl
    qpl_balanced = bal_qpl[:3]
    # 3. 刀仔鋸大樹（冷配熱位置Q）：AI 前2穩膽 × 中冷伏兵（AI #4~#8 或 賠率 >= 7倍）
    qpl_upset_anchor = sorted(
        [
            x for x in all_qpl
            if min(x["ai_ranks"]) <= 2
            and (max(x["ai_ranks"]) >= 4 or max(x["odds_pair"]) >= 7.5)
            and x["prob"] >= 9.0
            and (x["ev"] is None or x["ev"] >= 0.92)
        ],
        key=lambda x: (x["ev"] if x["ev"] is not None else 1.0) * (x["prob"] ** 0.45),
        reverse=True,
    )[:3]
    # 4. 雙冷門高倍位置Q：兩匹 AI #3~#8 且皆非大熱門（賠率 >= 6.5倍 或 AI #3以後）互拖
    qpl_double_longshot = sorted(
        [
            x for x in all_qpl
            if min(x["ai_ranks"]) >= 3
            and min(x["odds_pair"]) >= 6.0
            and x["prob"] >= 6.5
            and (x["ev"] is None or x["ev"] >= 1.00)
        ],
        key=lambda x: (x["ev"] if x["ev"] is not None else 1.0) * (x["prob"] ** 0.35),
        reverse=True,
    )[:2]

    # ---------- D. 複式膽拖 & 多重彩結構 ----------
    h1, h2, h3 = sorted_runners[0], sorted_runners[1], sorted_runners[2]
    h4 = sorted_runners[3] if n >= 4 else None
    h5 = sorted_runners[4] if n >= 5 else None
    h6 = sorted_runners[5] if n >= 6 else None
    legs_4 = [x for x in [h2, h3, h4, h5] if x]
    legs_box = [x for x in [h1, h2, h3, h4, h5] if x]
    legs_tri = [x for x in [h3, h4, h5, h6] if x]

    multi_leg = {
        "qin_banker": f"{_r_tag(h1)} 單膽 ➔ 拖 " + "、".join(_r_tag(x) for x in legs_4[:3]),
        "qpl_banker": f"{_r_tag(h1)} 位置Q膽 ➔ 拖 " + "、".join(_r_tag(x) for x in legs_4[:4]),
        "trio_double_banker": f"雙膽 ({h1['horse_no']}) {h1['name']} + ({h2['horse_no']}) {h2['name']} ➔ 拖 " + "、".join(f"({x['horse_no']}){x['name']}" for x in legs_tri[:4]),
        "quartet_box": "、".join(f"({x['horse_no']}){x['name']}" for x in legs_box) + "（5匹複式四連環／三重彩）",
    }

    def _strip(lst):
        return [{k: v for k, v in x.items() if k not in ("bal_score", "ai_ranks", "mkt_ranks", "odds_pair")} for x in lst]

    return {
        "market_consensus": {
            "singles": mkt_singles[:2],
            "qin": _strip(mkt_qin),
            "qpl": _strip(mkt_qpl),
        },
        "balanced": {
            "singles": bal_singles[:2],
            "qin": _strip(bal_qin),
            "qpl": _strip(bal_qpl),
        },
        "high_ev": {
            "singles": hev_singles[:2],
            "qin": _strip(hev_qin),
            "qpl": _strip(hev_qpl),
        },
        "qpl_matrix": {
            "safe": _strip(qpl_safe),
            "balanced": _strip(qpl_balanced),
            "upset_anchor": _strip(qpl_upset_anchor),
            "double_longshot": _strip(qpl_double_longshot),
        },
        "multi_leg": multi_leg,
    }


def _build_meeting_bet_highlights(races_out):
    """彙整全日跨場次精華投注榜（每種風格挑出全日最佳 Top 3 + 位置Q 2串1過關）"""
    unrun = [rc for rc in races_out if not rc.get("live_result")]
    pool = unrun if unrun else races_out
    best_balanced_win, best_high_ev, best_qpl_safe, best_qpl_bal, best_qpl_upset = [], [], [], [], []

    for rc in pool:
        rec = rc.get("recommendations") or {}
        r_lbl = f"R{rc['race_no']}"
        for s in (rec.get("balanced") or {}).get("singles") or []:
            best_balanced_win.append({**s, "race_no": rc["race_no"], "race_lbl": r_lbl, "title": rc["title"]})
        for s in (rec.get("high_ev") or {}).get("singles") or []:
            best_high_ev.append({**s, "race_no": rc["race_no"], "race_lbl": r_lbl, "title": rc["title"]})
        qm = rec.get("qpl_matrix") or {}
        for x in qm.get("safe") or []:
            best_qpl_safe.append({**x, "race_no": rc["race_no"], "race_lbl": r_lbl})
        for x in qm.get("balanced") or []:
            best_qpl_bal.append({**x, "race_no": rc["race_no"], "race_lbl": r_lbl})
        for x in qm.get("upset_anchor") or []:
            best_qpl_upset.append({**x, "race_no": rc["race_no"], "race_lbl": r_lbl})

    best_balanced_win.sort(key=lambda x: x.get("b_score", 0), reverse=True)
    best_high_ev.sort(key=lambda x: float(x.get("ev") or 0), reverse=True)
    best_qpl_safe.sort(key=lambda x: x.get("prob", 0), reverse=True)
    best_qpl_bal.sort(key=lambda x: (x.get("prob", 0) ** 0.65) * (max(float(x.get("ev") or 1.0), 0.6) ** 1.2), reverse=True)
    best_qpl_upset.sort(key=lambda x: float(x.get("ev") or 1.0) * (x.get("prob", 0) ** 0.4), reverse=True)

    # 位置Q 2串1（挑不同場次的 Top 2 穩健位置Q）
    qpl_parlay = None
    picked_races = set()
    legs = []
    for x in best_qpl_safe:
        if x["race_no"] not in picked_races:
            picked_races.add(x["race_no"])
            legs.append(x)
            if len(legs) == 2:
                break
    if len(legs) == 2:
        joint_p = (legs[0]["prob"] / 100.0) * (legs[1]["prob"] / 100.0) * 100.0
        est_odds = (legs[0]["odds"] * legs[1]["odds"]) if (legs[0].get("odds") and legs[1].get("odds")) else None
        qpl_parlay = {
            "legs": f"{legs[0]['race_lbl']} 位置Q [{legs[0]['pair']}] ✕ {legs[1]['race_lbl']} 位置Q [{legs[1]['pair']}]",
            "detail": f"{legs[0]['label']} ✕ {legs[1]['label']}",
            "joint_prob": round(joint_p, 1),
            "est_odds": round(est_odds, 1) if est_odds else None,
        }

    return {
        "balanced_singles": best_balanced_win[:4],
        "high_ev_singles": best_high_ev[:4],
        "qpl_safe_top": best_qpl_safe[:4],
        "qpl_balanced_top": best_qpl_bal[:4],
        "qpl_upset_top": best_qpl_upset[:4],
        "qpl_parlay": qpl_parlay,
    }


def _build_2d_pace_map(sorted_runners, field_size, is_jp=False):
    """建構視覺化 2D 步速與檔位推演沙盤數據（橫軸：領放 0 ➔ 後追 100；縱軸：內欄 0 ➔ 外疊 100）"""
    fs = max(int(field_size), 8)
    pts = []
    n_leaders = 0
    for r in sorted_runners:
        ep = float(r.get('pred_ep', fs * 0.5))
        dr = float(r.get('horse_no') if is_jp else r.get('draw', 7))
        if ep <= max(3.5, fs * 0.26):
            n_leaders += 1
            style = "領放"
        elif ep <= fs * 0.48:
            style = "跟前"
        elif ep <= fs * 0.72:
            style = "居中"
        else:
            style = "後追"

        px = float(np.clip((ep - 1.0) / max(fs - 1.0, 1.0) * 86.0 + 7.0, 6.0, 94.0))
        py = float(np.clip((dr - 1.0) / max(fs - 1.0, 1.0) * 82.0 + 9.0, 8.0, 92.0))
        pts.append({
            "horse_no": r["horse_no"],
            "waku": r.get("waku"),
            "name": r["name"],
            "rank": r["rank"],
            "draw": int(dr),
            "ep": round(ep, 1),
            "style": style,
            "x": round(px, 1),
            "y": round(py, 1),
        })

    if n_leaders <= 1:
        regime = f"🐢 預期慢步速（前領馬僅 {n_leaders} 匹）· 單騎領放或跟前省位馬大賺"
    elif n_leaders >= 4:
        regime = f"🔥 預期快步速互燒（前領快馬達 {n_leaders} 匹）· 利好居中與直路後追收割"
    else:
        regime = f"⚖️ 預期標準均速（前領馬 {n_leaders} 匹）· 好位跟跑與實力馬公平競逐"

    return {"n_leaders": n_leaders, "regime": regime, "points": pts}


def _evaluate_race_scorecard(sorted_runners, live_res_entry):
    """對照官方賽果與 AI 賽前預測排名，計算單場命中徽章"""
    if not live_res_entry or not live_res_entry.get("top4"):
        return None
    top4 = live_res_entry["top4"]
    winner = next((x for x in top4 if x["pos"] == 1), None)
    second = next((x for x in top4 if x["pos"] == 2), None)
    third = next((x for x in top4 if x["pos"] == 3), None)
    if not winner:
        return None

    ai_top1_no = sorted_runners[0]["horse_no"]
    ai_top3_nos = [r["horse_no"] for r in sorted_runners[:3]]
    ai_top4_nos = [r["horse_no"] for r in sorted_runners[:4]]
    ai_rank_map = {r["horse_no"]: r["rank"] for r in sorted_runners}

    hit_win = (winner["horse_no"] == ai_top1_no)
    hit_top3_win = (winner["horse_no"] in ai_top3_nos)
    hit_quinella = bool(
        second is not None
        and (
            (winner["horse_no"] == ai_top1_no and second["horse_no"] in ai_top4_nos)
            or (second["horse_no"] == ai_top1_no and winner["horse_no"] in ai_top4_nos)
        )
    )
    return {
        "top4": top4,
        "winner_no": winner["horse_no"],
        "winner_name": winner.get("name") or winner.get("name_jp") or f"#{winner['horse_no']}",
        "winner_odds": winner.get("win_odds"),
        "winner_ai_rank": ai_rank_map.get(winner["horse_no"], 99),
        "second_str": f"({second['horse_no']}){second.get('name') or second.get('name_jp','')}" if second else "",
        "third_str": f"({third['horse_no']}){third.get('name') or third.get('name_jp','')}" if third else "",
        "hit_win": hit_win,
        "hit_top3_win": hit_top3_win,
        "hit_quinella": hit_quinella,
    }


def _build_meeting_parlays(races_out):
    """跨場次過關組合優化器：自動挑選尚未開跑（或全日）最具信心與正期望值的 2串1 / 3串1 過關重心！"""
    unrun = [rc for rc in races_out if not rc.get("live_result")]
    pool_races = unrun if len(unrun) >= 2 else races_out
    if len(pool_races) < 2:
        return []

    scored_legs = []
    for rc in pool_races:
        h1 = rc["runners"][0]
        # 綜合信心分數：勝率優勢 + EV 合理性
        ev_factor = min(1.25, max(0.80, h1["ev"])) if h1.get("ev") else 1.0
        conf = h1["win_prob"] * ev_factor
        scored_legs.append({
            "race_no": rc["race_no"],
            "horse_no": h1["horse_no"],
            "name": h1["name"],
            "win_prob": h1["win_prob"],
            "place_prob": h1["place_prob"],
            "live_odds": h1.get("live_odds"),
            "live_pla_odds": h1.get("live_pla_odds"),
            "conf": conf,
        })

    scored_legs.sort(key=lambda x: x["conf"], reverse=True)
    parlays = []
    top2 = sorted(scored_legs[:2], key=lambda x: x["race_no"])
    p2_win = top2[0]["win_prob"] * top2[1]["win_prob"] * 100.0
    parlays.append({
        "type": "🔥 高信心獨贏/位置 2串1",
        "legs": " ✕ ".join([f"R{x['race_no']} ({x['horse_no']}){x['name']}" for x in top2]),
        "note": f"雙關連勝率 {p2_win:.1f}% · 雙關全入位率 {(top2[0]['place_prob']*top2[1]['place_prob']*100):.1f}%",
    })
    if len(scored_legs) >= 3:
        top3 = sorted(scored_legs[:3], key=lambda x: x["race_no"])
        p3_pla = top3[0]["place_prob"] * top3[1]["place_prob"] * top3[2]["place_prob"] * 100.0
        parlays.append({
            "type": "🛡️ 穩健位置過關 3串1",
            "legs": " ✕ ".join([f"R{x['race_no']} ({x['horse_no']}){x['name']}" for x in top3]),
            "note": f"三關全入位率 {p3_pla:.1f}%（適合穩健倍增策略）",
        })
    return parlays


def api_get_status():
    hk = {
        "latest_date": "--", "top1": "0.0", "top3": "0.0",
        "hybrid_top1": "--", "hybrid_top3": "--",
        "kelly_roi": "--", "kelly_max_dd": "--", "kelly_bets": 0,
        "equity_curve": [], "feat_cnt": len(FEATURE_COLS),
    }
    if os.path.exists(CLEAN_DB_PATH):
        try:
            df = pd.read_csv(CLEAN_DB_PATH, usecols=['日期'], low_memory=False)
            vd = df['日期'].dropna()
            if not vd.empty:
                hk["latest_date"] = str(vd.max())
        except Exception:
            pass
    if os.path.exists(MODEL_BUNDLE_PATH):
        try:
            b = load_model_bundle()
            vm = b.get('val_metrics', {})
            hk["top1"] = f"{vm.get('top1', 0)*100:.1f}"
            hk["top3"] = f"{vm.get('top3', 0)*100:.1f}"
            hk["feat_cnt"] = len(b.get('feature_cols', FEATURE_COLS))
            if 'hybrid_top1' in vm:
                hk["hybrid_top1"] = f"{vm['hybrid_top1']*100:.1f}"
                hk["hybrid_top3"] = f"{vm['hybrid_top3']*100:.1f}"
                hk["kelly_roi"] = f"{vm.get('kelly_roi_pct', 0.0):+.1f}%"
                hk["kelly_max_dd"] = f"{vm.get('kelly_max_dd_pct', 0.0):.1f}%"
                hk["kelly_bets"] = int(vm.get('kelly_bets', 0))
                hk["equity_curve"] = vm.get('equity_curve', [])
        except Exception:
            pass

    jp = {"races": 0, "g1_cnt": 0, "g1_top1": "0.0", "g1_roi": "+0.0%", "feat_cnt": len(JRA_FEATURE_COLS)}
    if os.path.exists(JRA_DB_PATH):
        try:
            jdf = pd.read_csv(JRA_DB_PATH, usecols=['race_id', '級別'], dtype={'race_id': str}, low_memory=False)
            jp["races"] = int(jdf['race_id'].nunique())
            jp["g1_cnt"] = int(jdf[jdf['級別'] == 'G1']['race_id'].nunique())
        except Exception:
            pass
    if os.path.exists(JRA_BUNDLE_PATH):
        try:
            jb = load_jra_bundle()
            g1m = jb.get('val_metrics_g1') or jb.get('val_g1_metrics') or {}
            jp["g1_top1"] = f"{g1m.get('top1', 0)*100:.1f}"
            jp["g1_roi"] = f"{g1m.get('roi', 0):+.1f}%"
            jp["feat_cnt"] = len(jb.get('feature_cols', JRA_FEATURE_COLS))
        except Exception:
            pass

    return {"hk": hk, "jp": jp}


def api_get_weights():
    def extract(bundle, default_cols):
        r = bundle['ranker']
        c = bundle.get('classifier')
        w_r = float(bundle.get('w_rank', 0.55))
        w_c = float(bundle.get('w_cls', 1.0 - w_r))
        cols = bundle.get('feature_cols', default_cols)
        imp_r = r.feature_importances_
        if c is not None and len(c.feature_importances_) == len(imp_r):
            imp = (w_r * imp_r + w_c * c.feature_importances_) / max(w_r + w_c, 1e-6)
        else:
            imp = imp_r
        items = [{"name": str(cols[i]), "weight": float(imp[i])} for i in range(min(len(cols), len(imp)))]
        items.sort(key=lambda x: x["weight"], reverse=True)
        return items

    hk_items, jp_items = [], []
    try:
        hk_items = extract(load_model_bundle(), FEATURE_COLS)
    except Exception:
        pass
    try:
        jp_items = extract(load_jra_bundle(), JRA_FEATURE_COLS)
    except Exception:
        pass
    return {"hk": hk_items, "jp": jp_items}


def api_predict_hk(date_str, ignore_jockey=False, market_weight=0.15, apply_bias=False):
    session = create_http_session(12)
    now_ts = time.time()
    cached_c = _MEM_CACHE["hk_cards"].get(date_str)
    if cached_c and (now_ts - cached_c[0] < 180):
        venue, all_cards = cached_c[1], cached_c[2]
    else:
        venue = _detect_hk_venue(date_str, session)
        if not venue:
            return {"ok": False, "error": f"找不到 {date_str} 的香港賽馬排位表", "races": []}

        def _fetch_one_card(r_no):
            u = f"https://racing.hkjc.com/racing/information/Chinese/Racing/RaceCard.aspx?RaceDate={date_str}&Racecourse={venue}&RaceNo={r_no}"
            try:
                res = session.get(u, timeout=8)
                meta, runners = parse_racecard_page(res.text, date_str, venue, r_no)
                if meta is not None and runners:
                    return (r_no, meta, runners)
            except Exception:
                pass
            return None

        fetched = []
        with ThreadPoolExecutor(max_workers=6) as ex:
            for item in ex.map(_fetch_one_card, range(1, 13)):
                if item is not None:
                    fetched.append(item)
        fetched.sort(key=lambda x: x[0])
        all_cards = [(m, r) for _, m, r in fetched]
        if not all_cards:
            return {"ok": False, "error": f"{date_str} [{venue}] 排位表尚未公佈", "races": []}
        _MEM_CACHE["hk_cards"][date_str] = (now_ts, venue, all_cards)

    bundle, snapshot = _get_cached_hk_models()
    place_gamma = float(bundle.get('place_gamma', 0.81))
    mw = float(np.clip(market_weight, 0.0, 0.55))
    b_alpha = round(1.0 - mw, 2)
    b_beta = round(mw, 2)

    snapshot = enrich_missing_runners_on_the_fly(session, all_cards, snapshot)
    live_odds = fetch_live_hkjc_odds(date_str, venue, session=session)
    exotic_pools = fetch_live_exotic_pools(date_str, venue, session=session)
    live_results = fetch_hkjc_live_results(date_str, venue, session=session)
    track_bias = analyze_live_track_bias(live_results, all_cards, snapshot)
    if _MEM_CACHE["hk_trials"] is None or (now_ts - _MEM_CACHE["hk_trials_ts"] > 900):
        _MEM_CACHE["hk_trials"] = fetch_hkjc_recent_barrier_trials(session=session, max_days=8)
        _MEM_CACHE["hk_trials_ts"] = now_ts
    trial_map = _MEM_CACHE["hk_trials"] or {}

    races_out = []
    sc_done, sc_win, sc_top3, sc_qin = 0, 0, 0, 0

    for meta, runners in all_cards:
        r_no = meta['race_no']
        is_completed = r_no in live_results
        X_race = build_race_feature_matrix(runners, meta, snapshot, ignore_jockey=ignore_jockey)
        if mw <= 0.001 and '近仗市場預期實力' in X_race.columns:
            m_col = X_race['近仗市場預期實力']
            X_race = X_race.copy()
            X_race['近仗市場預期實力'] = m_col * 0.40 + float(m_col.mean()) * 0.60

        ai_win_probs, ai_place_probs, _ = predict_race_probabilities(bundle, X_race)
        ai_win_probs, ai_place_probs, trial_details = apply_barrier_trial_adjustment(
            ai_win_probs, runners, snapshot, trial_map, meta['date_dt'], place_gamma=place_gamma
        )
        shap_list = explain_race_predictions(bundle, X_race, top_k=4)
        for idx_s, td in enumerate(trial_details):
            if td is not None and idx_s < len(shap_list) and abs(td.get('impact', 0.0)) >= 0.035:
                entry_t = {
                    'feature': f"近期試閘表現 ({td['label']})",
                    'impact': round(float(td['impact']) * 2.2, 3),
                    'raw': td['comment'][:18] if td.get('comment') else td['label'],
                }
                if td['impact'] > 0:
                    shap_list[idx_s]['pros'] = sorted(shap_list[idx_s]['pros'] + [entry_t], key=lambda x: x['impact'], reverse=True)[:4]
                else:
                    shap_list[idx_s]['cons'] = sorted(shap_list[idx_s]['cons'] + [entry_t], key=lambda x: x['impact'])[:4]
        radar_list = _compute_race_radar_scores(X_race, trial_details=trial_details, is_jp=False)
        r_odds = live_odds.get(r_no, {})

        live_w_list = [r_odds.get(r['horse_no'], {}).get('win') for r in runners]
        live_d_list = [r_odds.get(r['horse_no'], {}).get('drop', 0.0) for r in runners]

        benter_active = False
        if mw > 0.001:
            hyb_win, hyb_pla, p_mkt = blend_ai_and_market_probs(
                ai_win_probs, live_w_list, live_drops=live_d_list,
                alpha_ai=b_alpha, beta_mkt=b_beta, gamma_drop=0.04, place_gamma=place_gamma
            )
            if p_mkt is not None:
                benter_active = True
                eff_win_probs, eff_place_probs = hyb_win, hyb_pla
            else:
                eff_win_probs, eff_place_probs = ai_win_probs, ai_place_probs
        else:
            eff_win_probs, eff_place_probs = ai_win_probs, ai_place_probs

        # 對尚未開跑場次，若使用者開啟『套用今日偏差微調』且當日偏差顯著，進行溫和修正
        bias_applied = False
        if apply_bias and not is_completed and track_bias.get("active"):
            eff_win_probs, eff_place_probs = apply_live_track_bias_adjustment(
                eff_win_probs, runners, snapshot, track_bias, place_gamma=place_gamma
            )
            bias_applied = True

        r_list = []
        for idx, r in enumerate(runners):
            h_no = r['horse_no']
            hid = str(r.get('horse_id') or '')
            mem = snapshot['horses'].get(hid)
            pred_ep = float(mem['pred_ep']) if mem is not None else 6.5
            j_up = float(X_race.iloc[idx]['騎師強配升級度']) if '騎師強配升級度' in X_race.columns else 0.0

            wp = float(eff_win_probs[idx])
            ai_wp = float(ai_win_probs[idx])
            pp = float(eff_place_probs[idx])
            od_info = r_odds.get(h_no, {})
            mkt_w = od_info.get('win')
            mkt_p = od_info.get('pla')
            drop_v = float(od_info.get('drop') or 0.0)
            ev = round(wp * mkt_w, 2) if mkt_w is not None else None
            pla_ev = round(pp * mkt_p, 2) if mkt_p is not None else None
            kelly_pct = compute_kelly_stake(wp, mkt_w, fraction=0.25, max_stake=0.04, min_ev=1.06)
            eff_r = int(round(float(X_race.iloc[idx]['有效評分'])))
            is_overseas = bool((r.get('local_rating') is None and r.get('intl_rating') is not None) or (hid and not hid.upper().startswith('HK_')))
            star = "*" if is_overseas else ""
            claim = f"(-{int(r['jockey_claim'])})" if r.get('jockey_claim', 0) > 0 else ""

            dist_b = int(round(float(meta['distance']) / 200.0) * 200)
            hsv_r, hsv_3 = (snapshot.get('hsv') or {}).get((hid, meta['venue_surface']), (0.0, 0.0))
            hd_r, hd_3 = (snapshot.get('hd') or {}).get((hid, dist_b), (0.0, 0.0))
            hg_r, hg_3 = (snapshot.get('hg') or {}).get((hid, meta.get('going_bucket', 'GOOD')), (0.0, 0.0))

            r_list.append({
                "horse_no": h_no,
                "horse_id": hid,
                "name": r['horse_name'],
                "jockey": r['jockey'] + claim,
                "trainer": r.get('trainer', ''),
                "draw": r['draw'],
                "weight": float(r['weight']),
                "body_weight": r.get('body_weight'),
                "gear": r.get('gear', ''),
                "form6": r.get('form6', ''),
                "best_time": r.get('best_time', ''),
                "rest_days": r.get('rest_days'),
                "local_rating": r.get('local_rating'),
                "intl_rating": r.get('intl_rating'),
                "is_overseas": is_overseas,
                "rating": f"{eff_r}{star}",
                "career": {
                    "runs": int(mem['runs']) if mem else 0,
                    "wins": int(mem['wins']) if mem else 0,
                    "top3": int(mem['top3']) if mem else 0,
                    "ema_sz": round(float(mem['ema_sz']), 2) if mem else None,
                    "best5_sz": round(float(mem['best5_sz']), 2) if mem else None,
                    "ema_kick": round(float(mem['ema_kick']), 2) if mem else None,
                    "last_jockey": mem.get('last_jockey', '') if mem else '',
                },
                "suitability": {
                    "track_runs": int(hsv_r), "track_top3": int(hsv_3),
                    "dist_runs": int(hd_r), "dist_top3": int(hd_3),
                    "going_runs": int(hg_r), "going_top3": int(hg_3),
                },
                "pred_ep": pred_ep,
                "jockey_upgrade": round(j_up, 3),
                "strong_jockey_up": bool(j_up >= 0.045),
                "win_prob": wp,
                "ai_win_prob": ai_wp,
                "place_prob": pp,
                "fair_odds": round(min(99.0, 1.0 / max(wp, 0.005)), 1),
                "live_odds": mkt_w,
                "live_pla_odds": mkt_p,
                "odds_drop": drop_v,
                "ev": ev,
                "place_ev": pla_ev,
                "kelly_pct": kelly_pct,
                "trial": trial_details[idx] if idx < len(trial_details) else None,
                "radar": radar_list[idx] if idx < len(radar_list) else None,
                "shap": shap_list[idx] if idx < len(shap_list) else {"pros": [], "cons": []},
            })

        r_list.sort(key=lambda x: x['win_prob'], reverse=True)
        for i, item in enumerate(r_list, 1):
            item["rank"] = i
            d_mag = abs(item["odds_drop"]) if item["odds_drop"] < 0 else (item["odds_drop"] if item["odds_drop"] >= 15.0 else 0.0)
            item["smart_money"] = bool(d_mag >= 15.0 and i <= 4)

        r_exotic = exotic_pools.get(r_no, {})
        exotic_ev = scan_top_exotic_ev_pairs(
            r_list, r_exotic.get("QIN", {}), r_exotic.get("QPL", {}), gamma=place_gamma, top_k=3
        )
        race_recs = _build_race_betting_recommendations(
            r_list, qin_pool=r_exotic.get("QIN", {}), qpl_pool=r_exotic.get("QPL", {}), place_gamma=place_gamma
        )
        pace_map = _build_2d_pace_map(r_list, len(runners), is_jp=False)
        sc_info = _evaluate_race_scorecard(r_list, live_results.get(r_no))
        if sc_info:
            sc_done += 1
            if sc_info["hit_win"]:
                sc_win += 1
            if sc_info["hit_top3_win"]:
                sc_top3 += 1
            if sc_info["hit_quinella"]:
                sc_qin += 1

        surf_lbl = {'ST_TURF': '沙田草地', 'ST_AWT': '沙田全天候泥地', 'HV_TURF': '跑馬地草地'}.get(meta['venue_surface'], meta['venue_surface'])
        if meta['venue_surface'] != 'ST_AWT' and meta.get('rail_code'):
            surf_lbl = f"{surf_lbl} ({meta['rail_code']}道)"
        title = f"第 {r_no} 場" + (f" · {meta['race_title']}" if meta.get('race_title') else "")
        races_out.append({
            "race_no": r_no,
            "venue": venue,
            "date": date_str,
            "title": title,
            "is_g1": bool(meta.get('is_intl_g1')),
            "is_dirt": meta['venue_surface'] == 'ST_AWT',
            "surface_label": surf_lbl,
            "going": meta.get('going') or '待公佈',
            "going_bucket": meta.get('going_bucket', 'GOOD'),
            "distance": meta['distance'],
            "class_label": f"班次 {meta['class_code']}",
            "benter_active": benter_active,
            "bias_applied": bias_applied,
            "market_weight": mw,
            "runners": r_list,
            "pace_map": pace_map,
            "exotic_ev": exotic_ev,
            "recommendations": race_recs,
            "live_result": sc_info,
            "strategy": _build_strategy_summary(r_list, place_gamma=place_gamma),
        })

    parlays = _build_meeting_parlays(races_out)
    bet_highlights = _build_meeting_bet_highlights(races_out)
    scorecard = {
        "total_races": len(races_out),
        "completed": sc_done,
        "win_hits": sc_win,
        "top3_hits": sc_top3,
        "quinella_hits": sc_qin,
    }
    return {
        "ok": True,
        "venue": venue,
        "scorecard": scorecard,
        "track_bias": track_bias,
        "parlays": parlays,
        "bet_highlights": bet_highlights,
        "races": races_out,
    }


def api_predict_jp(date_str, race_id_raw="", ignore_jockey=False, market_weight=0.15):
    bundle, snapshot = _get_cached_jp_models()
    session = create_jra_session(4)
    place_gamma = float(bundle.get('place_gamma', 0.81))
    mw = float(np.clip(market_weight, 0.0, 0.55))
    b_alpha = round(1.0 - mw, 2)
    b_beta = round(mw, 2)

    rids = []
    discover_err = None
    if race_id_raw:
        m = re.search(r'(\d{10,12})', race_id_raw)
        if m:
            raw_id = m.group(1)
            rids = ["20" + raw_id if len(raw_id) == 10 else raw_id]
    if not rids:
        rids, discover_err = discover_jra_feature_races_with_status(session, date_str)

    par_maps = snapshot.get('par_maps', {})
    fetched_races = []
    for idx_rid, rid in enumerate(rids):
        if idx_rid > 0:
            time.sleep(1.5)
        meta, runners = fetch_jra_shutuba_past(rid, par_maps, session=session)
        if meta is not None and len(runners) >= 4:
            meta['source'] = 'netkeiba'
            meta['zh_synced'] = try_map_hkjc_simulcast_zh_names(meta, runners, session=session)
            fetched_races.append((meta, runners))

    # 【第二備援源：Yahoo スポーツナビ競馬】涵蓋全年 G1/G2/G3（含無馬會轉播日），提供即時馬體重、馬場狀態與 JRA 賠率！
    if not fetched_races:
        y_rids = rids if rids else discover_yahoo_keiba_races_by_date(date_str, session=session)
        for y_rid in y_rids:
            meta, runners = fetch_jra_denma_from_yahoo(y_rid, session=session)
            if meta is not None and len(runners) >= 4:
                meta['zh_synced'] = try_map_hkjc_simulcast_zh_names(meta, runners, session=session)
                fetched_races.append((meta, runners))

    # 【第三備援源：香港馬會越洋轉播 GraphQL】
    if not fetched_races and not race_id_raw:
        fb_races = fetch_jra_races_from_hkjc_simulcast(date_str, session=session)
        for meta, runners in fb_races:
            meta['zh_synced'] = sum(1 for r in runners if r.get('horse_name_zh'))
            fetched_races.append((meta, runners))

    if not fetched_races:
        err_txt = discover_err if discover_err else f"{date_str} 沒有找到已公佈的 JRA 重賞/主賽出馬表"
        return {"ok": False, "error": err_txt, "races": []}

    races_out = []
    for idx_r, (meta, runners) in enumerate(fetched_races, 1):
        X_race = build_jra_feature_matrix(runners, meta, snapshot, ignore_jockey=ignore_jockey)
        if mw <= 0.001 and '近仗市場預期實力' in X_race.columns:
            m_col = X_race['近仗市場預期實力']
            X_race = X_race.copy()
            X_race['近仗市場預期實力'] = m_col * 0.40 + float(m_col.mean()) * 0.60

        ai_win_probs, ai_place_probs, _ = predict_jra_probabilities(bundle, X_race)
        shap_list = explain_jra_predictions(bundle, X_race, top_k=4)
        jp_radar_list = _compute_race_radar_scores(X_race, is_jp=True)

        live_w_list = [r.get('live_odds') for r in runners]
        benter_active = False
        if mw > 0.001:
            hyb_win, hyb_pla, p_mkt = blend_ai_and_market_probs(
                ai_win_probs, live_w_list, alpha_ai=b_alpha, beta_mkt=b_beta, gamma_drop=0.0, place_gamma=place_gamma
            )
            if p_mkt is not None:
                benter_active = True
                eff_win_probs, eff_place_probs = hyb_win, hyb_pla
            else:
                eff_win_probs, eff_place_probs = ai_win_probs, ai_place_probs
        else:
            eff_win_probs, eff_place_probs = ai_win_probs, ai_place_probs

        fs = len(runners)
        r_list = []
        name_by_no = {}
        for idx, r in enumerate(runners):
            wp = float(eff_win_probs[idx])
            ai_wp = float(ai_win_probs[idx])
            pp = float(eff_place_probs[idx])
            mkt = r.get('live_odds')
            ev = round(wp * mkt, 2) if mkt is not None else None
            kelly_pct = compute_kelly_stake(wp, mkt, fraction=0.25, max_stake=0.04, min_ev=1.06)
            hid = str(r.get('horse_id') or '')
            mem = snapshot['horses'].get(hid)
            p5 = r.get('past5') or []
            if p5:
                eps = [x['ep'] for x in p5 if not pd.isna(x['ep'])]
                pred_ep = float(pd.Series(eps).ewm(alpha=0.5, min_periods=1).mean().iloc[-1]) if eps else (mem['pred_ep'] if mem else fs * 0.5)
            elif mem:
                pred_ep = float(mem['pred_ep'])
            else:
                pred_ep = fs * 0.5

            disp_name = r['horse_name_zh'] if r.get('horse_name_zh') else r['horse_name_jp']
            name_by_no[r['horse_no']] = disp_name
            jp_intl = r.get('intl_rating')
            if jp_intl is None:
                for k_name, k_val in JRA_INTL_RATING_PRIORS.items():
                    if k_name and (k_name in str(r.get('horse_name_jp', '')) or k_name in str(r.get('horse_name_zh', ''))):
                        jp_intl = k_val
                        break
            is_jp_overseas = bool((len(hid) >= 6 and hid[4:6] == '19') or (jp_intl is not None and not mem))
            r_list.append({
                "waku": r['waku'],
                "horse_no": r['horse_no'],
                "horse_id": hid,
                "name": disp_name,
                "name_jp": r.get('horse_name_jp', ''),
                "name_zh": r.get('horse_name_zh', ''),
                "jockey": r['jockey_zh'],
                "trainer": r.get('trainer', ''),
                "sex_age": f"{r['sex']}{int(r['age'])}",
                "weight": float(r['weight']),
                "body_weight": r.get('body_weight'),
                "intl_rating": jp_intl,
                "is_overseas": is_jp_overseas,
                "past5": p5[:5],
                "career": {
                    "runs": int(mem['runs']) if mem else 0,
                    "wins": int(mem['wins']) if mem else 0,
                    "top3": int(mem['top3']) if mem else 0,
                    "ema_sz": round(float(mem['ema_sz']), 2) if mem and 'ema_sz' in mem else None,
                    "ema_agari": round(float(mem['ema_agari']), 2) if mem and 'ema_agari' in mem else None,
                },
                "pred_ep": pred_ep,
                "strong_jockey_up": False,
                "agari_z": float(X_race.iloc[idx]['近仗末腳3F_EMA']),
                "win_prob": wp,
                "ai_win_prob": ai_wp,
                "place_prob": pp,
                "fair_odds": round(min(99.0, 1.0 / max(wp, 0.005)), 1),
                "live_odds": mkt,
                "live_pla_odds": None,
                "odds_drop": 0.0,
                "smart_money": False,
                "ev": ev,
                "place_ev": None,
                "kelly_pct": kelly_pct,
                "trial": None,
                "radar": jp_radar_list[idx] if idx < len(jp_radar_list) else None,
                "shap": shap_list[idx] if idx < len(shap_list) else {"pros": [], "cons": []},
            })

        r_list.sort(key=lambda x: x['win_prob'], reverse=True)
        for i, item in enumerate(r_list, 1):
            item["rank"] = i

        pace_map = _build_2d_pace_map(r_list, fs, is_jp=True)

        # 若 Yahoo 備援已有官方賽果，套上繁中馬名並產生開獎戰報
        sc_info = None
        if meta.get("live_result"):
            enriched_t4 = []
            for p in meta["live_result"]:
                enriched_t4.append({
                    "pos": p["pos"],
                    "horse_no": p["horse_no"],
                    "name": name_by_no.get(p["horse_no"], p.get("name_jp", "")),
                    "win_odds": next((x["live_odds"] for x in r_list if x["horse_no"] == p["horse_no"]), None),
                })
            sc_info = _evaluate_race_scorecard(r_list, {"top4": enriched_t4})

        src_map = {
            'netkeiba': 'netkeiba即時',
            'yahoo_keiba': 'Yahoo競馬即時',
            'hkjc_simulcast_fallback': '馬會越洋備援',
        }
        surf_zh = f"{meta['venue']}草地 ({meta['direction']}轉)" if meta['surface'] == '芝' else f"{meta['venue']}泥地 ({meta['direction']}轉)"
        raw_going = str(meta.get('going') or '良')
        jp_going_map = {
            '良': ('良馬場 (快/好)', 'FAST'),
            '稍重': ('稍重 (好/黏)', 'YIELD'),
            '重': ('重馬場 (黏/軟)', 'YIELD'),
            '不良': ('不良 (大爛地)', 'YIELD'),
        }
        jp_going_lbl, jp_going_bkt = jp_going_map.get(raw_going, (f'馬場 {raw_going}', 'GOOD'))
        jp_recs = _build_race_betting_recommendations(r_list, place_gamma=place_gamma)
        races_out.append({
            "race_no": idx_r,
            "venue": meta['venue'],
            "date": date_str,
            "title": meta['race_name_zh'],
            "is_g1": meta['grade'] == 'G1',
            "is_dirt": meta['surface'] != '芝',
            "surface_label": surf_zh,
            "going": jp_going_lbl,
            "going_bucket": jp_going_bkt,
            "distance": meta['distance'],
            "class_label": meta['grade'],
            "zh_synced": meta.get('zh_synced', 0),
            "source_tag": src_map.get(meta.get('source'), 'JRA即時'),
            "benter_active": benter_active,
            "market_weight": mw,
            "runners": r_list,
            "pace_map": pace_map,
            "exotic_ev": {"qin": [], "qpl": []},
            "recommendations": jp_recs,
            "live_result": sc_info,
            "strategy": _build_strategy_summary(r_list, place_gamma=place_gamma),
        })

    return {"ok": True, "bet_highlights": _build_meeting_bet_highlights(races_out), "races": races_out}


def _get_cached_hk_df():
    if not os.path.exists(CLEAN_DB_PATH):
        return None
    mt = os.path.getmtime(CLEAN_DB_PATH)
    if _MEM_CACHE["hk_df"] is None or mt != _MEM_CACHE["hk_df_mtime"]:
        cols = ['日期', '場次', '名次', '馬場/跑道/賽道', '途程', '場地狀況', '賽事班次', '檔位',
                '評分', '騎師', '頭馬距離', '獨贏賠率', '實際負磅', '沿途走位', '完成時間', '排位體重', '配備', '馬匹編號']
        _MEM_CACHE["hk_df"] = pd.read_csv(CLEAN_DB_PATH, usecols=lambda c: c in cols, low_memory=False)
        _MEM_CACHE["hk_df_mtime"] = mt
    return _MEM_CACHE["hk_df"]


def _get_cached_jp_df():
    if not os.path.exists(JRA_DB_PATH):
        return None
    mt = os.path.getmtime(JRA_DB_PATH)
    if _MEM_CACHE["jp_df"] is None or mt != _MEM_CACHE["jp_df_mtime"]:
        _MEM_CACHE["jp_df"] = pd.read_csv(JRA_DB_PATH, dtype={'horse_id': str, 'race_id': str}, low_memory=False)
        _MEM_CACHE["jp_df_mtime"] = mt
    return _MEM_CACHE["jp_df"]


def _scrape_hkjc_horse_profile(horse_id, is_overseas=False):
    """即時抓取香港馬會 Horse.aspx 或 OtherHorse.aspx（海外遠征馬完整血統與各國往績！）"""
    profile = {}
    overseas_runs = []
    official_url = ""
    if not horse_id:
        return profile, overseas_runs, official_url

    sess = create_http_session(4)
    urls = (
        [
            f"https://racing.hkjc.com/racing/information/Chinese/Horse/OtherHorse.aspx?HorseId={horse_id}",
            f"https://racing.hkjc.com/racing/information/Chinese/Horse/Horse.aspx?HorseId={horse_id}",
        ]
        if is_overseas
        else [
            f"https://racing.hkjc.com/racing/information/Chinese/Horse/Horse.aspx?HorseId={horse_id}",
            f"https://racing.hkjc.com/racing/information/Chinese/Horse/OtherHorse.aspx?HorseId={horse_id}",
        ]
    )

    wanted_keys = (
        '出生地', '馬齡', '毛色', '性別', '進口類別', '父系', '母系', '外祖父',
        '練馬師', '馬主', '總獎金', '冠-亞-季-總出賽次數', '國際評分', '現時評分', '代表國家', '國家', '地區',
    )

    for u in urls:
        try:
            r = sess.get(u, timeout=7)
            if r.status_code != 200 or ('父系' not in r.text and '練馬師' not in r.text and '出生地' not in r.text):
                continue
            official_url = u
            soup = BeautifulSoup(r.text, 'lxml')

            # 1. 擷取基本血統與海外資料 key-value 表格
            for tr in soup.find_all('tr'):
                tds = [re.sub(r'\s+', ' ', td.get_text()).strip() for td in tr.find_all(['td', 'th'])]
                if len(tds) >= 3 and tds[1] == ':':
                    k, v = tds[0], tds[2]
                    if any(wk in k for wk in wanted_keys) and v and v not in ('--', '-'):
                        profile[k] = v
                elif len(tds) >= 2:
                    for j in range(0, len(tds) - 1, 2):
                        k = tds[j].rstrip(':：').strip()
                        v = tds[j + 1].lstrip(':：').strip()
                        if any(wk in k for wk in wanted_keys) and v and v not in ('--', '-') and len(v) < 60:
                            profile.setdefault(k, v)

            # 2. 若為 OtherHorse.aspx（海外馬）或頁內含海外往績表格，解析海外賽事戰績
            for tbl in soup.find_all('table'):
                hdr_txt = re.sub(r'\s+', ' ', tbl.get_text())
                if ('日期' in hdr_txt and '途程' in hdr_txt) and ('名次' in hdr_txt or '賽事' in hdr_txt):
                    if any(nt for nt in tbl.find_all('table') if '日期' in nt.get_text()):
                        continue
                    rows = tbl.find_all('tr')
                    col_map = {}
                    start_i = 0
                    for ri, tr in enumerate(rows):
                        cells = [re.sub(r'\s+', '', c.get_text()) for c in tr.find_all(['td', 'th'])]
                        if any('日期' in c for c in cells) and any('途程' in c or '名次' in c for c in cells):
                            for ci, c in enumerate(cells):
                                col_map[c] = ci
                            start_i = ri + 1
                            break
                    if not col_map:
                        continue

                    def _pick(cl, *keys):
                        for k in keys:
                            for ck, ci in col_map.items():
                                if k in ck and ci < len(cl):
                                    return cl[ci]
                        return ""

                    for tr in rows[start_i:]:
                        cl = [re.sub(r'\s+', ' ', c.get_text()).strip() for c in tr.find_all(['td', 'th'])]
                        if len(cl) < 5:
                            continue
                        dt_s = _pick(cl, '日期')
                        if not re.search(r'\d{2,4}[/-]\d{1,2}[/-]\d{1,2}', dt_s):
                            continue
                        overseas_runs.append({
                            "date": dt_s,
                            "venue": _pick(cl, '馬場', '國家', '跑道', '地區') or "海外",
                            "race_name": _pick(cl, '賽事名稱', '賽事', '班次', '級別') or _pick(cl, '場次'),
                            "dist": _pick(cl, '途程'),
                            "going": _pick(cl, '場地狀況', '場地'),
                            "pos": _pick(cl, '名次'),
                            "jockey": _pick(cl, '騎師'),
                            "weight": _pick(cl, '負磅', '實際負磅'),
                            "odds": _pick(cl, '賠率', '獨贏'),
                            "margin": _pick(cl, '頭馬距離', '勝負距離', '完成時間'),
                        })
                        if len(overseas_runs) >= 12:
                            break
                    if overseas_runs:
                        break
            if profile or overseas_runs:
                break
        except Exception:
            continue

    return profile, overseas_runs, official_url


def _scrape_yahoo_jp_horse_profile(horse_id):
    """低壓抓取 Yahoo Sportsnavi 競馬馬匹血統與生涯通算檔案（支援日本本地馬與海外遠征馬）"""
    profile = {}
    extra_runs = []
    if not horse_id or not re.match(r'^\d{8,12}$', str(horse_id)):
        return profile, extra_runs
    url = f"https://sports.yahoo.co.jp/keiba/directory/horse/{horse_id}/"
    try:
        sess = create_jra_session(2)
        r = sess.get(url, timeout=7)
        if r.status_code != 200:
            return profile, extra_runs
        soup = BeautifulSoup(r.text, 'lxml')
        key_map = {
            '父': '父系 (Sire)', '母': '母系 (Dam)', '母父': '外祖父 (BMS)',
            '生年月日': '出生日期', '調教師': '練馬師', '馬主': '馬主',
            '生産者': '生產牧場', '産地': '產地 / 國家', '通算成績': '生涯戰績',
            '獲得賞金': '總獎金', '主な勝鞍': '代表勝仗',
        }
        for dl in soup.find_all('dl'):
            dts = dl.find_all('dt')
            dds = dl.find_all('dd')
            for dt_el, dd_el in zip(dts, dds):
                k = re.sub(r'\s+', '', dt_el.get_text())
                v = re.sub(r'\s+', ' ', dd_el.get_text()).strip()
                if k in key_map and v:
                    profile[key_map[k]] = v
        for tr in soup.find_all('tr'):
            th = tr.find('th')
            td = tr.find('td')
            if th and td:
                k = re.sub(r'\s+', '', th.get_text())
                v = re.sub(r'\s+', ' ', td.get_text()).strip()
                if k in key_map and v and key_map[k] not in profile:
                    profile[key_map[k]] = v
    except Exception:
        pass
    return profile, extra_runs


def api_get_horse_detail(mode, horse_id, name="", is_overseas=False):
    cache_key = (mode, str(horse_id), str(name))
    now_ts = time.time()
    cached = _MEM_CACHE["horse_details"].get(cache_key)
    if cached and (now_ts - cached[0] < 1800):
        return cached[1]

    result = {
        "ok": True,
        "mode": mode,
        "horse_id": horse_id,
        "name": name,
        "is_overseas": bool(is_overseas),
        "profile": {},
        "recent_runs": [],
        "overseas_runs": [],
        "official_links": [],
        "note": "",
    }

    if mode == "hk":
        df = _get_cached_hk_df()
        if df is not None and horse_id:
            sub = df[df['馬匹編號'].astype(str) == str(horse_id)].copy()
            if not sub.empty:
                sub['_dt'] = pd.to_datetime(sub['日期'], errors='coerce')
                sub = sub.sort_values(by=['_dt', '場次'], ascending=[False, False]).head(10)
                for _, row in sub.iterrows():
                    result["recent_runs"].append({
                        "date": str(row.get('日期', '')),
                        "venue": str(row.get('馬場/跑道/賽道', '')),
                        "race_name": f"第{row.get('場次', '')}場 · {row.get('賽事班次', '')}",
                        "dist": f"{row.get('途程', '')}m",
                        "going": str(row.get('場地狀況', '')),
                        "pos": str(row.get('名次', '')),
                        "draw": str(row.get('檔位', '')),
                        "jockey": str(row.get('騎師', '')),
                        "weight": str(row.get('實際負磅', '')),
                        "odds": str(row.get('獨贏賠率', '')),
                        "margin": f"{row.get('頭馬距離', '')} ({row.get('完成時間', '')})",
                    })

        prof, ov_runs, off_url = _scrape_hkjc_horse_profile(horse_id, is_overseas=(is_overseas or not result["recent_runs"]))
        result["profile"] = prof
        if is_overseas or not result["recent_runs"]:
            result["overseas_runs"] = ov_runs
        if off_url:
            result["official_links"].append({"label": "香港馬會官方馬匹檔案 ↗", "url": off_url})
        elif horse_id:
            page = "OtherHorse.aspx" if is_overseas else "Horse.aspx"
            result["official_links"].append({
                "label": "香港馬會官方馬匹檔案 ↗",
                "url": f"https://racing.hkjc.com/racing/information/Chinese/Horse/{page}?HorseId={horse_id}",
            })
        if is_overseas and not result["recent_runs"] and not result["overseas_runs"]:
            result["note"] = "此馬為海外遠征馬，尚未在香港本地出賽；AI 依據其國際評分、海外練騎實力與同場對手強度進行精準校準。"

    elif mode == "jp":
        df = _get_cached_jp_df()
        if df is not None:
            sub = pd.DataFrame()
            if horse_id:
                sub = df[df['horse_id'].astype(str) == str(horse_id)].copy()
            if sub.empty and name:
                sub = df[df['馬名'].astype(str) == str(name)].copy()
            if not sub.empty:
                sub['_dt'] = pd.to_datetime(sub['日期'], errors='coerce')
                sub = sub.sort_values(by='_dt', ascending=False).head(10)
                for _, row in sub.iterrows():
                    result["recent_runs"].append({
                        "date": str(row.get('日期', '')),
                        "venue": f"{row.get('競馬場', '')}{row.get('芝ダ', '')}",
                        "race_name": f"{row.get('賽事名稱', '')} ({row.get('級別', '')})",
                        "dist": f"{row.get('距離', '')}m",
                        "going": str(row.get('馬場狀態', '')),
                        "pos": str(row.get('着順', '')),
                        "draw": f"{row.get('枠番', '')}枠",
                        "jockey": str(row.get('騎手', '')),
                        "weight": f"{row.get('斤量', '')}kg",
                        "odds": f"{row.get('単勝', '')} ({row.get('人気', '')}人氣)",
                        "margin": f"3F {row.get('上り3F', '')} · {row.get('タイム', '')}",
                    })

        prof, _ = _scrape_yahoo_jp_horse_profile(horse_id)
        for k_name, k_val in JRA_INTL_RATING_PRIORS.items():
            if k_name and k_name in str(name):
                prof.setdefault("國際官方評分 (IFHA)", f"{k_val} 分（世界一級賽頂級評分）")
                break
        result["profile"] = prof
        if horse_id and re.match(r'^\d{8,12}$', str(horse_id)):
            result["official_links"].append({"label": "Yahoo 競馬檔案 ↗", "url": f"https://sports.yahoo.co.jp/keiba/directory/horse/{horse_id}/"})
            result["official_links"].append({"label": "netkeiba 馬匹檔案 ↗", "url": f"https://db.netkeiba.com/horse/{horse_id}/"})
        if is_overseas:
            result["note"] = "此馬為海外遠征強馬，AI 已自動導入國際評分 (IFHA/HKJC) 與歐美頂尖練騎戰力校準，避免因缺乏日本本地出賽紀錄而被低估。"

    _MEM_CACHE["horse_details"][cache_key] = (now_ts, result)
    return result


class AppRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, obj, code=200):
        def _clean(v):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return None
            if isinstance(v, dict):
                return {k: _clean(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_clean(val) for val in v]
            if isinstance(v, np.generic):
                return _clean(v.item())
            return v

        body = json.dumps(_clean(obj), ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            with open(UI_HTML_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/status":
            self._send_json(api_get_status())
            return

        if path == "/api/weights":
            self._send_json(api_get_weights())
            return

        if path == "/api/horse_detail":
            mode = (qs.get("mode") or ["hk"])[0]
            hid = (qs.get("horse_id") or [""])[0]
            hname = (qs.get("name") or [""])[0]
            is_ov = (qs.get("is_overseas") or ["0"])[0] == "1"
            try:
                self._send_json(api_get_horse_detail(mode, hid, name=hname, is_overseas=is_ov))
            except Exception as e:
                self._send_json({"ok": False, "error": str(e), "profile": {}, "recent_runs": [], "overseas_runs": []})
            return

        if path == "/api/predict/hk":
            dt = (qs.get("date") or [datetime.now().strftime("%Y/%m/%d")])[0]
            ig = (qs.get("ignore_jockey") or ["0"])[0] == "1"
            ab = (qs.get("apply_bias") or ["0"])[0] == "1"
            mw_raw = (qs.get("market_w") or [None])[0]
            try:
                mw = float(mw_raw) if mw_raw is not None else 0.15
            except ValueError:
                mw = 0.15
            try:
                self._send_json(api_predict_hk(dt, ignore_jockey=ig, market_weight=mw, apply_bias=ab))
            except Exception as e:
                self._send_json({"ok": False, "error": str(e), "races": []})
            return

        if path == "/api/predict/jp":
            dt = (qs.get("date") or [datetime.now().strftime("%Y/%m/%d")])[0]
            rid = (qs.get("race_id") or [""])[0]
            ig = (qs.get("ignore_jockey") or ["0"])[0] == "1"
            mw_raw = (qs.get("market_w") or [None])[0]
            try:
                mw = float(mw_raw) if mw_raw is not None else 0.15
            except ValueError:
                mw = 0.15
            try:
                self._send_json(api_predict_jp(dt, race_id_raw=rid, ignore_jockey=ig, market_weight=mw))
            except Exception as e:
                self._send_json({"ok": False, "error": str(e), "races": []})
            return

        if path == "/api/run_stream":
            script = (qs.get("script") or [""])[0]
            allowed = {"main.py", "auto_tune_ai.py", "backtest_ai.py", "auto_backtest.py",
                       "jra_scraper.py", "jra_train.py", "jra_backtest.py"}
            if script not in allowed:
                self.send_error(403)
                return
            args = json.loads((qs.get("args") or ["[]"])[0])

            if script == "backtest_ai.py" and len(args) >= 2 and args[1] == "AUTO":
                v = _detect_hk_venue(args[0], create_http_session(4))
                if not v:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(f"data: {json.dumps(f'⚠️ 找不到 {args[0]} 的香港賽事資料')}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: __DONE__\n\n")
                    return
                args[1] = v

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            global CURRENT_PROC
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            py_exe = sys.executable
            if py_exe.lower().endswith("pythonw.exe"):
                cand_py = py_exe[:-5] + ".exe"
                if os.path.exists(cand_py):
                    py_exe = cand_py
            cmd = [py_exe, "-u", script] + [str(a) for a in args]
            cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

            with CURRENT_PROC_LOCK:
                if CURRENT_PROC is not None and CURRENT_PROC.poll() is None:
                    try:
                        CURRENT_PROC.terminate()
                    except Exception:
                        pass
                CURRENT_PROC = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                    cwd=BASE_DIR, env=env, creationflags=cflags
                )
                proc = CURRENT_PROC

            try:
                for line in proc.stdout:
                    clean = re.sub(r'\[\[(?:GREEN|YELLOW|RED|CYAN)\]\]|\[\[/(?:GREEN|YELLOW|RED|CYAN)\]\]', '', line.rstrip('\r\n'))
                    self.wfile.write(f"data: {json.dumps(clean, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                proc.wait()
                self.wfile.write(b"data: __DONE__\n\n")
                self.wfile.flush()
            except Exception:
                pass
            return

        self.send_error(404)

    def do_POST(self):
        if self.path == "/api/stop":
            global CURRENT_PROC
            with CURRENT_PROC_LOCK:
                if CURRENT_PROC is not None and CURRENT_PROC.poll() is None:
                    try:
                        CURRENT_PROC.terminate()
                    except Exception:
                        pass
            self._send_json({"ok": True})
            return

        if self.path == "/api/shutdown":
            self._send_json({"ok": True})
            if SERVER_REF is not None:
                threading.Thread(target=SERVER_REF.shutdown, daemon=True).start()
            return

        self.send_error(404)


def _stop_existing_server_on_port(port=8765):
    try:
        requests.post(f"http://127.0.0.1:{port}/api/shutdown", timeout=1.2)
        time.sleep(0.4)
    except Exception:
        pass


def find_free_port(preferred=8765):
    _stop_existing_server_on_port(preferred)
    for p in (preferred, 8766, 8767, 8768, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return s.getsockname()[1]
            except OSError:
                continue
    return 8765


def launch_native_app_window(url, on_close=None):
    """優先使用 Windows 內建 Edge / Chrome 的 --app 無邊框獨立視窗模式啟動，關閉視窗自動結束背景引擎！"""
    import tempfile
    profile_dir = os.path.join(tempfile.gettempdir(), "TurfQuantAI_LiveApp")
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if os.path.exists(exe):
            try:
                proc = subprocess.Popen([
                    exe,
                    f"--app={url}",
                    f"--user-data-dir={profile_dir}",
                    "--window-size=1480,940",
                    "--no-first-run",
                    "--no-default-browser-check",
                ])
                if on_close is not None:
                    def _watch():
                        proc.wait()
                        on_close()
                    threading.Thread(target=_watch, daemon=True).start()
                return True
            except Exception:
                pass
    webbrowser.open(url)
    return False


def main():
    global SERVER_REF
    no_browser = "--no-browser" in sys.argv
    port = find_free_port(8765)
    url = f"http://127.0.0.1:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), AppRequestHandler)
    SERVER_REF = server

    print("=" * 68)
    print(f" 🏇 TurfQuant AI 港日賽馬量化 App 引擎已啟動：{url}")
    print(" 💡 獨立桌面視窗運行中（關閉 App 視窗即自動結束背景引擎）...")
    print("=" * 68)

    if not no_browser:
        def _auto_stop():
            try:
                server.shutdown()
            except Exception:
                pass
        threading.Timer(0.4, launch_native_app_window, args=(url, _auto_stop)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
