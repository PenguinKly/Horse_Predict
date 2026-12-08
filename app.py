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
    build_race_feature_matrix,
    predict_race_probabilities,
    discounted_harville_quinella_prob,
    blend_ai_and_market_probs,
    compute_kelly_stake,
    explain_race_predictions,
)
from predict_future import enrich_missing_runners_on_the_fly
from jra_engine import (
    JRA_FEATURE_COLS,
    JRA_DB_PATH,
    JRA_BUNDLE_PATH,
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
}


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
        shap_list = explain_race_predictions(bundle, X_race, top_k=4)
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
            star = "*" if (r['local_rating'] is None and r['intl_rating'] is not None) else ""
            claim = f"(-{int(r['jockey_claim'])})" if r.get('jockey_claim', 0) > 0 else ""

            r_list.append({
                "horse_no": h_no,
                "name": r['horse_name'],
                "jockey": r['jockey'] + claim,
                "draw": r['draw'],
                "weight": float(r['weight']),
                "rating": f"{eff_r}{star}",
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
            "live_result": sc_info,
            "strategy": _build_strategy_summary(r_list, place_gamma=place_gamma),
        })

    parlays = _build_meeting_parlays(races_out)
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
            r_list.append({
                "waku": r['waku'],
                "horse_no": r['horse_no'],
                "name": disp_name,
                "jockey": r['jockey_zh'],
                "sex_age": f"{r['sex']}{int(r['age'])}",
                "weight": float(r['weight']),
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
            "live_result": sc_info,
            "strategy": _build_strategy_summary(r_list, place_gamma=place_gamma),
        })

    return {"ok": True, "races": races_out}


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
