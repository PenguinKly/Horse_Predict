import os
import sys
import io
import re
import warnings
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

from racing_engine import (
    CLEAN_DB_PATH,
    create_http_session,
    load_model_bundle,
    build_inference_snapshot,
    parse_racecard_page,
    parse_rail_code,
    infer_class_code,
    clean_person_name_and_claim,
    clean_person_name,
    build_race_feature_matrix,
    predict_race_probabilities,
)

warnings.filterwarnings('ignore')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

GUI_MODE = os.environ.get("HORSE_GUI_MODE") == "1"


def ctag(color, text):
    return f"[[{color}]]{text}[[/{color}]]" if GUI_MODE else text


def select_honest_model_for_date(model_bundle, target_date):
    """
    防洩漏機制：
    - 若回測日期落在驗證期內 (>= val_cutoff_str 且 <= max_train_date)，自動切換使用僅以 < val_cutoff_str 訓練的樣本外三模型！
    - 若為未來全新賽事 (> max_train_date)，使用全量最新三模型！
    """
    t_dt = pd.to_datetime(target_date)
    val_cut = model_bundle.get('val_cutoff_str')
    max_tr = model_bundle.get('max_train_date')
    if val_cut and max_tr and model_bundle.get('val_ranker') is not None:
        if pd.to_datetime(val_cut) <= t_dt <= pd.to_datetime(max_tr):
            return {
                'ranker': model_bundle['val_ranker'],
                'lgbm_ranker': model_bundle.get('val_lgbm_ranker'),
                'classifier': model_bundle.get('val_classifier'),
                'w_rank': model_bundle.get('w_rank', 0.55),
                'w_lgbm': model_bundle.get('w_lgbm', 0.0),
                'w_cls': model_bundle.get('w_cls', 0.45),
                'temperature': model_bundle.get('temperature', 1.0),
                'place_gamma': model_bundle.get('place_gamma', 0.81),
                'feature_cols': model_bundle.get('feature_cols'),
            }
    return model_bundle


def parse_local_results_page(html_text, target_date, venue_code, race_no):
    """解析馬會歷史賽果頁面，回傳 (race_meta, result_runners_list)"""
    if not html_text or "找不到" in html_text or "沒有賽事" in html_text:
        return None, []
    if target_date not in html_text:
        return None, []

    soup = BeautifulSoup(html_text, 'lxml')
    full_txt = re.sub(r'\s+', ' ', soup.get_text())

    # 精準定位『第 X 場 (場次編號)』正式標頭，避開網頁頂部導覽按鈕列！
    hdr_m = re.search(rf'第\s*{race_no}\s*場\s*\(\d+\)', full_txt)
    if hdr_m:
        idx_h = hdr_m.start()
    else:
        idx_h = full_txt.find(f"第 {race_no} 場")
        if idx_h == -1:
            idx_h = full_txt.find(f"第{race_no}場")
    if idx_h == -1:
        return None, []

    hdr_slice = full_txt[idx_h: idx_h + 280]
    dist_m = re.search(r'(\d{4})\s*米', hdr_slice)
    distance = int(dist_m.group(1)) if dist_m else 1200

    if '全天候' in hdr_slice or '泥地' in hdr_slice:
        venue_surface = 'ST_AWT'
    elif venue_code == 'HV' or '跑馬地' in hdr_slice:
        venue_surface = 'HV_TURF'
    else:
        venue_surface = 'ST_TURF'

    rail_code = parse_rail_code(hdr_slice)
    class_code = infer_class_code(hdr_slice)

    # 擷取馬名 -> horse_id 對照
    name_to_id = {}
    for a in soup.find_all('a', href=True):
        if 'horseid=' in a['href'].lower():
            clean_n = re.sub(r'\(.*?\)', '', re.sub(r'\s+', ' ', a.get_text())).strip()
            m_id = re.search(r'horseid=([^&"\'\s]+)', a['href'], flags=re.IGNORECASE)
            if clean_n and m_id:
                name_to_id[clean_n] = m_id.group(1).strip()

    runners = []
    for tbl in soup.find_all('table'):
        t_txt = tbl.get_text()
        if '名次' in t_txt and '馬名' in t_txt and ('實際負磅' in t_txt or '實際 負磅' in t_txt):
            nested = [nt for nt in tbl.find_all('table') if '名次' in nt.get_text() and '馬名' in nt.get_text()]
            if nested:
                continue
            rows = tbl.find_all('tr')
            header_map = {}
            start_i = 0
            for ri, tr in enumerate(rows):
                cells = [re.sub(r'\s+', '', c.get_text()) for c in tr.find_all(['td', 'th'])]
                if '名次' in cells and '馬名' in cells:
                    header_map = {n: idx for idx, n in enumerate(cells)}
                    start_i = ri + 1
                    break
            if not header_map:
                continue

            def gc(cl, *names):
                for nm in names:
                    if nm in header_map and header_map[nm] < len(cl):
                        return cl[header_map[nm]]
                return ""

            for tr in rows[start_i:]:
                cells = [re.sub(r'\s+', ' ', c.get_text()).strip() for c in tr.find_all(['td', 'th'])]
                if len(cells) < 6:
                    continue
                rk_str = gc(cells, '名次')
                if not re.match(r'^\d+$', rk_str):
                    continue
                rk = int(rk_str)
                h_no_s = gc(cells, '馬號', '馬匹編號')
                h_no = int(h_no_s) if re.match(r'^\d+$', h_no_s) else 0
                raw_name = gc(cells, '馬名')
                h_name = re.sub(r'\(.*?\)', '', raw_name).strip()
                hid = ""
                for a_tag in tr.find_all('a', href=True):
                    m_tr = re.search(r'horseid=([^&"\'\s]+)', a_tag['href'], flags=re.IGNORECASE)
                    if m_tr:
                        hid = m_tr.group(1).strip()
                        break
                if not hid:
                    hid = name_to_id.get(h_name, "")
                if not hid:
                    m_br = re.search(r'\(([A-Z]\d{3})\)', raw_name)
                    if m_br:
                        hid = m_br.group(1)

                j_name, _ = clean_person_name_and_claim(gc(cells, '騎師'))
                t_name = clean_person_name(gc(cells, '練馬師'))
                dr = pd.to_numeric(gc(cells, '檔位'), errors='coerce')
                wt = pd.to_numeric(gc(cells, '實際負磅', '負磅'), errors='coerce')
                win_odds = pd.to_numeric(gc(cells, '獨贏賠率'), errors='coerce')

                runners.append({
                    'actual_rank': rk,
                    'horse_no': h_no,
                    'horse_name': h_name,
                    'horse_id': hid,
                    'draw': 7 if pd.isna(dr) else int(dr),
                    'weight': 125.0 if pd.isna(wt) else float(wt),
                    'jockey': j_name,
                    'trainer': t_name,
                    'win_odds': None if pd.isna(win_odds) else float(win_odds),
                    'local_rating': None,
                    'intl_rating': None,
                    'form6': None,
                    'best_time': None,
                    'rest_days': None,
                    'gear': None,
                })
            if runners:
                break

    race_meta = {
        'race_no': race_no,
        'date_dt': pd.to_datetime(target_date),
        'venue_code': venue_code,
        'venue_surface': venue_surface,
        'rail_code': rail_code,
        'distance': distance,
        'class_code': class_code,
        'race_title': '',
        'is_intl_g1': class_code == 'G1',
    }
    return race_meta, runners


def run_single_day_backtest(
    target_date,
    venue_code,
    model_bundle=None,
    raw_db=None,
    par_dict=None,
    session=None,
    ignore_jockey=False,
    quiet_mode=False,
    emit_protocol=True,
):
    if model_bundle is None:
        model_bundle = load_model_bundle()
    if raw_db is None:
        raw_db = pd.read_csv(CLEAN_DB_PATH, low_memory=False)
    if session is None:
        session = create_http_session(12)

    active_model = select_honest_model_for_date(model_bundle, target_date)

    # 先建立全域烙號對照（例如 E486 -> HK_2020_E486）
    all_known_ids = raw_db['馬匹編號'].dropna().astype(str).unique()
    brand_map = {hid.split('_')[-1]: hid for hid in all_known_ids if '_' in hid}

    # 先抓取當日所有場次賽果並收集參賽馬 ID，使特徵快照僅需計算當日出賽馬（提速 10 倍！）
    parsed_races = []
    needed_ids = set()
    for race_no in range(1, 13):
        url_res = f"https://racing.hkjc.com/racing/information/Chinese/Racing/LocalResults.aspx?RaceDate={target_date}&Racecourse={venue_code}&RaceNo={race_no}"
        try:
            res = session.get(url_res, timeout=8)
            race_meta, runners = parse_local_results_page(res.text, target_date, venue_code, race_no)
            if race_meta is None or len(runners) < 4:
                continue
            for r in runners:
                if r['horse_id'] in brand_map:
                    r['horse_id'] = brand_map[r['horse_id']]
                if r['horse_id']:
                    needed_ids.add(r['horse_id'])
            parsed_races.append((race_no, race_meta, runners))
        except Exception as e:
            if not quiet_mode:
                print(ctag("RED", f"⚠️ 第 {race_no} 場賽果讀取錯誤: {e}"))

    if not parsed_races:
        stats = {'races': 0, 'top1': 0, 'top3': 0, 'top4_sum': 0, 'exact': 0,
                 'flat_cost': 0.0, 'flat_ret': 0.0, 'ev_cost': 0.0, 'ev_ret': 0.0}
        if quiet_mode and emit_protocol:
            print("NO_DATA")
        elif not quiet_mode:
            print(ctag("RED", f"找不到 {target_date} ({venue_code}) 的歷史完賽資料。"))
        return stats

    snapshot = build_inference_snapshot(
        raw_db, par_dict=par_dict, cutoff_date=target_date, needed_horse_ids=needed_ids
    )

    # 預讀資料庫中當日馬匹賽前評分與配備（若資料庫已有該日紀錄，其『評分』即為賽前排位評分）
    day_iso = pd.to_datetime(target_date).strftime('%Y-%m-%d')
    day_rows = raw_db[raw_db['日期'].astype(str).str.startswith(day_iso)] if '日期' in raw_db.columns else pd.DataFrame()
    db_day_rating = {}
    db_day_gear = {}
    if not day_rows.empty:
        for _, drw in day_rows.iterrows():
            hid_k = str(drw.get('馬匹編號', '')).strip()
            rv = pd.to_numeric(drw.get('評分'), errors='coerce')
            if hid_k and not pd.isna(rv):
                db_day_rating[hid_k] = float(rv)
            if hid_k and pd.notna(drw.get('配備')):
                db_day_gear[hid_k] = str(drw.get('配備'))

    total_races = 0
    top1_hits = 0
    top3_catches = 0
    top4_sum = 0
    exact_matches = 0
    flat_bet_cost = 0.0
    flat_bet_return = 0.0
    ev_bet_cost = 0.0
    ev_bet_return = 0.0

    for race_no, race_meta, runners in parsed_races:
        try:
            for r in runners:
                hid = r['horse_id']
                if hid in db_day_rating:
                    r['local_rating'] = db_day_rating[hid]
                if hid in db_day_gear:
                    r['gear'] = db_day_gear[hid]

            X_race = build_race_feature_matrix(runners, race_meta, snapshot, ignore_jockey=ignore_jockey)
            win_probs, place_probs, _ = predict_race_probabilities(active_model, X_race)

            pred_records = []
            for idx, r in enumerate(runners):
                wp = float(win_probs[idx])
                wo = r['win_odds']
                ev = (wp * wo) if wo is not None else None
                pred_records.append({
                    '馬號': r['horse_no'],
                    '馬匹': r['horse_name'],
                    '真實名次': r['actual_rank'],
                    '獨贏賠率': wo,
                    'AI預測勝率': wp,
                    'AI入位率': float(place_probs[idx]),
                    'EV': ev,
                })

            df_pred = pd.DataFrame(pred_records).sort_values(by='AI預測勝率', ascending=False).reset_index(drop=True)
            ai_top4 = df_pred.head(4)
            actual_winner_rows = df_pred[df_pred['真實名次'] == 1]
            if actual_winner_rows.empty:
                continue

            winner_name = actual_winner_rows.iloc[0]['馬匹']
            winner_odds = actual_winner_rows.iloc[0]['獨贏賠率']

            match_4 = int((ai_top4['真實名次'] <= 4).sum())
            top4_sum += match_4
            total_races += 1

            pick1 = df_pred.iloc[0]
            flat_bet_cost += 10.0
            if pick1['真實名次'] == 1:
                top1_hits += 1
                if pick1['獨贏賠率'] is not None:
                    flat_bet_return += 10.0 * pick1['獨贏賠率']

            if (df_pred.head(3)['真實名次'] == 1).any():
                top3_catches += 1

            # 計算精選高 EV 價值馬回報（AI 前二主力且 AI 勝率 >= 16%、1.08 <= EV <= 2.20、賠率 <= 15 倍）
            ev_candidates = df_pred.head(2)[
                (df_pred.head(2)['EV'].notna()) &
                (df_pred.head(2)['AI預測勝率'] >= 0.16) &
                (df_pred.head(2)['EV'] >= 1.08) &
                (df_pred.head(2)['EV'] <= 2.20) &
                (df_pred.head(2)['獨贏賠率'] <= 15.0)
            ]
            if not ev_candidates.empty:
                ev_pick = ev_candidates.sort_values(by='EV', ascending=False).iloc[0]
                ev_bet_cost += 10.0
                if ev_pick['真實名次'] == 1:
                    ev_bet_return += 10.0 * ev_pick['獨贏賠率']

            for idx_p, (_, prow) in enumerate(ai_top4.iterrows(), 1):
                if prow['真實名次'] == idx_p:
                    exact_matches += 1

            if not quiet_mode:
                surf_s = {'ST_TURF': '草地', 'ST_AWT': '全天候泥地', 'HV_TURF': '草地'}.get(race_meta['venue_surface'], '')
                w_odds_txt = f" ({winner_odds:.1f}倍)" if winner_odds is not None else ""
                print(f"🏁 [ 第 {race_no} 場 - {surf_s} {race_meta['distance']}米 ({race_meta['class_code']}) ] 真實冠軍: {winner_name}{w_odds_txt}")
                for idx_p, (_, prow) in enumerate(ai_top4.iterrows(), 1):
                    rk = int(prow['真實名次'])
                    o_s = f"{prow['獨贏賠率']:.1f}倍" if prow['獨贏賠率'] is not None else "--"
                    line = f"#{idx_p} ({prow['馬號']}) {prow['馬匹']} [AI勝率 {prow['AI預測勝率']*100:.1f}% | 賠率 {o_s}] ➔ 真實 #{rk}"
                    if idx_p == 1 and rk == 1:
                        print("    " + ctag("GREEN", f"🟢 {line} (🎯首選命中獨贏！)"))
                    elif rk == 1:
                        print("    " + ctag("YELLOW", f"🟡 {line} (⭐真實冠軍｜AI第{idx_p}選涵蓋)"))
                    elif rk <= 4:
                        print("    " + ctag("YELLOW", f"🟡 {line}"))
                    else:
                        print(f"    ⬛ {line}")
                print(f"  * 前四名命中數: {match_4}/4 匹\n" + "-" * 62)

        except Exception as e:
            if not quiet_mode:
                print(ctag("RED", f"⚠️ 第 {race_no} 場回測解析錯誤: {e}"))

    stats = {
        'races': total_races,
        'top1': top1_hits,
        'top3': top3_catches,
        'top4_sum': top4_sum,
        'exact': exact_matches,
        'flat_cost': flat_bet_cost,
        'flat_ret': flat_bet_return,
        'ev_cost': ev_bet_cost,
        'ev_ret': ev_bet_return,
    }

    if quiet_mode:
        if emit_protocol:
            if total_races == 0:
                print("NO_DATA")
            else:
                print(
                    f"RESULT|{total_races}|{top1_hits}|{top3_catches}|{top4_sum}|{exact_matches}|"
                    f"{flat_bet_cost:.1f}|{flat_bet_return:.1f}|{ev_bet_cost:.1f}|{ev_bet_return:.1f}"
                )
    else:
        if total_races == 0:
            print(ctag("RED", f"找不到 {target_date} ({venue_code}) 的歷史完賽資料。"))
        else:
            flat_roi = ((flat_bet_return - flat_bet_cost) / flat_bet_cost * 100.0) if flat_bet_cost > 0 else 0.0
            ev_roi = ((ev_bet_return - ev_bet_cost) / ev_bet_cost * 100.0) if ev_bet_cost > 0 else 0.0
            print("\n" + "=" * 62)
            print(f" 📈 25 維度單日無洩漏真實回測報告 - {target_date} ({venue_code})")
            print("=" * 62)
            print(f" 🏆 單邊獨贏命中率     : {top1_hits}/{total_races} ({top1_hits/total_races*100:.1f}%)")
            print(f" 🎯 前三名涵蓋頭馬率   : {top3_catches}/{total_races} ({top3_catches/total_races*100:.1f}%)")
            print(f" 🐴 前四名平均命中數   : {top4_sum/total_races:.2f} / 4 匹")
            print(f" 🟩 名次完全吻合數     : {exact_matches} 匹")
            print(f" 💰 首選平注獨贏 ROI   : {flat_roi:+.1f}% (投入 ${flat_bet_cost:.0f} / 收回 ${flat_bet_return:.1f})")
            if ev_bet_cost > 0:
                print(f" 💎 高EV精選策略 ROI   : {ev_roi:+.1f}% (出手 {int(ev_bet_cost/10)} 場，投入 ${ev_bet_cost:.0f} / 收回 ${ev_bet_return:.1f})")
            print("=" * 62)

    return stats


def main():
    if len(sys.argv) < 3:
        print(ctag("RED", "ERROR|參數不足，請提供日期與場地 (例如: 2026/11/29 ST)"))
        return
    target_date = sys.argv[1]
    venue_code = sys.argv[2]
    quiet_mode = "--quiet" in sys.argv
    ignore_jockey = "--ignore-jockey" in sys.argv
    run_single_day_backtest(
        target_date=target_date,
        venue_code=venue_code,
        ignore_jockey=ignore_jockey,
        quiet_mode=quiet_mode,
    )


if __name__ == "__main__":
    main()
