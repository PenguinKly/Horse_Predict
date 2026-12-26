import os
import sys
import io
import re
import unicodedata
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from racing_engine import (
    create_http_session,
    load_model_bundle,
    load_or_build_live_snapshot,
    parse_racecard_page,
    fetch_live_hkjc_odds,
    build_race_feature_matrix,
    predict_race_probabilities,
)
from main import fetch_single_horse, parse_hkjc_date_series

warnings.filterwarnings('ignore')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

GUI_MODE = os.environ.get("HORSE_GUI_MODE") == "1"


def ctag(color, text):
    return f"[[{color}]]{text}[[/{color}]]" if GUI_MODE else text


def get_width(s):
    clean_s = re.sub(r'\[\[(?:GREEN|YELLOW|RED|CYAN)\]\]|\[\[/(?:GREEN|YELLOW|RED|CYAN)\]\]', '', str(s))
    return sum(2 if unicodedata.east_asian_width(c) in ('W', 'F') else 1 for c in clean_s)


def format_row(cols, widths):
    out = []
    for c, w in zip(cols, widths):
        s = str(c)
        pad = max(0, w - get_width(s))
        out.append(s + " " * pad)
    return "  ".join(out)


_CHECKED_EMPTY_HORSES = set()


def enrich_missing_runners_on_the_fly(session, all_cards, snapshot, cutoff_date=None):
    """
    若排位表中有尚未收錄於本地資料庫的新馬或海外國際賽參戰馬（例如 12/13 浪琴香港國際賽外隊馬），
    自動即時抓取其往績並動態注入記憶快照（同時快取已查過的初出新馬，避免重複全量重建）！
    傳入 cutoff_date 可嚴格濾除當日已完賽的新結果，杜絕盤中重開 App 的未來資訊洩漏。
    """
    missing_ids = sorted({
        r['horse_id']
        for _, runners in all_cards
        for r in runners
        if r.get('horse_id') and r['horse_id'] not in snapshot['horses'] and r['horse_id'] not in _CHECKED_EMPTY_HORSES
    })
    if not missing_ids:
        return snapshot

    print(f"   🌍 偵測到 {len(missing_ids)} 匹新馬/海外參戰馬不在本地快取，正在即時連線補抓往績...")
    extra_frames = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_single_horse, session, hid, False) for hid in missing_ids]
        for f in futs:
            hid_ret, df_h = f.result()
            if df_h is not None and not df_h.empty:
                extra_frames.append(df_h)
            else:
                _CHECKED_EMPTY_HORSES.add(hid_ret)

    if extra_frames:
        import pickle
        from racing_engine import build_inference_snapshot, SNAPSHOT_PATH
        extra_df = pd.concat(extra_frames, ignore_index=True)
        extra_df['日期'] = parse_hkjc_date_series(extra_df['日期']).dt.strftime('%Y-%m-%d')
        if cutoff_date is not None:
            cut_iso = pd.to_datetime(cutoff_date).strftime('%Y-%m-%d')
            extra_df = extra_df[extra_df['日期'] < cut_iso].copy()
        if extra_df.empty:
            for hid in missing_ids:
                _CHECKED_EMPTY_HORSES.add(hid)
            return snapshot
        # 僅針對新抓到的馬匹增量計算記憶字典並合併進現有 snapshot，耗時 < 0.1 秒！
        mini_snap = build_inference_snapshot(extra_df, par_dict=snapshot.get('par_dict'), cutoff_date=cutoff_date)
        snapshot['horses'].update(mini_snap.get('horses', {}))
        for k in ('hsv', 'hd', 'hg', 'hj'):
            if k in snapshot and k in mini_snap:
                snapshot[k].update(mini_snap[k])
        for hid in missing_ids:
            if hid not in snapshot['horses']:
                _CHECKED_EMPTY_HORSES.add(hid)
        try:
            with open(SNAPSHOT_PATH, "wb") as fp:
                pickle.dump(snapshot, fp)
        except Exception:
            pass
    return snapshot


def main():
    ignore_jockey_mode = "--ignore-jockey" in sys.argv
    show_all_horses = "--all" in sys.argv
    args = [a for a in sys.argv if not a.startswith("--")]
    target_date = args[1] if len(args) >= 3 else "2026/12/06"
    venue_code = args[2] if len(args) >= 3 else "ST"

    print(f"1. 正在載入 25 維度雙模型預測引擎 (目標賽事: {target_date} [{venue_code}])...")
    try:
        model_bundle = load_model_bundle()
        snapshot = load_or_build_live_snapshot()
    except Exception as e:
        print(ctag("RED", f"❌ 模型或特徵快照載入失敗: {e}"))
        sys.exit(1)

    session = create_http_session(12)
    print("2. 正在讀取馬會排位表完整欄位 (含國際評分、近績、最佳時間、配備) 與即時賠率...")

    all_cards = []
    for race_no in range(1, 13):
        url = f"https://racing.hkjc.com/racing/information/Chinese/Racing/RaceCard.aspx?RaceDate={target_date}&Racecourse={venue_code}&RaceNo={race_no}"
        try:
            res = session.get(url, timeout=8)
            race_meta, runners = parse_racecard_page(res.text, target_date, venue_code, race_no)
            if race_meta is not None and runners:
                all_cards.append((race_meta, runners))
        except Exception as e:
            print(f"   ⚠️ 第 {race_no} 場讀取例外: {e}")

    if not all_cards:
        print(ctag("RED", f"⚠️ 找不到 {target_date} [{venue_code}] 的有效排位表（可能馬會尚未公佈排位或日期有誤）。"))
        return

    # 自動即時補齊新馬與海外國際賽馬往績
    snapshot = enrich_missing_runners_on_the_fly(session, all_cards, snapshot)

    # 嘗試抓取即時獨贏與位置賠率（用於計算 EV 期望值，不影響純實力模型本身）
    live_odds_map = fetch_live_hkjc_odds(target_date, venue_code, session=session)
    active_pool_cnt = sum(1 for v in live_odds_map.values() if v)
    if active_pool_cnt > 0:
        print(ctag("GREEN", f"   ✅ 成功連線馬會彩池，已取得 {active_pool_cnt} 場即時獨贏/位置賠率供 EV 價值評估！"))
    else:
        print("   ℹ️ 該賽日即時彩池尚未開售（一般於賽前一日開盤），目前顯示「AI 合理賠率」供賽前部署參考。")

    mode_txt = " [純馬匹實力模式 - 已屏蔽騎練]" if ignore_jockey_mode else ""
    print("\n" + "=" * 86)
    print(f" 🏇 {target_date} [{venue_code}] AI 25維度雙模型預測與 EV 價值報告{mode_txt}")
    print("=" * 86)

    value_bets_summary = []

    for race_meta, runners in all_cards:
        r_no = race_meta['race_no']
        X_race = build_race_feature_matrix(runners, race_meta, snapshot, ignore_jockey=ignore_jockey_mode)
        win_probs, place_probs, _ = predict_race_probabilities(model_bundle, X_race)

        r_odds = live_odds_map.get(r_no, {})
        rows_out = []
        for idx, runner in enumerate(runners):
            h_no = runner['horse_no']
            wp = float(win_probs[idx])
            pp = float(place_probs[idx])
            fair_odds = round(min(99.0, 1.0 / max(wp, 0.005)), 1)

            o_info = r_odds.get(h_no, {})
            mkt_win = o_info.get('win')
            mkt_pla = o_info.get('pla')
            ev = round(wp * mkt_win, 2) if mkt_win is not None else None
            drop_pct = o_info.get('drop', 0.0)

            eff_rating = int(round(X_race.iloc[idx]['有效評分']))
            is_intl_mark = "*" if (runner['local_rating'] is None and runner['intl_rating'] is not None) else ""
            claim_str = f"(-{int(runner['jockey_claim'])})" if runner.get('jockey_claim', 0) > 0 else ""

            rows_out.append({
                '馬號': h_no,
                '馬匹': runner['horse_name'],
                '騎師': runner['jockey'] + claim_str,
                '檔位': runner['draw'],
                '實磅': runner['weight'],
                '評分顯示': f"{eff_rating}{is_intl_mark}",
                'AI勝率': wp,
                'AI入位率': pp,
                '合理賠率': fair_odds,
                '即時獨贏': mkt_win,
                '即時位置': mkt_pla,
                'EV': ev,
                '落飛': drop_pct,
            })

        df_r = pd.DataFrame(rows_out).sort_values(by='AI勝率', ascending=False).reset_index(drop=True)

        surf_label = {'ST_TURF': '沙田草地', 'ST_AWT': '沙田全天候泥地', 'HV_TURF': '跑馬地草地'}.get(race_meta['venue_surface'], race_meta['venue_surface'])
        g1_badge = " 🏆【國際級大賽】" if race_meta['is_intl_g1'] else ""
        title_str = f" - {race_meta['race_title']}" if race_meta['race_title'] else ""
        print(f"\n[ 第 {r_no} 場{title_str} ] {surf_label} {race_meta['distance']}米 | 班次: {race_meta['class_code']}{g1_badge}")

        cols_hdr = ["排名", "馬號", "馬匹", "騎師", "檔位", "實磅", "評分", "AI勝率", "AI入位", "合理賠率", "即時賠率", "價值評估"]
        widths = [4, 4, 12, 10, 4, 5, 6, 8, 8, 8, 8, 14]
        print(format_row(cols_hdr, widths))
        print("-" * 86)

        display_rows = df_r if show_all_horses else df_r.head(6)
        for rank_i, (_, r) in enumerate(display_rows.iterrows(), 1):
            odds_str = f"{r['即時獨贏']:.1f}" if r['即時獨贏'] is not None else "--"
            tag_note = ""
            if r['EV'] is not None:
                if r['EV'] >= 1.20 and r['AI勝率'] >= 0.08:
                    tag_note = ctag("GREEN", f"💎高EV({r['EV']:.2f})")
                    if rank_i <= 5:
                        value_bets_summary.append(
                            f"第 {r_no} 場 ({r['馬號']}) {r['馬匹']} — AI勝率 {r['AI勝率']*100:.1f}% vs 賠率 {r['即時獨贏']:.1f}倍 (EV={r['EV']:.2f})"
                        )
                elif r['EV'] >= 1.02 and r['AI勝率'] >= 0.10:
                    tag_note = ctag("YELLOW", f"⚡合理({r['EV']:.2f})")
                elif r['EV'] < 0.75 and r['即時獨贏'] <= 3.5:
                    tag_note = ctag("RED", f"⚠️偏熱({r['EV']:.2f})")
                else:
                    tag_note = f"EV {r['EV']:.2f}"
            else:
                if rank_i == 1 and r['AI勝率'] >= 0.24:
                    tag_note = ctag("GREEN", "👑重心馬膽")
                elif rank_i <= 3 and r['AI勝率'] >= 0.14:
                    tag_note = ctag("YELLOW", "⭐主力爭勝")
                elif rank_i <= 4:
                    tag_note = "🎯配腳冷選"

            row_vals = [
                f"#{rank_i}",
                str(r['馬號']),
                r['馬匹'],
                r['騎師'],
                str(r['檔位']),
                f"{r['實磅']:.0f}",
                r['評分顯示'],
                f"{r['AI勝率']*100:.1f}%",
                f"{r['AI入位率']*100:.1f}%",
                f"{r['合理賠率']:.1f}倍",
                odds_str,
            ]
            prefix_str = format_row(row_vals, widths[:-1])
            if rank_i == 1:
                print(ctag("GREEN", prefix_str) + "  " + tag_note)
            else:
                print(prefix_str + "  " + tag_note)

        # 簡明前四名快速摘要
        top4_str = " ➔ ".join([f"({int(x['馬號'])}){x['馬匹']}" for _, x in df_r.head(4).iterrows()])
        print(f"  📌 四連環/三重彩核心四選：{top4_str}")

    if value_bets_summary:
        print("\n" + "=" * 86)
        print(ctag("GREEN", " 💎 【全日高期望值 (EV >= 1.20) 價值投注焦點馬】"))
        print("-" * 86)
        for item in value_bets_summary:
            print(f"  • {item}")
    print("=" * 86)
    print("💡 註：評分標註 * 代表採用馬會「國際評分」（專為海外一級賽參戰馬校準）；EV > 1.0 代表賠率高於 AI 預估真實機率。")


if __name__ == "__main__":
    main()
