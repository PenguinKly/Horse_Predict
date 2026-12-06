import os
import sys
import re
import unicodedata
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from jra_engine import (
    create_jra_session,
    decode_netkeiba,
    load_jra_bundle,
    load_or_build_jra_snapshot,
    fetch_jra_shutuba_past,
    try_map_hkjc_simulcast_zh_names,
    build_jra_feature_matrix,
    predict_jra_probabilities,
    JRA_RACE_ZH,
)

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
    return "  ".join([str(c) + " " * max(0, w - get_width(str(c))) for c, w in zip(cols, widths)])


def discover_jra_feature_races_with_status(session, date_str):
    """掃描指定日期 (YYYY/MM/DD) 的 JRA 賽程，回傳 (race_ids, error_msg)，內建快取與限流偵測。"""
    import json
    d_compact = re.sub(r'[-/]', '', str(date_str))[:8]
    cache_path = os.path.join(BASE_DIR, "jra_race_cache.json")
    cache_data = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
        except Exception:
            cache_data = {}

    now_ts = datetime.now().timestamp()
    cached_entry = cache_data.get(d_compact)
    if cached_entry and cached_entry.get("rids") and (now_ts - cached_entry.get("ts", 0) < 7200):
        return cached_entry["rids"], None

    url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={d_compact}"
    try:
        r = session.get(url, timeout=8)
        if r.status_code in (400, 403, 429):
            if cached_entry and cached_entry.get("rids"):
                return cached_entry["rids"], None
            return [], (
                f"netkeiba.com 目前回傳 HTTP {r.status_code}（短時間請求過多觸發暫時 IP 限流冷卻）。"
                f"請稍候 15–30 分鐘或切換網路/手機熱點後再試。"
            )
        if r.status_code != 200:
            if cached_entry and cached_entry.get("rids"):
                return cached_entry["rids"], None
            return [], f"netkeiba.com 回應異常 (HTTP {r.status_code})，請稍後再試。"
        txt = decode_netkeiba(r.content)
    except Exception as e:
        if cached_entry and cached_entry.get("rids"):
            return cached_entry["rids"], None
        return [], f"無法連線至 netkeiba.com（{e}），請檢查網路連線。"

    soup = BeautifulSoup(txt, 'lxml')
    graded_ids = []
    main11_ids = []
    seen = set()

    for li in soup.select('li.RaceList_DataItem, a[href*="shutuba.html"]'):
        a_tag = li if li.name == 'a' else li.find('a', href=re.compile(r'race_id=\d{12}'))
        if not a_tag:
            continue
        m = re.search(r'race_id=(\d{12})', a_tag.get('href', ''))
        if not m:
            continue
        rid = m.group(1)
        if rid in seen:
            continue
        seen.add(rid)

        block_html = str(li)
        block_txt = re.sub(r'\s+', ' ', li.get_text()).strip()
        is_graded = (
            bool(re.search(r'Icon_GradeType[123](?!\d)', block_html))
            or any(k in block_txt for k in ('G1', 'G2', 'G3', 'GI', 'GII', 'GIII'))
            or any(k in block_txt for k in JRA_RACE_ZH.keys())
        )
        if is_graded:
            graded_ids.append(rid)
        elif rid.endswith('11'):
            main11_ids.append(rid)

    # 若當日有 G1/G2/G3 重賞優先預測所有重賞；若無重賞則預測各馬場 11R 主賽
    rids = graded_ids if graded_ids else main11_ids
    if rids:
        cache_data[d_compact] = {"rids": rids, "ts": now_ts}
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    return rids, None


def discover_jra_feature_races_by_date(session, date_str):
    """掃描指定日期 (YYYY/MM/DD) 的 JRA 賽程，自動找出當日所有重賞 (G1/G2/G3) 或各場 11R 主賽！"""
    rids, _ = discover_jra_feature_races_with_status(session, date_str)
    return rids


def predict_single_jra_race(race_id, bundle, snapshot, session, ignore_jockey=False, show_all=False):
    par_maps = snapshot.get('par_maps', {})
    race_meta, runners = fetch_jra_shutuba_past(race_id, par_maps, session=session)
    if race_meta is None or len(runners) < 4:
        print(ctag("RED", f"⚠️ 無法解析日本賽事 race_id={race_id}（可能尚未公佈出馬表或編號錯誤）。"))
        return

    # 嘗試對照香港馬會越洋轉播官方繁體中文馬名
    zh_cnt = try_map_hkjc_simulcast_zh_names(race_meta, runners, session=session)

    X_race = build_jra_feature_matrix(runners, race_meta, snapshot, ignore_jockey=ignore_jockey)
    win_probs, place_probs, _ = predict_jra_probabilities(bundle, X_race)

    rows_out = []
    for idx, r in enumerate(runners):
        wp = float(win_probs[idx])
        pp = float(place_probs[idx])
        fair_odds = round(min(99.0, 1.0 / max(wp, 0.005)), 1)
        mkt = r.get('live_odds')
        ev = round(wp * mkt, 2) if mkt is not None else None
        disp_name = r['horse_name_zh'] if r.get('horse_name_zh') else r['horse_name_jp']
        rows_out.append({
            'idx': idx,
            '枠': r['waku'],
            '馬番': r['horse_no'],
            '馬名': disp_name,
            '性齢': f"{r['sex']}{int(r['age'])}",
            '騎師': r['jockey_zh'],
            '斤量': r['weight'],
            'AI勝率': wp,
            'AI入位': pp,
            '合理賠率': fair_odds,
            '賠率': mkt,
            'EV': ev,
            '末腳3F': float(X_race.iloc[idx]['近仗末腳3F_EMA']),
        })

    df_p = pd.DataFrame(rows_out).sort_values(by='AI勝率', ascending=False).reset_index(drop=True)
    surf_zh = "草地" if race_meta['surface'] == '芝' else "泥地"
    g1_badge = " 🏆【日本 G1 一級賽】" if race_meta['grade'] == 'G1' else f" [{race_meta['grade']}]"
    zh_hint = f" (已同步馬會繁中馬名 {zh_cnt} 匹)" if zh_cnt > 0 else ""

    print("\n" + "=" * 92)
    print(f" 🇯🇵 {race_meta['race_name_zh']}{g1_badge}{zh_hint}")
    print(f" 📍 {race_meta['venue']}競馬場 | {surf_zh} {race_meta['distance']}m ({race_meta['direction']}轉) | 馬場: {race_meta['going']} | 頭數: {len(runners)}頭 | ID: {race_id}")
    print("=" * 92)

    headers = ["排名", "枠", "馬番", "馬名", "性齢", "騎師", "斤量", "AI勝率", "AI複勝", "合理賠率", "即時賠率", "價值評估"]
    widths = [4, 2, 4, 22, 4, 8, 5, 7, 7, 8, 8, 14]
    print(format_row(headers, widths))
    print("-" * 92)

    disp_df = df_p if show_all else df_p.head(8)
    for rk_i, (_, row) in enumerate(disp_df.iterrows(), 1):
        odds_s = f"{row['賠率']:.1f}" if row['賠率'] is not None else "--"
        tag = ""
        if row['EV'] is not None:
            if row['EV'] >= 1.20 and row['AI勝率'] >= 0.08:
                tag = ctag("GREEN", f"💎高EV({row['EV']:.2f})")
            elif row['EV'] >= 1.02 and row['AI勝率'] >= 0.10:
                tag = ctag("YELLOW", f"⚡合理({row['EV']:.2f})")
            elif row['EV'] < 0.72 and row['賠率'] <= 3.5:
                tag = ctag("RED", f"⚠️偏熱({row['EV']:.2f})")
            else:
                tag = f"EV {row['EV']:.2f}"
        else:
            if rk_i == 1 and row['AI勝率'] >= 0.22:
                tag = ctag("GREEN", "👑重心馬膽")
            elif rk_i <= 3 and row['AI勝率'] >= 0.12:
                tag = ctag("YELLOW", "⭐主力爭勝")
            elif rk_i <= 5:
                tag = "🎯配腳伏兵"

        prefix = format_row([
            f"#{rk_i}",
            str(row['枠']),
            str(row['馬番']),
            row['馬名'],
            row['性齢'],
            row['騎師'],
            f"{row['斤量']:.1f}",
            f"{row['AI勝率']*100:.1f}%",
            f"{row['AI入位']*100:.1f}%",
            f"{row['合理賠率']:.1f}倍",
            odds_s,
        ], widths[:-1])

        if rk_i == 1:
            print(ctag("GREEN", prefix) + "  " + tag)
        else:
            print(prefix + "  " + tag)

    # 投注組合摘要 (馬連 / 寬鬆 Wide / 三連複 / 四連環)
    h1, h2, h3, h4 = df_p.iloc[0], df_p.iloc[1], df_p.iloc[2], df_p.iloc[3]
    h5 = df_p.iloc[4] if len(df_p) >= 5 else None
    p1, p2 = h1['AI勝率'], h2['AI勝率']
    q_prob = p1 * (p2 / max(1.0 - p1, 1e-6)) + p2 * (p1 / max(1.0 - p2, 1e-6))

    print("-" * 92)
    print(f" 📌 本命 (◎) : ({int(h1['馬番'])}) {h1['馬名']} [{h1['騎師']}] — AI勝率 {p1*100:.1f}% / 複勝 {h1['AI入位']*100:.1f}%")
    print(f" 📌 對抗 (○▲): ({int(h2['馬番'])}) {h2['馬名']}、({int(h3['馬番'])}) {h3['馬名']}、({int(h4['馬番'])}) {h4['馬名']}")
    print(f" 🎯 連贏/馬連膽拖 : ({int(h1['馬番'])}) 膽 ➔ 拖 ({int(h2['馬番'])})、({int(h3['馬番'])})、({int(h4['馬番'])})" + (f"、({int(h5['馬番'])})" if h5 is not None else "") + f" [首二名連贏機率 {q_prob*100:.1f}%]")
    print(f" 🎯 三連複/三重彩 : ({int(h1['馬番'])}), ({int(h2['馬番'])}), ({int(h3['馬番'])}), ({int(h4['馬番'])})" + (f", ({int(h5['馬番'])})" if h5 is not None else ""))


def main():
    ignore_jockey = "--ignore-jockey" in sys.argv
    show_all = "--all" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    date_arg = None
    for a in sys.argv[1:]:
        if a.startswith("--date="):
            date_arg = a.split("=", 1)[1]

    print("1. 正在載入日本 JRA 27 維度雙模型預測引擎...")
    try:
        bundle = load_jra_bundle()
        snapshot = load_or_build_jra_snapshot()
    except Exception as e:
        print(ctag("RED", f"❌ 載入 JRA 模型失敗: {e}"))
        sys.exit(1)

    session = create_jra_session(8)

    # 判斷輸入是 race_id / netkeiba 網址，還是日期
    target_rids = []
    if args:
        raw_arg = args[0].strip()
        m_rid = re.search(r'(\d{12})', raw_arg)
        if m_rid:
            target_rids = [m_rid.group(1)]
        elif re.match(r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}$', raw_arg):
            date_arg = raw_arg

    discover_err = None
    if not target_rids:
        if not date_arg:
            date_arg = datetime.now().strftime("%Y/%m/%d")
        print(f"2. 正在掃描 {date_arg} 日本 JRA 重賞 (G1/G2/G3) 出馬表...")
        target_rids, discover_err = discover_jra_feature_races_with_status(session, date_arg)

    if not target_rids:
        if discover_err:
            print(ctag("RED", f"⚠️ {discover_err}"))
        else:
            print(ctag("YELLOW", f"⚠️ {date_arg} 沒有找到已公佈的 JRA 重賞/主賽出馬表（JRA 通常於每週五上午公佈週六日排位，也可直接貼上 netkeiba 12 碼 race_id）。"))
        return

    print(f"   ✅ 鎖定 {len(target_rids)} 場日本重點賽事，正在擷取過去 5 戰馬柱 (含 上がり3F) 與即時賠率...")
    import time
    for idx_rid, rid in enumerate(target_rids):
        if idx_rid > 0:
            time.sleep(1.8)  # 多場重賞間低速禮貌間隔，避免觸發限流
        predict_single_jra_race(rid, bundle, snapshot, session, ignore_jockey=ignore_jockey, show_all=show_all)

    print("\n" + "=" * 92)
    print("✅ 日本 JRA 賽事預測分析完成！")


if __name__ == "__main__":
    main()
