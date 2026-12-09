import os
import sys
import warnings

import numpy as np
import pandas as pd

from jra_engine import (
    JRA_DB_PATH,
    JRA_FEATURE_COLS,
    load_jra_bundle,
    prepare_jra_training_dataframe,
    predict_jra_probabilities,
    translate_race_name_zh,
)

warnings.filterwarnings('ignore')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

GUI_MODE = os.environ.get("HORSE_GUI_MODE") == "1"


def ctag(color, text):
    return f"[[{color}]]{text}[[/{color}]]" if GUI_MODE else text


def main():
    g1_only = "--all-graded" not in sys.argv
    print("=" * 78)
    label = "日本 G1 一級賽" if g1_only else "日本全重賞 (G1/G2/G3)"
    print(f" 🏆 啟動【{label}】嚴格無洩漏樣本外歷史回測 ({len(JRA_FEATURE_COLS)} 維度異質三模型)")
    print("=" * 78)

    try:
        bundle = load_jra_bundle()
        raw_df = pd.read_csv(JRA_DB_PATH, dtype={'race_id': str, 'horse_id': str}, low_memory=False)
    except Exception as e:
        print(ctag("RED", f"❌ 載入 JRA 模型或資料庫失敗: {e}"))
        return

    val_cutoff = bundle.get('val_cutoff_str', '2026-01-01')
    eval_model = {
        'ranker': bundle.get('val_ranker', bundle['ranker']),
        'lgbm_ranker': bundle.get('val_lgbm_ranker', bundle.get('lgbm_ranker')),
        'classifier': bundle.get('val_classifier', bundle.get('classifier')),
        'w_rank': bundle.get('w_rank', 0.55),
        'w_lgbm': bundle.get('w_lgbm', 0.0),
        'w_cls': bundle.get('w_cls', 0.45),
        'temperature': bundle.get('temperature', 1.0),
        'place_gamma': bundle.get('place_gamma', 0.81),
        'feature_cols': bundle.get('feature_cols', JRA_FEATURE_COLS),
    }

    df, _ = prepare_jra_training_dataframe(raw_df)
    df_val = df[df['日期_dt'] >= pd.to_datetime(val_cutoff)].copy()
    if g1_only:
        df_val = df_val[df_val['級別'] == 'G1'].copy()

    if df_val.empty:
        print(ctag("RED", "⚠️ 驗證期間內找不到對應的日本賽事。"))
        return

    total_races = 0
    top1_hits = 0
    top3_catches = 0
    top4_sum = 0
    flat_cost = 0.0
    flat_ret = 0.0

    for rid, grp in df_val.groupby('race_id', sort=False):
        if len(grp) < 6:
            continue
        grp = grp.reset_index(drop=True)
        win_probs, place_probs, _ = predict_jra_probabilities(eval_model, grp[JRA_FEATURE_COLS])

        grp['AI勝率'] = win_probs
        grp['AI複勝'] = place_probs
        df_p = grp.sort_values(by='AI勝率', ascending=False).reset_index(drop=True)

        actual_w = df_p[df_p['着順_num'] == 1]
        if actual_w.empty:
            continue
        w_row = actual_w.iloc[0]
        r_date = grp['日期'].iloc[0]
        raw_rname = grp['賽事名稱'].iloc[0]
        r_name_zh = translate_race_name_zh(raw_rname) if pd.notna(raw_rname) and str(raw_rname).strip() else f"JRA G1 ({rid})"
        venue = grp['競馬場'].iloc[0]
        dist = int(grp['距離_num'].iloc[0])
        surf = "草" if grp['芝ダ'].iloc[0] == '芝' else "泥"

        total_races += 1
        flat_cost += 100.0
        pick1 = df_p.iloc[0]
        if pick1['着順_num'] == 1:
            top1_hits += 1
            if not pd.isna(pick1['単勝_num']):
                flat_ret += 100.0 * float(pick1['単勝_num'])
        if (df_p.head(3)['着順_num'] == 1).any():
            top3_catches += 1
        m4 = int((df_p.head(4)['着順_num'] <= 4).sum())
        top4_sum += m4

        w_odds = f"{float(w_row['単勝_num']):.1f}倍" if not pd.isna(w_row['単勝_num']) else "--"
        print(f"🏁 [{r_date}] {r_name_zh} ({venue}{surf}{dist}m) | 真實冠軍: {w_row['馬名']} ({w_odds})")
        for idx_p, (_, prow) in enumerate(df_p.head(4).iterrows(), 1):
            rk = int(prow['着順_num'])
            o_s = f"{float(prow['単勝_num']):.1f}倍" if not pd.isna(prow['単勝_num']) else "--"
            line = f"#{idx_p} ({int(prow['馬番_num']):2d}) {prow['馬名']} [{prow['騎手_zh']}] AI {prow['AI勝率']*100:.1f}% / 賠率 {o_s} ➔ 真實 #{rk}"
            if idx_p == 1 and rk == 1:
                print("    " + ctag("GREEN", f"🟢 {line} (🎯首選命中獨贏！)"))
            elif rk == 1:
                print("    " + ctag("YELLOW", f"🟡 {line} (⭐真實冠軍｜AI第{idx_p}選涵蓋)"))
            elif rk <= 4:
                print("    " + ctag("YELLOW", f"🟡 {line}"))
            else:
                print(f"    ⬛ {line}")
        print("-" * 78)

    roi = (flat_ret - flat_cost) / flat_cost * 100.0 if flat_cost > 0 else 0.0
    print("\n" + "=" * 78)
    print(f" 📊 【{label}】嚴格樣本外總結 (>= {val_cutoff}，共 {total_races} 場)")
    print("=" * 78)
    print(f" 🏆 單邊獨贏命中率   : {top1_hits}/{total_races} ({top1_hits/total_races*100:.1f}%)")
    print(f" 🎯 前三名涵蓋頭馬率 : {top3_catches}/{total_races} ({top3_catches/total_races*100:.1f}%)")
    print(f" 🐴 前四名平均命中數 : {top4_sum/total_races:.2f} / 4 匹")
    print(f" 💰 首選平注獨贏 ROI : {roi:+.1f}% (總投入 ¥{flat_cost:.0f} / 總收回 ¥{flat_ret:.0f})")
    print("=" * 78)


if __name__ == "__main__":
    main()
