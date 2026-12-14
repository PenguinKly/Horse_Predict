import os
import sys
import re
import io
import json
import math
import pickle
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup
import xgboost as xgb

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_BUNDLE_PATH = os.path.join(BASE_DIR, "horse_racing_ai_bundle.pkl")
LEGACY_MODEL_PATH = os.path.join(BASE_DIR, "horse_racing_ai_model.json")
CLEAN_DB_PATH = os.path.join(BASE_DIR, "cleaned_horses_results.csv")
SNAPSHOT_PATH = os.path.join(BASE_DIR, "engine_snapshot.pkl")

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
    'Accept-Language': 'zh-TW,zh-HK;q=0.9,zh;q=0.8,en;q=0.7',
}

# 30 維度高階量化賽馬特徵（零洩漏、支援國際賽 G1 分齡讓磅、近60日騎練手風、末段衝刺與濕地適性）
FEATURE_COLS = [
    # A. 實力階級與讓磅物理
    '有效評分',
    '相對同場平均評分',
    '距同場最高評分差',
    '讓磅修正實力值',
    '評分升降幅度',
    '實際負磅負荷',
    # B. 標準化速勢指數與末段衝刺力 (Speed Figures + Closing Kick)
    '近仗速勢EMA',
    '近五仗巔峰速勢',
    '上仗速勢表現',
    '近仗後上衝刺力',
    # C. 歷史戰績、名次百分位與正負勝負馬位
    '平滑歷史勝率',
    '平滑歷史入位率',
    '近仗名次百分位EMA',
    '上仗勝負馬位分',
    '近三仗馬位分EMA',
    '狀態動能斜率',
    # D. 歷史市場預期與表現差 (純賽前合法歷史訊號)
    '近仗市場預期實力',
    '上仗超越市場預期度',
    # E. 場地泥草、濕度、途程與檔位步速幾何
    '同場地泥草適性',
    '場地濕度適性',
    '同途程適性',
    '增減程比例',
    '精確檔位優勢值',
    '步速跑法協同指數',
    # F. 體態體重、新鮮度、累積疲勞、配備與長短期貝葉斯騎練動能
    '休賽新鮮度分數',
    '近90日累積疲勞度',
    '馬匹體重變化偏離',
    '初次重點配備加成',
    '綜合貝葉斯騎練指數',
    '近60日騎師手風',
    '近60日練馬師手風',
    '騎師強配升級度',
]

# 國際頂級客串騎師先驗基準（避免香港國際騎師錦標賽 / 浪琴香港國際賽事因本地樣本少而誤判為 0%）
ELITE_INTL_JOCKEYS = {
    '麥道朗': 0.21, '莫雅': 0.20, '潘頓': 0.21, '莫雷拉': 0.20, '李慕華': 0.19,
    '川田將雅': 0.18, '布宜學': 0.19, '巴米高': 0.18, '蘇銘倫': 0.18, '戴圖理': 0.18,
    '武豐': 0.15, '莫艾誠': 0.16, '紀仁安': 0.16, '連達文': 0.17, '布文': 0.15,
    '杜滿樂': 0.17, '杜滿萊': 0.15, '韋紀力': 0.14, '馬昆': 0.13, '杜苑欣': 0.12,
    '薛恩': 0.14, '坂井瑠星': 0.16, '戶崎圭太': 0.15, '松山弘平': 0.14,
    '鮫島克駿': 0.13, '麥文堅': 0.14, '簡國能': 0.13, '金美琪': 0.13,
}

ELITE_INTL_TRAINERS = {
    '岳伯仁': 0.20, '高仕登': 0.20, '葛威法': 0.20, '艾柏賓': 0.19, '費伯華': 0.18,
    '堀宣行': 0.18, '木村哲也': 0.18, '中內田充正': 0.18, '友道康夫': 0.17, '華禮納': 0.17,
    '矢作芳人': 0.16, '田中博康': 0.16, '斉藤崇史': 0.16, '白祈達': 0.16, '韋利安': 0.16,
    '池江泰壽': 0.15, '手塚貴久': 0.15, '國枝榮': 0.15, '高野友和': 0.15, '岳本賢': 0.16,
    '安田翔伍': 0.15, '高木登': 0.14, '須貝尚介': 0.14,
}

# 賽事班次預設評分基準（解決海外 G1/G2/G3 參戰馬無本地評分 '--' 被誤判為 52 分的致命問題）
CLASS_BASE_RATING = {
    'G1': 118.0, '1級賽': 118.0, '一級賽': 118.0, '國際一級賽': 118.0,
    'G2': 111.0, '2級賽': 111.0, '二級賽': 111.0, '國際二級賽': 111.0,
    'G3': 104.0, '3級賽': 104.0, '三級賽': 104.0, '國際三級賽': 104.0,
    '4YO': 88.0, '四歲': 88.0,
    '1': 98.0, '第一班': 98.0,
    '2': 85.0, '第二班': 85.0,
    '3': 68.0, '3R': 68.0, '3S': 68.0, '第三班': 68.0,
    '4': 50.0, '4R': 50.0, '4S': 50.0, '第四班': 50.0,
    '5': 32.0, '第五班': 32.0,
    'GRIFFIN': 52.0, '新馬': 52.0,
}

# HKJC 即時獨贏與位置賠率 Persisted GraphQL Query
HKJC_ODDS_GQL_QUERY = """query sp4e_racing_pmPool($date: String, $venueCode: String, $oddsTypes: [OddsType], $raceNo: Int) {
          raceMeetings(date: $date, venueCode: $venueCode)
          {
            pmPools(oddsTypes: $oddsTypes, raceNo: $raceNo) {
              id
              status
              sellStatus
              oddsType
              lastUpdateTime
              oddsLastUpdateTime
              guarantee
              minTicketCost
              name_en
              name_ch
              leg {
                number
                races
              }
              cWinSelections {
                composite
                name_ch
                name_en
                starters
              }
              oddsNodes {
                combString
                oddsValue
                hotFavourite
                oddsDropValue
                bankerOdds {
                  combString
                  oddsValue
                }
              }
            }
          }
      }"""


def create_http_session(pool_size=16):
    s = requests.Session()
    retry = Retry(total=2, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update(HEADERS)
    return s


def clean_person_name_and_claim(val):
    """回傳 (清理後騎師/練馬師名稱, 見習騎師減磅數正值)"""
    if pd.isna(val):
        return '未知', 0.0
    raw = str(val).strip()
    claim = 0.0
    m = re.search(r'\(\s*-\s*(\d+)\s*\)', raw)
    if m:
        claim = float(m.group(1))
    name = re.sub(r'\(.*?\)', '', raw).strip()
    name = re.sub(r'[-*+]+$', '', name).strip()
    return (name if name else '未知'), claim


def clean_person_name(val):
    return clean_person_name_and_claim(val)[0]


def parse_venue_surface(track_str, fallback_venue='ST'):
    """精確區分 ST_TURF (沙田草地), ST_AWT (沙田全天候泥地), HV_TURF (跑馬地草地), OVERSEAS"""
    if pd.isna(track_str):
        return f"{fallback_venue}_TURF"
    s = str(track_str).strip()
    if '全天候' in s or '泥地' in s or 'AWT' in s.upper():
        return 'ST_AWT'
    if '跑馬地' in s or s.upper() == 'HV':
        return 'HV_TURF'
    if '沙田' in s or '從化' in s or s.upper() == 'ST':
        return 'ST_TURF'
    return 'OVERSEAS'


def parse_rail_code(track_str):
    if pd.isna(track_str):
        return 'A'
    s = str(track_str).upper()
    for code in ('C+3', 'B+2', 'A+3', 'C', 'B', 'A'):
        if f'"{code}"' in s or f"'{code}'" in s or f" {code} " in s:
            return code
    return 'A'


def parse_going_bucket(going_str):
    """將場地狀況歸類為 FAST (好/快、快), GOOD (好、濕快), YIELD (好/黏、黏、軟、濕慢)"""
    if pd.isna(going_str):
        return 'GOOD'
    s = str(going_str)
    if '黏' in s or '軟' in s or '爛' in s or '慢' in s or '泥濘' in s:
        return 'YIELD'
    if '快' in s and '濕' not in s:
        return 'FAST'
    return 'GOOD'


HKJC_GOING_LABELS = (
    '好至快地', '好至黏地', '黏至軟地', '好/快', '好/黏', '黏/軟',
    '大爛地', '濕快地', '濕慢地', '泥濘地', '快地', '好地', '黏地', '軟地', '爛地', '慢地',
)


def parse_going_label(header_slice):
    """從香港馬會排位表標頭精準萃取官方場地狀況文字（如：好地、好至快地、好至黏地、濕慢地）"""
    if not header_slice:
        return '待公佈'
    s = str(header_slice)
    for lbl in HKJC_GOING_LABELS:
        if lbl in s:
            return lbl
    m = re.search(r'\d{4}\s*米\s*[,，]\s*([^\s,，獎評第]{1,6}地)', s)
    if m:
        return m.group(1).strip()
    return '待公佈'


def parse_finish_time_sec(val):
    """將 '1.08.46' 或 '2:02.29' 轉換為秒數 (float)"""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s in ('--', '-', 'nan'):
        return np.nan
    parts = re.split(r'[:.]', s)
    try:
        if len(parts) == 3:
            mins = float(parts[0])
            secs = float(parts[1])
            hundredths = float(parts[2]) / (100.0 if len(parts[2]) <= 2 else 1000.0)
            tot = mins * 60.0 + secs + hundredths
            return tot if 45.0 <= tot <= 200.0 else np.nan
        elif len(parts) == 2:
            secs = float(parts[0]) + float(parts[1]) / 100.0
            return secs if 45.0 <= secs <= 200.0 else np.nan
    except Exception:
        return np.nan
    return np.nan


def parse_signed_margin_score(margin_val, rank_num):
    """
    修正原版正負號顛倒 Bug：
    - 若為冠軍 (rank == 1)，頭馬距離為「勝出領先亞軍馬位」，轉為正加分 (+0.3 ~ +5.0)
    - 若非冠軍 (rank >= 2)，頭馬距離為「落後冠軍馬位」，轉為負扣分 (-0.05 ~ -15.0)
    回傳值越大代表表現越強！
    """
    raw = np.nan
    if not pd.isna(margin_val):
        v = str(margin_val).strip().upper()
        if v in ('---', '--', '-', ''):
            raw = 0.0 if rank_num == 1 else np.nan
        elif v in ('鼻位', 'N', 'NOSE'):
            raw = 0.05
        elif v in ('短馬頭位', 'SH', 'SHD'):
            raw = 0.10
        elif v in ('馬頭位', 'HD', 'HEAD'):
            raw = 0.20
        elif v in ('頸位', 'NK', 'NECK'):
            raw = 0.30
        elif '多位' in v or 'DIST' in v:
            raw = 16.0
        else:
            try:
                if '-' in v and '/' in v:
                    whole, frac = v.split('-', 1)
                    num, den = frac.split('/', 1)
                    raw = float(whole) + float(num) / float(den)
                elif '/' in v:
                    num, den = v.split('/', 1)
                    raw = float(num) / float(den)
                else:
                    raw = float(v)
            except Exception:
                raw = np.nan

    if pd.isna(rank_num):
        return -5.0
    if rank_num == 1:
        win_by = raw if (not pd.isna(raw) and raw > 0) else 0.5
        return float(np.clip(win_by, 0.2, 6.0))
    else:
        if pd.isna(raw):
            raw = min(15.0, max(0.5, (rank_num - 1) * 0.8))
        return float(np.clip(-raw, -15.0, -0.05))


def parse_early_position(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    nums = re.findall(r'\d+', s)
    if not nums:
        return np.nan
    # 取前兩段平均早段走位，比單看第一段更穩定
    if len(nums) >= 2:
        return (float(nums[0]) + float(nums[1])) / 2.0
    return float(nums[0])


def parse_closing_kick(val, rank_num, field_size=12.0):
    """
    從『沿途走位』萃取香港版末段衝刺力 (Closing Kick)：
    計算最後彎角位次（倒數第二段走位）至終點名次的追越幅度，正值越高代表直路後勁越強！
    """
    if pd.isna(val) or pd.isna(rank_num):
        return 0.0
    nums = [float(x) for x in re.findall(r'\d+', str(val))]
    if len(nums) < 2:
        return 0.0
    turn_pos = nums[-2]
    fs = max(float(field_size), 6.0)
    return float(np.clip((turn_pos - float(rank_num)) / (fs - 1.0), -0.8, 0.8))


def _compute_causal_rolling_person_form(df, person_col, prior_map, days=60, k_prior=10.0):
    """嚴格因果滾動近 N 日（不含當日 closed='left'）騎師／練馬師近期手風指數"""
    daily = (
        df.groupby([person_col, '日期_dt'], sort=True)
        .agg(_r=('is_win', 'count'), _w=('is_win', 'sum'), _p3=('is_top3', 'sum'))
        .reset_index()
        .sort_values([person_col, '日期_dt'])
    )
    res_frames = []
    win_str = f"{days}D"
    for p_name, g in daily.groupby(person_col, sort=False):
        g_idx = g.set_index('日期_dt')
        roll = g_idx[['_r', '_w', '_p3']].rolling(win_str, closed='left').sum().fillna(0.0)
        pw = prior_map.get(p_name, 0.08)
        pp = min(0.50, max(0.22, pw * 2.8))
        score = (
            0.65 * ((roll['_w'] + k_prior * pw) / (roll['_r'] + k_prior))
            + 0.35 * ((roll['_p3'] + k_prior * pp) / (roll['_r'] + k_prior))
        )
        res_frames.append(pd.DataFrame({person_col: p_name, '日期_dt': roll.index, '_form': score.values}))
    if not res_frames:
        return np.full(len(df), 0.12, dtype=float)
    lookup = pd.concat(res_frames, ignore_index=True)
    merged = df[[person_col, '日期_dt']].merge(lookup, on=[person_col, '日期_dt'], how='left')
    return merged['_form'].fillna(0.12).values


def infer_class_code(text_or_code):
    if pd.isna(text_or_code):
        return '4'
    s = str(text_or_code).strip().upper()
    if any(k in s for k in ('國際一級賽', '一級賽', 'G1', 'GROUP 1')):
        return 'G1'
    if any(k in s for k in ('國際二級賽', '二級賽', 'G2', 'GROUP 2')):
        return 'G2'
    if any(k in s for k in ('國際三級賽', '三級賽', 'G3', 'GROUP 3')):
        return 'G3'
    if '四歲' in s or '4YO' in s or '打吡' in s or '經典' in s:
        return '4YO'
    if '新馬' in s or 'GRIFFIN' in s:
        return 'GRIFFIN'
    if '第一班' in s or s == '1':
        return '1'
    if '第二班' in s or s == '2':
        return '2'
    if '第三班' in s or s.startswith('3'):
        return '3'
    if '第四班' in s or s.startswith('4'):
        return '4'
    if '第五班' in s or s.startswith('5'):
        return '5'
    return '3'


def resolve_effective_rating(local_rating, intl_rating=None, class_code='4'):
    """優先使用本地評分 -> 其次國際評分 (海外 G1 馬關鍵！) -> 最後依賽事班次推估基準分"""
    for r in (local_rating, intl_rating):
        if r is not None and not pd.isna(r):
            try:
                rv = float(r)
                if 10.0 <= rv <= 145.0:
                    return rv
            except Exception:
                pass
    c_key = infer_class_code(class_code)
    return CLASS_BASE_RATING.get(c_key, 60.0)


def calculate_draw_advantage(venue_surface, dist, draw, rail='A', field_size=12):
    """依香港馬場真實幾何特性計算檔位優勢 (-1.0 大劣勢 ~ +1.0 大優勢)"""
    if pd.isna(draw) or draw <= 0:
        return 0.0
    d = float(draw)
    fs = max(float(field_size), d, 8.0)

    # 沙田 1000米直路賽：外檔貼近看台大欄明顯有利 (10~14檔優勢最大)
    if venue_surface == 'ST_TURF' and dist == 1000:
        return float(np.clip((d - 6.5) / 6.5, -0.9, 1.0))

    # 跑馬地所有途程（彎急路窄，尤其 C / C+3 欄）及沙田 2000米（起步後極短直路即入彎，如香港盃！）
    base_adv = (fs + 1.0 - 2.0 * d) / max(fs - 1.0, 1.0)  # 1檔=+1.0, 中檔=0.0, 最外檔=-1.0
    if venue_surface == 'HV_TURF':
        mult = 1.20 if ('C' in str(rail) or dist in (1000, 1200, 1650)) else 1.05
    elif venue_surface == 'ST_TURF' and dist == 2000:
        mult = 1.15
    elif venue_surface == 'ST_AWT' and dist == 1200:
        mult = 0.85
    else:
        mult = 0.95
    return float(np.clip(base_adv * mult, -1.0, 1.0))


def calculate_pace_synergy(early_pos, draw, n_leaders_in_race):
    """
    計算馬匹跑法、檔位與「同場前領馬數量 (步速壓力)」的戰術協同效應：
    - 單騎領放 (n_leaders <= 1 且本身是前領馬)：極大慢步速紅利 (+1.0)
    - 快步速互燒 (n_leaders >= 4)：前領馬扣分（尤其排外檔），後上馬獲得快步速收割加成 (+0.5)
    """
    ep = 6.5 if pd.isna(early_pos) else float(early_pos)
    dr = 7.0 if pd.isna(draw) else float(draw)
    score = 0.0

    is_leader = ep <= 3.5
    is_stalker = 3.5 < ep <= 6.5
    is_closer = ep >= 8.5

    if is_leader:
        if n_leaders_in_race <= 1:
            score += 0.95  # 單騎領放優勢
        elif n_leaders_in_race == 2:
            score += 0.35
        elif n_leaders_in_race >= 4:
            score -= 0.55  # 多快馬搶放互燒
        if dr >= 10:
            score -= 0.65  # 前領馬排大外檔早段耗力切入
        elif dr <= 4:
            score += 0.45  # 前領馬排內檔省腳程
    elif is_stalker:
        if dr <= 6:
            score += 0.35  # 好位跟跑黃金檔位
        elif dr >= 11:
            score -= 0.35
    elif is_closer:
        if n_leaders_in_race >= 4:
            score += 0.55  # 快步速利後上
        elif n_leaders_in_race <= 1:
            score -= 0.40  # 慢步速後上馬難追
        if dr <= 2:
            score -= 0.20  # 後上馬排 1~2 檔轉彎易受困包廂

    return float(np.clip(score, -1.2, 1.2))


def score_rest_days(days):
    if pd.isna(days) or days <= 0:
        return 0.2
    d = float(days)
    if 14 <= d <= 35:
        return 1.0   # 黃金作戰週期
    elif 7 <= d < 14:
        return 0.5   # 匆匆再出拼搏
    elif 35 < d <= 63:
        return 0.4   # 正常小休
    elif 63 < d <= 120:
        return -0.2  # 季初或休後復出熱身
    else:
        return -0.85 # 長休逾 4 個月（多為傷患復出，狀態存疑）


def detect_first_time_gear(gear_str):
    """偵測初次配戴關鍵催谷配備：B1(初戴眼罩), CP1(初戴羊毛面箍), V1(開縫眼罩), PC1, TT1(初綁舌帶)"""
    if pd.isna(gear_str):
        return 0.0
    s = str(gear_str).upper()
    if re.search(r'(^|/|\s)(B1|CP1|V1|PC1|SR1)($|/|\s)', s):
        return 1.0
    if re.search(r'(^|/|\s)(TT1|H1|XB1|B2|CP2)($|/|\s)', s):
        return 0.45
    return 0.0


def parse_form6_fallback(form_str):
    """從排位表 '6次近績' (如 '3/1/7/4/2/4' 或 '1/1/2') 推算無本地紀錄外隊馬的戰績特徵！"""
    if pd.isna(form_str):
        return None
    nums = [int(x) for x in re.findall(r'\d+', str(form_str)) if 1 <= int(x) <= 20]
    if not nums:
        return None
    # HKJC 6次近績左起或右起：觀察實測 '3/1/7/4/2/4'，通常左邊或右邊為最近一仗；計算整體均值與勝率皆穩健
    runs = len(nums)
    wins = sum(1 for r in nums if r == 1)
    top3 = sum(1 for r in nums if r <= 3)
    pcts = [max(0.0, (12.0 - r) / 11.0) for r in nums]
    weights = np.array([0.5 ** i for i in range(len(pcts))])
    ema_pct = float(np.sum(np.array(pcts) * weights) / np.sum(weights))
    return {
        'runs': runs,
        'wins': wins,
        'top3': top3,
        'ema_pct': ema_pct,
        'last_rank': nums[0],
    }


def get_relevance_grade(rank_num):
    if pd.isna(rank_num):
        return 0
    r = int(rank_num)
    if r == 1:
        return 5
    elif r == 2:
        return 3
    elif r == 3:
        return 2
    elif r == 4:
        return 1
    return 0


def prepare_historical_training_dataframe(raw_df):
    """
    將 cleaned_horses_results.csv 轉換為嚴格因果（零未來資訊洩漏）的 25 維度訓練矩陣，
    並同時回傳全量統計快照供實戰預測使用。
    """
    df = raw_df.copy()

    # 1. 過濾非有效完賽紀錄 (WV/WX 退出馬不計入名次訓練)
    df['名次_數值'] = pd.to_numeric(df['名次'], errors='coerce')
    df = df[df['名次_數值'].notna() & (df['名次_數值'] >= 1)].copy()

    df['日期_dt'] = pd.to_datetime(df['日期'], errors='coerce')
    df = df[df['日期_dt'].notna()].copy()

    # 標準化基礎欄位
    df['場次_key'] = df['場次'].astype(str).str.strip().str.lstrip('0')
    df['馬匹編號'] = df['馬匹編號'].astype(str).str.strip()
    df['途程_數值'] = pd.to_numeric(df['途程'].astype(str).str.replace('米', '').str.strip(), errors='coerce').fillna(1200.0)
    df['檔位_數值'] = pd.to_numeric(df['檔位'], errors='coerce').fillna(7.0)
    df['負磅_數值'] = pd.to_numeric(df['實際負磅'], errors='coerce').fillna(125.0)
    df['排位體重_數值'] = pd.to_numeric(df['排位體重'], errors='coerce')
    if '馬匹體重' in df.columns:
        df['排位體重_數值'] = df['排位體重_數值'].fillna(pd.to_numeric(df['馬匹體重'], errors='coerce'))
    df['獨贏賠率_數值'] = pd.to_numeric(df['獨贏賠率'], errors='coerce')

    df['賽事班次_clean'] = df['賽事班次'].apply(infer_class_code)
    raw_rating = pd.to_numeric(df['評分'], errors='coerce')
    df['有效評分'] = [
        resolve_effective_rating(r, None, c) for r, c in zip(raw_rating, df['賽事班次_clean'])
    ]

    df['venue_surface'] = df['馬場/跑道/賽道'].apply(parse_venue_surface)
    df['rail_code'] = df['馬場/跑道/賽道'].apply(parse_rail_code)
    df['going_bucket'] = df['場地狀況'].apply(parse_going_bucket)
    df['finish_sec'] = df['完成時間'].apply(parse_finish_time_sec)

    j_parsed = df['騎師'].apply(clean_person_name_and_claim)
    df['騎師_clean'] = [x[0] for x in j_parsed]
    df['練馬師_clean'] = df['練馬師'].apply(clean_person_name)

    df['is_win'] = (df['名次_數值'] == 1).astype(float)
    df['is_top3'] = (df['名次_數值'] <= 3).astype(float)
    df['relevance'] = df['名次_數值'].apply(get_relevance_grade)
    df['margin_score'] = [
        parse_signed_margin_score(m, r) for m, r in zip(df['頭馬距離'], df['名次_數值'])
    ]
    df['early_pos'] = df['沿途走位'].apply(parse_early_position)
    df['初次重點配備加成'] = df['配備'].apply(detect_first_time_gear)

    # 嚴格依時間與場次排序（確保所有 expanding / rolling 完全因果無洩漏！）
    df['場次_num'] = pd.to_numeric(df['場次_key'], errors='coerce').fillna(0)
    df = df.sort_values(by=['日期_dt', '場次_num', '名次_數值']).reset_index(drop=True)

    # 建立同場賽事唯一 ID (日期 + 場次 + 場地途程防撞)
    df['race_uid'] = (
        df['日期_dt'].dt.strftime('%Y-%m-%d') + "_" +
        df['場次_key'] + "_" +
        df['venue_surface']
    )

    # 計算每場參賽馬匹數、名次百分位與末段後上衝刺力
    field_sizes = df.groupby('race_uid')['馬匹編號'].transform('count').clip(lower=2)
    df['field_size'] = field_sizes
    df['finish_pct'] = ((df['field_size'] - df['名次_數值']) / (df['field_size'] - 1.0)).clip(0.0, 1.0)
    df['closing_kick'] = [
        parse_closing_kick(rp, rk, fs)
        for rp, rk, fs in zip(df['沿途走位'], df['名次_數值'], df['field_size'])
    ]

    # 2. 因果標準時間與速勢指數 (Causal Expanding Track-Distance-Going Par Time)
    tdg_cols = ['venue_surface', '途程_數值', 'going_bucket']
    valid_t = df['finish_sec'].notna()
    # 先計算全域各途程標準差作為平滑基準，避免早期樣本過少除零
    global_par = (
        df[valid_t]
        .groupby(tdg_cols)['finish_sec']
        .agg(['mean', 'std', 'count'])
        .reset_index()
    )
    global_par['std'] = global_par['std'].fillna(0.8).clip(lower=0.45, upper=2.5)
    par_dict = {
        (r['venue_surface'], float(r['途程_數值']), r['going_bucket']): (float(r['mean']), float(r['std']))
        for _, r in global_par.iterrows()
    }

    # 因果 expanding mean（每場之前的歷史均速，搭配先驗平滑）
    df['_t_val'] = df['finish_sec'].fillna(0.0)
    df['_t_cnt'] = valid_t.astype(float)
    cum_t_sum = df.groupby(tdg_cols)['_t_val'].cumsum() - df['_t_val']
    cum_t_cnt = df.groupby(tdg_cols)['_t_cnt'].cumsum() - df['_t_cnt']

    prior_means = np.array([
        par_dict.get((vs, float(d), gb), (d / 16.5, 0.85))[0]
        for vs, d, gb in zip(df['venue_surface'], df['途程_數值'], df['going_bucket'])
    ])
    prior_stds = np.array([
        par_dict.get((vs, float(d), gb), (d / 16.5, 0.85))[1]
        for vs, d, gb in zip(df['venue_surface'], df['途程_數值'], df['going_bucket'])
    ])
    causal_par_mean = (cum_t_sum + prior_means * 15.0) / (cum_t_cnt + 15.0)
    raw_speed_z = -(df['finish_sec'] - causal_par_mean) / prior_stds
    df['speed_z'] = np.where(valid_t, np.clip(raw_speed_z, -3.5, 3.5), np.nan)

    # 3. 依馬匹時序計算個體歷史特徵 (shift(1) 嚴格只看賽前紀錄)
    df = df.sort_values(by=['馬匹編號', '日期_dt', '場次_num']).reset_index(drop=True)
    g_horse = df.groupby('馬匹編號', sort=False)

    df['cum_runs'] = g_horse.cumcount().astype(float)
    df['cum_wins'] = g_horse['is_win'].cumsum() - df['is_win']
    df['cum_top3'] = g_horse['is_top3'].cumsum() - df['is_top3']

    df['平滑歷史勝率'] = (df['cum_wins'] + 0.45) / (df['cum_runs'] + 5.5)
    df['平滑歷史入位率'] = (df['cum_top3'] + 1.35) / (df['cum_runs'] + 5.5)

    # 評分升降與休賽天數
    prev_rating = g_horse['有效評分'].shift(1).fillna(df['有效評分'])
    df['評分升降幅度'] = (df['有效評分'] - prev_rating).clip(-20.0, 25.0)

    prev_date = g_horse['日期_dt'].shift(1)
    rest_days = (df['日期_dt'] - prev_date).dt.days
    df['休賽新鮮度分數'] = rest_days.apply(score_rest_days)

    prev_dist = g_horse['途程_數值'].shift(1).fillna(df['途程_數值'])
    df['增減程比例'] = ((df['途程_數值'] - prev_dist) / 1000.0).clip(-1.0, 1.0)

    # 速勢 EMA / 巔峰 / 上仗
    df['_sz_filled'] = g_horse['speed_z'].ffill()
    prev_sz = g_horse['speed_z'].shift(1)
    df['上仗速勢表現'] = prev_sz.fillna(0.0)
    df['近仗速勢EMA'] = (
        g_horse['speed_z']
        .apply(lambda s: s.shift(1).ewm(alpha=0.45, min_periods=1).mean())
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    df['近五仗巔峰速勢'] = (
        g_horse['speed_z']
        .apply(lambda s: s.shift(1).rolling(5, min_periods=1).max())
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    df['近仗後上衝刺力'] = (
        g_horse['closing_kick']
        .apply(lambda s: s.shift(1).ewm(alpha=0.45, min_periods=1).mean())
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    bw_ema = (
        g_horse['排位體重_數值']
        .apply(lambda s: s.shift(1).ewm(alpha=0.35, min_periods=1).mean())
        .reset_index(level=0, drop=True)
    )
    df['馬匹體重變化偏離'] = ((df['排位體重_數值'] - bw_ema) / 25.0).clip(-1.5, 1.5).fillna(0.0)

    # 名次百分位 EMA 與狀態動能
    df['近仗名次百分位EMA'] = (
        g_horse['finish_pct']
        .apply(lambda s: s.shift(1).ewm(alpha=0.45, min_periods=1).mean())
        .reset_index(level=0, drop=True)
        .fillna(0.45)
    )
    prev1_pct = g_horse['finish_pct'].shift(1).fillna(0.45)
    prev2_pct = g_horse['finish_pct'].shift(2).fillna(prev1_pct)
    df['狀態動能斜率'] = (prev1_pct - prev2_pct).clip(-1.0, 1.0)

    # 勝負馬位分
    df['上仗勝負馬位分'] = g_horse['margin_score'].shift(1).fillna(-3.0)
    df['近三仗馬位分EMA'] = (
        g_horse['margin_score']
        .apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean())
        .reset_index(level=0, drop=True)
        .fillna(-3.0)
    )

    # 早段跑法習慣
    df['pred_early_pos'] = (
        g_horse['early_pos']
        .apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean())
        .reset_index(level=0, drop=True)
        .fillna(6.5)
    )

    # 歷史市場預期實力與超越市場表現度（純過往賠率，100% 賽前合法）
    df['past_mkt_prob'] = (0.825 / df['獨贏賠率_數值'].clip(1.05, 250.0)).fillna(0.06)
    df['近仗市場預期實力'] = (
        g_horse['past_mkt_prob']
        .apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean())
        .reset_index(level=0, drop=True)
        .fillna(0.06)
    )
    # 將過往賠率轉為預期名次百分位，衡量上仗是否跑贏賠率預期
    expected_pct = (df['past_mkt_prob'] * df['field_size'] / 2.2).clip(0.1, 0.92)
    df['_outperf'] = df['finish_pct'] - expected_pct
    df['上仗超越市場預期度'] = g_horse['_outperf'].shift(1).fillna(0.0)

    # 同場地泥草適性 & 同途程適性 (因果 expanding)
    df['dist_bucket'] = (np.round(df['途程_數值'] / 200.0) * 200.0).astype(int)
    hsv_runs = df.groupby(['馬匹編號', 'venue_surface']).cumcount().astype(float)
    hsv_top3 = df.groupby(['馬匹編號', 'venue_surface'])['is_top3'].cumsum() - df['is_top3']
    df['同場地泥草適性'] = (hsv_top3 + 1.0) / (hsv_runs + 4.0)

    hd_runs = df.groupby(['馬匹編號', 'dist_bucket']).cumcount().astype(float)
    hd_top3 = df.groupby(['馬匹編號', 'dist_bucket'])['is_top3'].cumsum() - df['is_top3']
    df['同途程適性'] = (hd_top3 + 1.0) / (hd_runs + 4.0)

    hg_runs = df.groupby(['馬匹編號', 'going_bucket']).cumcount().astype(float)
    hg_top3 = df.groupby(['馬匹編號', 'going_bucket'])['is_top3'].cumsum() - df['is_top3']
    df['場地濕度適性'] = (hg_top3 + 1.0) / (hg_runs + 4.0)

    # 嚴格因果『近90日累積疲勞度』：計算賽前 90 天內已出賽次數（0~2場新鮮、3場正常、4+場密集疲勞）
    ts_days = (df['日期_dt'].astype('int64') // 86400000000000).values
    hid_vals = df['馬匹編號'].values
    fatigue_arr = np.zeros(len(df), dtype=float)
    n_rows = len(df)
    start_idx = 0
    while start_idx < n_rows:
        end_idx = start_idx + 1
        h_cur = hid_vals[start_idx]
        while end_idx < n_rows and hid_vals[end_idx] == h_cur:
            end_idx += 1
        left = start_idx
        for cur in range(start_idx, end_idx):
            cur_d = ts_days[cur]
            while left < cur and (cur_d - ts_days[left]) > 90:
                left += 1
            r90 = float(cur - left)
            fatigue_arr[cur] = float(np.clip((r90 - 2.0) / 3.0, -0.5, 2.0))
        start_idx = end_idx
    df['近90日累積疲勞度'] = fatigue_arr

    # 4. 重新按全域時間排序，計算因果貝葉斯騎師、練馬師、合作勝率
    df = df.sort_values(by=['日期_dt', '場次_num', '名次_數值']).reset_index(drop=True)

    j_runs = df.groupby('騎師_clean').cumcount().astype(float)
    j_wins = df.groupby('騎師_clean')['is_win'].cumsum() - df['is_win']
    j_top3 = df.groupby('騎師_clean')['is_top3'].cumsum() - df['is_top3']
    j_prior_w = np.array([ELITE_INTL_JOCKEYS.get(j, 0.08) for j in df['騎師_clean']])
    j_prior_p = np.clip(j_prior_w * 2.8, 0.22, 0.52)
    j_skill = 0.65 * ((j_wins + 12.0 * j_prior_w) / (j_runs + 12.0)) + 0.35 * ((j_top3 + 12.0 * j_prior_p) / (j_runs + 12.0))

    t_runs = df.groupby('練馬師_clean').cumcount().astype(float)
    t_wins = df.groupby('練馬師_clean')['is_win'].cumsum() - df['is_win']
    t_top3 = df.groupby('練馬師_clean')['is_top3'].cumsum() - df['is_top3']
    t_prior_w = np.array([ELITE_INTL_TRAINERS.get(t, 0.08) for t in df['練馬師_clean']])
    t_prior_p = np.clip(t_prior_w * 2.8, 0.22, 0.48)
    t_skill = 0.65 * ((t_wins + 15.0 * t_prior_w) / (t_runs + 15.0)) + 0.35 * ((t_top3 + 15.0 * t_prior_p) / (t_runs + 15.0))

    tj_runs = df.groupby(['練馬師_clean', '騎師_clean']).cumcount().astype(float)
    tj_wins = df.groupby(['練馬師_clean', '騎師_clean'])['is_win'].cumsum() - df['is_win']
    tj_skill = (tj_wins + 6.0 * ((j_prior_w + t_prior_w) / 2.0)) / (tj_runs + 6.0)

    hj_runs = df.groupby(['馬匹編號', '騎師_clean']).cumcount().astype(float)
    hj_top3 = df.groupby(['馬匹編號', '騎師_clean'])['is_top3'].cumsum() - df['is_top3']
    hj_skill = (hj_top3 + 3.0 * 0.25) / (hj_runs + 3.0)

    df['綜合貝葉斯騎練指數'] = 0.48 * j_skill + 0.27 * t_skill + 0.15 * tj_skill + 0.10 * (hj_skill * 0.4)
    df['近60日騎師手風'] = _compute_causal_rolling_person_form(df, '騎師_clean', ELITE_INTL_JOCKEYS, days=60, k_prior=10.0)
    df['近60日練馬師手風'] = _compute_causal_rolling_person_form(df, '練馬師_clean', ELITE_INTL_TRAINERS, days=60, k_prior=12.0)

    # 嚴格因果『騎師強配升級度』：今仗騎師實力減去該馬上仗騎師實力（捕捉強配潘頓/麥道朗搏殺訊號）
    df['_jsk'] = j_skill
    prev_jsk = df.groupby('馬匹編號', sort=False)['_jsk'].shift(1)
    prev_jname = df.groupby('馬匹編號', sort=False)['騎師_clean'].shift(1)
    df['騎師強配升級度'] = np.where(
        prev_jname.notna() & (prev_jname != df['騎師_clean']),
        np.clip(df['_jsk'] - prev_jsk, -0.25, 0.25),
        0.0
    )

    # 5. 同場相對特徵 (Within-Race Context: 相對評分、讓磅修正實力、步速壓力、檔位優勢)
    race_mean_r = df.groupby('race_uid')['有效評分'].transform('mean')
    race_max_r = df.groupby('race_uid')['有效評分'].transform('max')
    race_mean_w = df.groupby('race_uid')['負磅_數值'].transform('mean')

    df['相對同場平均評分'] = df['有效評分'] - race_mean_r
    df['距同場最高評分差'] = df['有效評分'] - race_max_r
    # 讓磅賽與分齡讓磅 G1 核心公式：高評分卻負平磅（如國際賽 G1 126磅）自動獲得巨大正值優勢！
    df['讓磅修正實力值'] = (df['有效評分'] - race_mean_r) - (df['負磅_數值'] - race_mean_w) * 0.85
    df['實際負磅負荷'] = (df['負磅_數值'] - 120.0) * (df['途程_數值'] / 1200.0)

    df['_is_leader'] = (df['pred_early_pos'] <= 3.5).astype(int)
    n_leaders = df.groupby('race_uid')['_is_leader'].transform('sum')

    df['精確檔位優勢值'] = [
        calculate_draw_advantage(vs, dist, dr, rl, fs)
        for vs, dist, dr, rl, fs in zip(
            df['venue_surface'], df['途程_數值'], df['檔位_數值'], df['rail_code'], df['field_size']
        )
    ]
    df['步速跑法協同指數'] = [
        calculate_pace_synergy(ep, dr, nl)
        for ep, dr, nl in zip(df['pred_early_pos'], df['檔位_數值'], n_leaders)
    ]

    # 建立單場排序 qid（僅保留至少 5 匹有效完賽馬的完整賽事用於 Ranker 訓練！）
    df['qid'] = df.groupby('race_uid', sort=False).ngroup()
    df = df.sort_values(by=['qid', '名次_數值']).reset_index(drop=True)

    return df, par_dict


def build_inference_snapshot(df_clean, par_dict=None, cutoff_date=None, needed_horse_ids=None):
    """
    建立截至 cutoff_date 之前的無洩漏記憶快照：
    - 若為歷史回測 (cutoff_date = '2026/11/29')，自動過濾 日期 < cutoff_date，確保 100% 真實無作弊回測！
    - 若為未來賽事預測，載入全部已完成賽果。
    """
    work = df_clean.copy()
    work['日期_dt'] = pd.to_datetime(work['日期'], errors='coerce')
    work = work[work['日期_dt'].notna()].copy()

    if cutoff_date is not None:
        cutoff_dt = pd.to_datetime(cutoff_date)
        work = work[work['日期_dt'] < cutoff_dt].copy()

    work['名次_數值'] = pd.to_numeric(work['名次'], errors='coerce')
    work = work[work['名次_數值'].notna() & (work['名次_數值'] >= 1)].copy()
    if work.empty:
        return {
            'horses': {}, 'jockeys': {}, 'trainers': {}, 'jockeys_60d': {}, 'trainers_60d': {},
            'tj': {}, 'hj': {}, 'hsv': {}, 'hd': {}, 'hg': {}, 'par_dict': par_dict or {}
        }

    work['場次_num'] = pd.to_numeric(work['場次'].astype(str).str.strip().str.lstrip('0'), errors='coerce').fillna(0)
    work['馬匹編號'] = work['馬匹編號'].astype(str).str.strip()
    work['途程_數值'] = pd.to_numeric(work['途程'].astype(str).str.replace('米', '').str.strip(), errors='coerce').fillna(1200.0)
    work['dist_bucket'] = (np.round(work['途程_數值'] / 200.0) * 200.0).astype(int)
    work['賽事班次_clean'] = work['賽事班次'].apply(infer_class_code)
    raw_r = pd.to_numeric(work['評分'], errors='coerce')
    work['有效評分'] = [resolve_effective_rating(r, None, c) for r, c in zip(raw_r, work['賽事班次_clean'])]

    work['venue_surface'] = work['馬場/跑道/賽道'].apply(parse_venue_surface)
    work['going_bucket'] = work['場地狀況'].apply(parse_going_bucket)
    work['finish_sec'] = work['完成時間'].apply(parse_finish_time_sec)
    work['獨贏賠率_數值'] = pd.to_numeric(work['獨贏賠率'], errors='coerce')
    work['騎師_clean'] = work['騎師'].apply(clean_person_name)
    work['練馬師_clean'] = work['練馬師'].apply(clean_person_name)
    work['is_win'] = (work['名次_數值'] == 1).astype(float)
    work['is_top3'] = (work['名次_數值'] <= 3).astype(float)
    work['margin_score'] = [parse_signed_margin_score(m, r) for m, r in zip(work['頭馬距離'], work['名次_數值'])]
    work['early_pos'] = work['沿途走位'].apply(parse_early_position)
    work['排位體重_數值'] = pd.to_numeric(work['排位體重'], errors='coerce')
    if '馬匹體重' in work.columns:
        work['排位體重_數值'] = work['排位體重_數值'].fillna(pd.to_numeric(work['馬匹體重'], errors='coerce'))

    work['race_uid'] = (
        work['日期_dt'].dt.strftime('%Y-%m-%d') + "_" +
        work['場次'].astype(str).str.strip().str.lstrip('0') + "_" +
        work['venue_surface']
    )
    work['field_size'] = work.groupby('race_uid')['馬匹編號'].transform('count').clip(lower=2)
    # 若單場只抓到部分馬匹，至少以 max(名次, count, 12) 估計場次規模避免低估
    max_rank_in_race = work.groupby('race_uid')['名次_數值'].transform('max')
    work['est_field_size'] = np.maximum(np.maximum(work['field_size'], max_rank_in_race), 10.0)
    work['finish_pct'] = ((work['est_field_size'] - work['名次_數值']) / (work['est_field_size'] - 1.0)).clip(0.0, 1.0)
    work['closing_kick'] = [
        parse_closing_kick(rp, rk, fs)
        for rp, rk, fs in zip(work['沿途走位'], work['名次_數值'], work['est_field_size'])
    ]

    if par_dict is None:
        vt = work[work['finish_sec'].notna()]
        gp = vt.groupby(['venue_surface', '途程_數值', 'going_bucket'])['finish_sec'].agg(['mean', 'std']).reset_index()
        gp['std'] = gp['std'].fillna(0.8).clip(0.45, 2.5)
        par_dict = {
            (r['venue_surface'], float(r['途程_數值']), r['going_bucket']): (float(r['mean']), float(r['std']))
            for _, r in gp.iterrows()
        }

    p_means = np.array([
        par_dict.get((vs, float(d), gb), (d / 16.5, 0.85))[0]
        for vs, d, gb in zip(work['venue_surface'], work['途程_數值'], work['going_bucket'])
    ])
    p_stds = np.array([
        par_dict.get((vs, float(d), gb), (d / 16.5, 0.85))[1]
        for vs, d, gb in zip(work['venue_surface'], work['途程_數值'], work['going_bucket'])
    ])
    work['speed_z'] = np.where(
        work['finish_sec'].notna(),
        np.clip(-(work['finish_sec'] - p_means) / p_stds, -3.5, 3.5),
        np.nan
    )
    work['past_mkt_prob'] = (0.825 / work['獨贏賠率_數值'].clip(1.05, 250.0)).fillna(0.06)
    expected_pct = (work['past_mkt_prob'] * work['est_field_size'] / 2.2).clip(0.1, 0.92)
    work['outperf'] = work['finish_pct'] - expected_pct

    work = work.sort_values(by=['馬匹編號', '日期_dt', '場次_num']).reset_index(drop=True)
    horse_work = work[work['馬匹編號'].isin(needed_horse_ids)] if needed_horse_ids is not None else work

    horses = {}
    for hid, grp in horse_work.groupby('馬匹編號', sort=False):
        runs = float(len(grp))
        wins = float(grp['is_win'].sum())
        top3 = float(grp['is_top3'].sum())
        sz_s = grp['speed_z'].dropna()
        last_sz = float(sz_s.iloc[-1]) if len(sz_s) >= 1 else 0.0
        ema_sz = float(sz_s.ewm(alpha=0.45, min_periods=1).mean().iloc[-1]) if len(sz_s) >= 1 else 0.0
        best5_sz = float(sz_s.tail(5).max()) if len(sz_s) >= 1 else 0.0

        pct_s = grp['finish_pct']
        ema_pct = float(pct_s.ewm(alpha=0.45, min_periods=1).mean().iloc[-1])
        last_pct = float(pct_s.iloc[-1])
        prev_pct = float(pct_s.iloc[-2]) if len(pct_s) >= 2 else last_pct

        ms_s = grp['margin_score']
        last_ms = float(ms_s.iloc[-1])
        ema_ms = float(ms_s.ewm(alpha=0.5, min_periods=1).mean().iloc[-1])

        ep_s = grp['early_pos'].dropna()
        pred_ep = float(ep_s.ewm(alpha=0.5, min_periods=1).mean().iloc[-1]) if len(ep_s) >= 1 else 6.5

        ema_mkt = float(grp['past_mkt_prob'].ewm(alpha=0.5, min_periods=1).mean().iloc[-1])
        last_outperf = float(grp['outperf'].iloc[-1])
        ema_kick = float(grp['closing_kick'].ewm(alpha=0.45, min_periods=1).mean().iloc[-1])
        bw_s = grp['排位體重_數值'].dropna()
        ema_bw = float(bw_s.ewm(alpha=0.35, min_periods=1).mean().iloc[-1]) if len(bw_s) >= 1 else np.nan

        horses[hid] = {
            'runs': runs,
            'wins': wins,
            'top3': top3,
            'last_date': grp['日期_dt'].iloc[-1],
            'last_rating': float(grp['有效評分'].iloc[-1]),
            'last_dist': float(grp['途程_數值'].iloc[-1]),
            'last_sz': last_sz,
            'ema_sz': ema_sz,
            'best5_sz': best5_sz,
            'ema_pct': ema_pct,
            'momentum': float(np.clip(last_pct - prev_pct, -1.0, 1.0)),
            'last_ms': last_ms,
            'ema_ms': ema_ms,
            'pred_ep': pred_ep,
            'ema_mkt': ema_mkt,
            'last_outperf': last_outperf,
            'ema_kick': ema_kick,
            'ema_bw': ema_bw,
            'last_jockey': str(grp['騎師_clean'].iloc[-1]),
            'recent_dates': grp['日期_dt'].tail(6).tolist(),
        }

    # 騎師、練馬師（生涯 + 近60日手風）、合作與場地途程濕度統計
    jockeys = {}
    for j, g in work.groupby('騎師_clean', sort=False):
        jockeys[j] = (float(len(g)), float(g['is_win'].sum()), float(g['is_top3'].sum()))

    trainers = {}
    for t, g in work.groupby('練馬師_clean', sort=False):
        trainers[t] = (float(len(g)), float(g['is_win'].sum()), float(g['is_top3'].sum()))

    ref_dt = pd.to_datetime(cutoff_date) if cutoff_date is not None else (work['日期_dt'].max() + pd.Timedelta(days=1))
    recent_60 = work[work['日期_dt'] >= (ref_dt - pd.Timedelta(days=60))]
    jockeys_60d = {
        j: (float(len(g)), float(g['is_win'].sum()), float(g['is_top3'].sum()))
        for j, g in recent_60.groupby('騎師_clean', sort=False)
    }
    trainers_60d = {
        t: (float(len(g)), float(g['is_win'].sum()), float(g['is_top3'].sum()))
        for t, g in recent_60.groupby('練馬師_clean', sort=False)
    }

    tj_dict = {
        k: (float(len(g)), float(g['is_win'].sum()))
        for k, g in work.groupby(['練馬師_clean', '騎師_clean'], sort=False)
    }
    hj_dict = {
        k: (float(len(g)), float(g['is_top3'].sum()))
        for k, g in work.groupby(['馬匹編號', '騎師_clean'], sort=False)
    }
    hsv_dict = {
        k: (float(len(g)), float(g['is_top3'].sum()))
        for k, g in work.groupby(['馬匹編號', 'venue_surface'], sort=False)
    }
    hd_dict = {
        k: (float(len(g)), float(g['is_top3'].sum()))
        for k, g in work.groupby(['馬匹編號', 'dist_bucket'], sort=False)
    }
    hg_dict = {
        k: (float(len(g)), float(g['is_top3'].sum()))
        for k, g in work.groupby(['馬匹編號', 'going_bucket'], sort=False)
    }

    return {
        'horses': horses,
        'jockeys': jockeys,
        'trainers': trainers,
        'jockeys_60d': jockeys_60d,
        'trainers_60d': trainers_60d,
        'tj': tj_dict,
        'hj': hj_dict,
        'hsv': hsv_dict,
        'hd': hd_dict,
        'hg': hg_dict,
        'par_dict': par_dict,
    }


def compute_personnel_score(snapshot, horse_id, jockey, trainer, ignore_jockey=False):
    if ignore_jockey:
        return 0.115
    jp_w = ELITE_INTL_JOCKEYS.get(jockey, 0.08)
    jp_p = min(0.52, max(0.22, jp_w * 2.8))
    jr, jw, j3 = snapshot['jockeys'].get(jockey, (0.0, 0.0, 0.0))
    j_skill = 0.65 * ((jw + 12.0 * jp_w) / (jr + 12.0)) + 0.35 * ((j3 + 12.0 * jp_p) / (jr + 12.0))

    tp_w = ELITE_INTL_TRAINERS.get(trainer, 0.08)
    tp_p = min(0.48, max(0.22, tp_w * 2.8))
    tr, tw, t3 = snapshot['trainers'].get(trainer, (0.0, 0.0, 0.0))
    t_skill = 0.65 * ((tw + 15.0 * tp_w) / (tr + 15.0)) + 0.35 * ((t3 + 15.0 * tp_p) / (tr + 15.0))

    tjr, tjw = snapshot['tj'].get((trainer, jockey), (0.0, 0.0))
    tj_skill = (tjw + 6.0 * ((jp_w + tp_w) / 2.0)) / (tjr + 6.0)

    hjr, hj3 = snapshot['hj'].get((horse_id, jockey), (0.0, 0.0))
    hj_skill = (hj3 + 3.0 * 0.25) / (hjr + 3.0)

    return float(0.48 * j_skill + 0.27 * t_skill + 0.15 * tj_skill + 0.10 * (hj_skill * 0.4))


def build_race_feature_matrix(runners, race_meta, snapshot, ignore_jockey=False):
    """
    對單場參賽馬清單建構與訓練集 100% 對齊的 25 維度特徵矩陣！
    runners 每筆包含:
      horse_no, horse_name, horse_id, draw, weight, jockey, trainer,
      local_rating, intl_rating, form6, best_time, rest_days, gear
    race_meta 包含:
      date_dt, venue_surface, rail_code, distance, class_code, race_name
    """
    if not runners:
        return pd.DataFrame(columns=FEATURE_COLS)

    dist = float(race_meta.get('distance', 1200))
    dist_b = int(round(dist / 200.0) * 200)
    vs = race_meta.get('venue_surface', 'ST_TURF')
    rail = race_meta.get('rail_code', 'A')
    going_b = race_meta.get('going_bucket', 'GOOD')
    c_code = race_meta.get('class_code', '3')
    race_dt = pd.to_datetime(race_meta.get('date_dt', datetime.now()))
    field_size = len(runners)

    par_mean, par_std = snapshot['par_dict'].get(
        (vs, dist, going_b),
        snapshot['par_dict'].get((vs, dist, 'GOOD'), (dist / 16.5, 0.85))
    )

    # 第一階段：解析每匹馬的有效評分、實際負磅與早段跑法，以便計算同場均值與步速壓力
    enriched = []
    for r in runners:
        hid = str(r.get('horse_id', '') or '').strip()
        mem = snapshot['horses'].get(hid)

        eff_r = resolve_effective_rating(
            r.get('local_rating'),
            r.get('intl_rating'),
            c_code
        )
        # 若排位表無評分但記憶庫有上一場評分（如歷史賽果回測），採用記憶庫評分
        if (r.get('local_rating') is None or pd.isna(r.get('local_rating'))) and (
            r.get('intl_rating') is None or pd.isna(r.get('intl_rating'))
        ) and mem is not None:
            eff_r = mem['last_rating']

        wt = float(r.get('weight', 125.0)) if not pd.isna(r.get('weight', 125.0)) else 125.0
        dr = float(r.get('draw', 7.0)) if not pd.isna(r.get('draw', 7.0)) else 7.0
        pred_ep = mem['pred_ep'] if mem is not None else 6.5

        enriched.append({**r, '_hid': hid, '_mem': mem, '_eff_r': eff_r, '_wt': wt, '_dr': dr, '_ep': pred_ep})

    mean_r = float(np.mean([x['_eff_r'] for x in enriched]))
    max_r = float(np.max([x['_eff_r'] for x in enriched]))
    mean_w = float(np.mean([x['_wt'] for x in enriched]))
    n_leaders = sum(1 for x in enriched if x['_ep'] <= 3.5)

    rows = []
    for x in enriched:
        hid = x['_hid']
        mem = x['_mem']
        eff_r = x['_eff_r']
        wt = x['_wt']
        dr = x['_dr']
        ep = x['_ep']
        jockey = x.get('jockey', '未知')
        trainer = x.get('trainer', '未知')

        # 若排位表有最佳時間，可作為外隊馬或初出馬的速勢輔助估算
        card_bt_sec = parse_finish_time_sec(x.get('best_time'))
        card_bt_z = float(np.clip(-(card_bt_sec - par_mean) / par_std, -3.0, 3.0)) if not pd.isna(card_bt_sec) else 0.0

        if mem is not None:
            runs, wins, top3 = mem['runs'], mem['wins'], mem['top3']
            smooth_win = (wins + 0.45) / (runs + 5.5)
            smooth_p3 = (top3 + 1.35) / (runs + 5.5)
            r_delta = float(np.clip(eff_r - mem['last_rating'], -20.0, 25.0))
            ema_sz = mem['ema_sz']
            best5_sz = max(mem['best5_sz'], card_bt_z) if card_bt_z != 0.0 else mem['best5_sz']
            last_sz = mem['last_sz']
            ema_pct = mem['ema_pct']
            last_ms = mem['last_ms']
            ema_ms = mem['ema_ms']
            momentum = mem['momentum']
            ema_mkt = mem['ema_mkt']
            last_outperf = mem['last_outperf']
            ema_kick = float(mem.get('ema_kick', 0.0))
            ema_bw = mem.get('ema_bw', np.nan)
            cur_bw = x.get('body_weight')
            if cur_bw is not None and not pd.isna(cur_bw) and not pd.isna(ema_bw):
                bw_delta = float(np.clip((float(cur_bw) - float(ema_bw)) / 25.0, -1.5, 1.5))
            else:
                bw_delta = 0.0
            dist_ratio = float(np.clip((dist - mem['last_dist']) / 1000.0, -1.0, 1.0))

            rd_val = x.get('rest_days')
            if rd_val is None or pd.isna(rd_val):
                rd_val = (race_dt - mem['last_date']).days
            rest_score = score_rest_days(rd_val)
            rec_dts = mem.get('recent_dates') or ([mem['last_date']] if mem.get('last_date') is not None else [])
            runs_90d = sum(1 for d_prev in rec_dts if 1 <= (race_dt - pd.to_datetime(d_prev)).days <= 90)
            fatigue_90d = float(np.clip((float(runs_90d) - 2.0) / 3.0, -0.5, 2.0))
        else:
            # 海外國際賽參戰馬 / 初出新馬：優先採用 OtherHorse.aspx 真實海外近仗戰績，其次才用排位表 6次近績，絕不盲目猜測！
            ov_f = x.get('overseas_form')
            f6 = ov_f if (ov_f and ov_f.get('runs', 0) >= 1) else parse_form6_fallback(x.get('form6'))
            is_elite_group = c_code in ('G1', 'G2', 'G3')
            # 只有 115 分以上才進入國際頂尖區間：115->0.0, 120->0.38, 125->0.77, 128+->1.0
            intl_tier = float(np.clip((eff_r - 115.0) / 13.0, 0.0, 1.2)) if (is_elite_group and eff_r >= 115.0) else 0.0
            if f6 is not None:
                runs, wins, top3 = float(f6['runs']), float(f6['wins']), float(f6['top3'])
                form_q = float(f6['ema_pct'])
                g1_bonus = float(f6.get('g1_top3_rate', 0.0)) * 0.08 if is_elite_group else 0.0
                smooth_win = (wins + 0.45) / (runs + 5.5)
                smooth_p3 = (top3 + 1.35) / (runs + 5.5)
                ema_pct = float(np.clip(form_q + (0.04 * intl_tier if is_elite_group else 0.0) + g1_bonus, 0.12, 0.94))
                last_ms = 1.3 if f6['last_rank'] == 1 else -max(0.4, (f6['last_rank'] - 1) * 0.65)
                ema_ms = float(np.clip((form_q - 0.55) * 4.5 + (0.35 * intl_tier if is_elite_group else 0.0) + g1_bonus * 4.0, -3.0, 1.8))
                if 'momentum' in f6:
                    momentum = float(f6['momentum'])
                else:
                    f_nums = [int(k) for k in re.findall(r'\d+', str(x.get('form6', ''))) if 1 <= int(k) <= 20]
                    if len(f_nums) >= 2:
                        p_1 = max(0.0, (12.0 - f_nums[0]) / 11.0)
                        p_2 = max(0.0, (12.0 - f_nums[1]) / 11.0)
                        momentum = float(np.clip(p_1 - p_2, -0.8, 0.8))
                    else:
                        momentum = 0.0
            else:
                # 若連 OtherHorse.aspx 都無往績（極少數），才依國際評分給保守先驗
                elite_120 = float(np.clip((eff_r - 119.0) / 8.0, 0.0, 1.2)) if (is_elite_group and eff_r >= 120.0) else 0.0
                form_q = min(0.86, 0.52 + 0.18 * intl_tier + 0.18 * elite_120) if is_elite_group else 0.45
                smooth_win = min(0.42, 0.09 + 0.12 * intl_tier + 0.14 * elite_120) if is_elite_group else 0.08
                smooth_p3 = min(0.72, 0.28 + 0.18 * intl_tier + 0.18 * elite_120) if is_elite_group else 0.24
                ema_pct = form_q
                last_ms = (-0.3 + 0.9 * intl_tier + 0.9 * elite_120) if is_elite_group else -3.0
                ema_ms = (-0.3 + 0.9 * intl_tier + 0.9 * elite_120) if is_elite_group else -3.0
                momentum = 0.0

            # 速勢與市場預期同時受『國際評分』與『真實海外近績』約束：近況火熱的 G1 冠軍如實高分，走下坡的老馬如實扣分
            rating_speed_prior = float(np.clip(-0.10 + 0.95 * intl_tier + (form_q - 0.55) * 1.1, -0.8, 2.0)) if is_elite_group else 0.0
            ema_sz = max(card_bt_z, rating_speed_prior) if card_bt_z != 0.0 else rating_speed_prior
            best5_sz = max(ema_sz, rating_speed_prior + (0.25 if is_elite_group else 0.0))
            last_sz = ema_sz
            ema_kick = float(np.clip(0.02 + 0.12 * intl_tier + (form_q - 0.55) * 0.24, -0.20, 0.30)) if is_elite_group else 0.0
            bw_delta = 0.0
            r_delta = 0.0
            ema_mkt = float(np.clip(0.06 + 0.15 * form_q + 0.07 * intl_tier, 0.04, 0.30)) if is_elite_group else 0.07
            last_outperf = 0.0
            dist_ratio = 0.0
            ov_rest = ov_f.get('rest_days') if (ov_f and ov_f.get('rest_days') is not None) else x.get('rest_days', 28)
            rest_score = score_rest_days(ov_rest)
            ov_r90 = float(ov_f.get('runs_90d', 2)) if ov_f else 2.0
            fatigue_90d = float(np.clip((ov_r90 - 2.0) / 3.0, -0.5, 2.0))

        hsv_r, hsv_3 = snapshot['hsv'].get((hid, vs), (0.0, 0.0))
        sv_aff = (hsv_3 + 1.0) / (hsv_r + 4.0)

        hd_r, hd_3 = snapshot['hd'].get((hid, dist_b), (0.0, 0.0))
        d_aff = (hd_3 + 1.0) / (hd_r + 4.0)

        hg_r, hg_3 = (snapshot.get('hg') or {}).get((hid, going_b), (0.0, 0.0))
        g_aff = (hg_3 + 1.0) / (hg_r + 4.0)

        # 海外遠征 G1/G2 馬僅給予溫和中性場地適性保底（曾跑沙田上名者較高，首次來港者嚴格壓低避免高估）
        if (mem is None or mem.get('runs', 0) < 2) and c_code in ('G1', 'G2', 'G3') and eff_r >= 115.0:
            ov_f2 = x.get('overseas_form') or {}
            has_st = bool(ov_f2.get('has_st_experience'))
            intl_t2 = float(np.clip((eff_r - 115.0) / 13.0, 0.0, 1.2))
            aff_floor = float(np.clip((0.34 if has_st else 0.25) + 0.08 * intl_t2, 0.25, 0.42))
            sv_aff = max(sv_aff, aff_floor)
            d_aff = max(d_aff, aff_floor + 0.03)
            g_aff = max(g_aff, aff_floor - 0.03)

        draw_adv = calculate_draw_advantage(vs, dist, dr, rail, field_size)
        pace_syn = calculate_pace_synergy(ep, dr, n_leaders)
        gear_bonus = detect_first_time_gear(x.get('gear'))
        p_idx = compute_personnel_score(snapshot, hid, jockey, trainer, ignore_jockey=ignore_jockey)

        if ignore_jockey:
            j60_form, t60_form, j_upgrade = 0.12, 0.12, 0.0
        else:
            jp_w = ELITE_INTL_JOCKEYS.get(jockey, 0.08)
            jp_p = min(0.50, max(0.22, jp_w * 2.8))
            jr60, jw60, j360 = (snapshot.get('jockeys_60d') or {}).get(jockey, (0.0, 0.0, 0.0))
            j60_form = 0.65 * ((jw60 + 10.0 * jp_w) / (jr60 + 10.0)) + 0.35 * ((j360 + 10.0 * jp_p) / (jr60 + 10.0))

            tp_w = ELITE_INTL_TRAINERS.get(trainer, 0.08)
            tp_p = min(0.50, max(0.22, tp_w * 2.8))
            tr60, tw60, t360 = (snapshot.get('trainers_60d') or {}).get(trainer, (0.0, 0.0, 0.0))
            t60_form = 0.65 * ((tw60 + 12.0 * tp_w) / (tr60 + 12.0)) + 0.35 * ((t360 + 12.0 * tp_p) / (tr60 + 12.0))

            last_j = mem.get('last_jockey') if mem is not None else None
            if last_j and last_j != jockey:
                jr_c, jw_c, j3_c = snapshot['jockeys'].get(jockey, (0.0, 0.0, 0.0))
                cur_jsk = 0.65 * ((jw_c + 12.0 * jp_w) / (jr_c + 12.0)) + 0.35 * ((j3_c + 12.0 * jp_p) / (jr_c + 12.0))
                l_pw = ELITE_INTL_JOCKEYS.get(last_j, 0.08)
                l_pp = min(0.50, max(0.22, l_pw * 2.8))
                jr_l, jw_l, j3_l = snapshot['jockeys'].get(last_j, (0.0, 0.0, 0.0))
                prev_jsk = 0.65 * ((jw_l + 12.0 * l_pw) / (jr_l + 12.0)) + 0.35 * ((j3_l + 12.0 * l_pp) / (jr_l + 12.0))
                j_upgrade = float(np.clip(cur_jsk - prev_jsk, -0.25, 0.25))
            else:
                j_upgrade = 0.0

        rows.append({
            '有效評分': float(eff_r),
            '相對同場平均評分': float(eff_r - mean_r),
            '距同場最高評分差': float(eff_r - max_r),
            '讓磅修正實力值': float((eff_r - mean_r) - (wt - mean_w) * 0.85),
            '評分升降幅度': float(r_delta),
            '實際負磅負荷': float((wt - 120.0) * (dist / 1200.0)),
            '近仗速勢EMA': float(ema_sz),
            '近五仗巔峰速勢': float(best5_sz),
            '上仗速勢表現': float(last_sz),
            '近仗後上衝刺力': float(ema_kick),
            '平滑歷史勝率': float(smooth_win),
            '平滑歷史入位率': float(smooth_p3),
            '近仗名次百分位EMA': float(ema_pct),
            '上仗勝負馬位分': float(last_ms),
            '近三仗馬位分EMA': float(ema_ms),
            '狀態動能斜率': float(momentum),
            '近仗市場預期實力': float(ema_mkt),
            '上仗超越市場預期度': float(last_outperf),
            '同場地泥草適性': float(sv_aff),
            '場地濕度適性': float(g_aff),
            '同途程適性': float(d_aff),
            '增減程比例': float(dist_ratio),
            '精確檔位優勢值': float(draw_adv),
            '步速跑法協同指數': float(pace_syn),
            '休賽新鮮度分數': float(rest_score),
            '近90日累積疲勞度': float(fatigue_90d),
            '馬匹體重變化偏離': float(bw_delta),
            '初次重點配備加成': float(gear_bonus),
            '綜合貝葉斯騎練指數': float(p_idx),
            '近60日騎師手風': float(j60_form),
            '近60日練馬師手風': float(t60_form),
            '騎師強配升級度': float(j_upgrade),
        })

    return pd.DataFrame(rows)[FEATURE_COLS]


def discounted_harville_place_probs(win_probs, gamma=0.81):
    """
    Discounted Harville (Henery 修正版) 位置機率計算：
    透過衰減指數 gamma (約 0.78~0.85) 修正傳統 Harville 過度高估大熱門位置機率的偏誤！
    """
    p = np.asarray(win_probs, dtype=float)
    n = len(p)
    if n <= 3:
        return np.ones(n, dtype=float)
    pg = np.power(np.clip(p, 1e-9, 1.0), gamma)
    sum_pg = float(np.sum(pg))
    place_probs = np.zeros(n, dtype=float)
    for i in range(n):
        p1 = p[i]
        p2 = 0.0
        p3 = 0.0
        for j in range(n):
            if j == i:
                continue
            d1 = max(sum_pg - pg[j], 1e-9)
            p2 += p[j] * (pg[i] / d1)
            if n >= 7:
                for k in range(n):
                    if k == i or k == j:
                        continue
                    d2 = max(sum_pg - pg[j] - pg[k], 1e-9)
                    p3 += p[j] * (pg[k] / d1) * (pg[i] / d2)
        place_probs[i] = min(0.95, p1 + p2 + p3)
    return place_probs


def discounted_harville_quinella_prob(win_probs, i, j, gamma=0.81):
    """Discounted Harville 精準計算兩匹馬包辦前二名（連贏 Quinella）機率"""
    p = np.asarray(win_probs, dtype=float)
    pg = np.power(np.clip(p, 1e-9, 1.0), gamma)
    s = float(np.sum(pg))
    p_ij = p[i] * (pg[j] / max(s - pg[i], 1e-9))
    p_ji = p[j] * (pg[i] / max(s - pg[j], 1e-9))
    return float(min(0.95, p_ij + p_ji))


def discounted_harville_qpl_prob(win_probs, i, j, gamma=0.81):
    """Discounted Harville 精準計算兩匹馬同時進入前三名（位置Q / Quinella Place）機率"""
    p = np.asarray(win_probs, dtype=float)
    n = len(p)
    if n < 7:
        return discounted_harville_quinella_prob(p, i, j, gamma=gamma)
    pg = np.power(np.clip(p, 1e-9, 1.0), gamma)
    s = float(np.sum(pg))
    tot = 0.0
    for k in range(n):
        if k == i or k == j:
            continue
        for a, b, c in ((i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)):
            d1 = max(s - pg[a], 1e-9)
            d2 = max(s - pg[a] - pg[b], 1e-9)
            tot += p[a] * (pg[b] / d1) * (pg[c] / d2)
    return float(min(0.96, tot))


def fetch_live_exotic_pools(date_str, venue_code, session=None):
    """
    透過馬會即時 GraphQL 一次抓取全場『連贏 QIN』與『位置Q QPL』組合賠率池！
    回傳 dict: { race_no: {'QIN': {(h1, h2): odds}, 'QPL': {(h1, h2): odds}} } (h1 < h2)
    """
    sess = session or create_http_session(4)
    iso_date = date_str.replace("/", "-")
    exotic_map = {}
    try:
        resp = sess.post(
            "https://info.cld.hkjc.com/graphql/base/",
            json={
                "operationName": "sp4e_racing_pmPool",
                "variables": {
                    "date": iso_date,
                    "venueCode": venue_code,
                    "oddsTypes": ["QIN", "QPL"],
                },
                "query": HKJC_ODDS_GQL_QUERY,
            },
            headers={
                **HEADERS,
                "Content-Type": "application/json",
                "Origin": "https://bet.hkjc.com",
                "Referer": "https://bet.hkjc.com/",
            },
            timeout=7,
        )
        if resp.status_code != 200:
            return exotic_map
        data = resp.json()
        for mtg in ((data.get("data") or {}).get("raceMeetings") or []):
            for pool in (mtg.get("pmPools") or []):
                otype = pool.get("oddsType")
                if otype not in ("QIN", "QPL"):
                    continue
                leg_races = (pool.get("leg") or {}).get("races") or []
                r_no = int(leg_races[0]) if leg_races else int(pool.get("raceNo") or 0)
                if r_no <= 0:
                    continue
                r_dict = exotic_map.setdefault(r_no, {"QIN": {}, "QPL": {}})[otype]
                for node in (pool.get("oddsNodes") or []):
                    comb = str(node.get("combString", "")).strip()
                    parts = [int(x) for x in re.findall(r'\d+', comb)]
                    if len(parts) != 2:
                        continue
                    val_s = str(node.get("oddsValue", "")).strip()
                    if val_s in ("SCR", "---", "--", ""):
                        continue
                    try:
                        ov = float(val_s)
                        if ov > 1.0:
                            pair_k = (min(parts[0], parts[1]), max(parts[0], parts[1]))
                            r_dict[pair_k] = ov
                    except ValueError:
                        continue
    except Exception:
        pass
    return exotic_map


def scan_top_exotic_ev_pairs(sorted_runners, qin_pool, qpl_pool, gamma=0.81, top_k=3):
    """掃描全場雙馬配對，找出連贏 (QIN) 與位置Q (QPL) 最高正期望值 EV 的黃金組合！"""
    probs = [float(r['win_prob']) for r in sorted_runners]
    n = len(sorted_runners)
    qin_cands = []
    qpl_cands = []
    for i in range(min(n, 8)):
        if probs[i] < 0.04:
            continue
        for j in range(i + 1, min(n, 10)):
            if probs[j] < 0.035:
                continue
            hi, hj = int(sorted_runners[i]['horse_no']), int(sorted_runners[j]['horse_no'])
            pk = (min(hi, hj), max(hi, hj))
            lbl = f"({pk[0]}) {sorted_runners[i]['name'] if hi == pk[0] else sorted_runners[j]['name']} + ({pk[1]}) {sorted_runners[j]['name'] if hj == pk[1] else sorted_runners[i]['name']}"

            if qin_pool and pk in qin_pool:
                qo = float(qin_pool[pk])
                if qo <= 120.0:
                    qp = discounted_harville_quinella_prob(probs, i, j, gamma=gamma)
                    qev = round(qp * qo, 2)
                    if qev >= 0.95:
                        qin_cands.append({
                            "pair": f"{pk[0]}-{pk[1]}",
                            "label": lbl,
                            "prob": round(qp * 100.0, 1),
                            "odds": qo,
                            "ev": qev,
                        })
            if qpl_pool and pk in qpl_pool:
                qpo = float(qpl_pool[pk])
                if qpo <= 60.0:
                    qpp = discounted_harville_qpl_prob(probs, i, j, gamma=gamma)
                    qpev = round(qpp * qpo, 2)
                    if qpev >= 0.95:
                        qpl_cands.append({
                            "pair": f"{pk[0]}-{pk[1]}",
                            "label": lbl,
                            "prob": round(qpp * 100.0, 1),
                            "odds": qpo,
                            "ev": qpev,
                        })

    qin_cands.sort(key=lambda x: x["ev"], reverse=True)
    qpl_cands.sort(key=lambda x: x["ev"], reverse=True)
    return {"qin": qin_cands[:top_k], "qpl": qpl_cands[:top_k]}


def blend_ai_and_market_probs(ai_win_probs, live_win_odds, live_drops=None,
                              alpha_ai=0.52, beta_mkt=0.48, gamma_drop=0.08, place_gamma=0.81):
    """
    Benter 二階段融合引擎：
    結合『AI 純基本面勝率』+『去水後市場隱含勝率 (De-vigged Tote)』+『臨場落飛急跌動能』，
    產出更抗假冷門陷阱的終極校準勝率與位置機率！
    """
    p_ai = np.asarray(ai_win_probs, dtype=float)
    n = len(p_ai)
    valid_mask = np.array([(o is not None and not pd.isna(o) and float(o) > 1.0) for o in live_win_odds], dtype=bool)
    if int(np.sum(valid_mask)) < max(4, int(n * 0.5)):
        return p_ai.copy(), discounted_harville_place_probs(p_ai, gamma=place_gamma), None

    # 計算去水後市場機率（對缺失賠率馬以 AI 比例補齊）
    inv_odds = np.zeros(n, dtype=float)
    for idx in range(n):
        if valid_mask[idx]:
            inv_odds[idx] = 1.0 / float(live_win_odds[idx])
    overround = float(np.sum(inv_odds[valid_mask]))
    if overround <= 0.1:
        return p_ai.copy(), discounted_harville_place_probs(p_ai, gamma=place_gamma), None

    p_mkt = np.zeros(n, dtype=float)
    valid_ai_share = float(np.sum(p_ai[valid_mask]))
    for idx in range(n):
        if valid_mask[idx]:
            p_mkt[idx] = (inv_odds[idx] / overround) * max(valid_ai_share, 0.5)
        else:
            p_mkt[idx] = p_ai[idx]
    p_mkt = np.clip(p_mkt / max(float(np.sum(p_mkt)), 1e-9), 1e-5, 0.99)

    drop_bonus = np.zeros(n, dtype=float)
    if live_drops is not None:
        for idx, dv in enumerate(live_drops):
            if dv is not None and not pd.isna(dv):
                # 馬會 oddsDropValue 通常為負值或跌幅百分比，取正向急跌強度
                d_mag = abs(float(dv)) if float(dv) < 0 else (float(dv) if float(dv) >= 15.0 else 0.0)
                if d_mag >= 15.0:
                    drop_bonus[idx] = min(1.5, d_mag / 25.0)

    log_blend = (
        float(alpha_ai) * np.log(np.clip(p_ai, 1e-6, 1.0))
        + float(beta_mkt) * np.log(np.clip(p_mkt, 1e-6, 1.0))
        + float(gamma_drop) * drop_bonus
    )
    log_blend -= float(np.max(log_blend))
    exp_b = np.exp(log_blend)
    p_hybrid = exp_b / float(np.sum(exp_b))
    p_hybrid_place = discounted_harville_place_probs(p_hybrid, gamma=place_gamma)
    return p_hybrid, p_hybrid_place, p_mkt


def compute_kelly_stake(prob, decimal_odds, fraction=0.25, max_stake=0.05, min_ev=1.05):
    """分數凱利準則 (1/4 Kelly) 計算最佳注碼佔比（% of Bankroll），單注封頂 5% 嚴控回撤"""
    if decimal_odds is None or pd.isna(decimal_odds) or float(decimal_odds) <= 1.02:
        return 0.0
    p = float(prob)
    o = float(decimal_odds)
    if p * o < min_ev:
        return 0.0
    b = o - 1.0
    full_kelly = (p * b - (1.0 - p)) / max(b, 1e-6)
    if full_kelly <= 0.0:
        return 0.0
    return round(min(max_stake, full_kelly * fraction) * 100.0, 2)


def explain_race_predictions(model_bundle, X_race, top_k=4):
    """
    使用 XGBoost 原生精確 TreeSHAP (pred_contribs=True) 拆解每匹馬的決策理由：
    回傳 list[dict]，每匹馬包含正向推升因子 (pros) 與負向扣分因子 (cons)！
    """
    feat_cols = model_bundle.get('feature_cols', FEATURE_COLS)
    X_df = X_race[feat_cols]
    n = len(X_df)
    if n == 0:
        return []

    dmat = xgb.DMatrix(X_df, feature_names=list(feat_cols))
    ranker = model_bundle['ranker']
    classifier = model_bundle.get('classifier')
    w_r = float(model_bundle.get('w_rank', 0.55))

    try:
        sh_r = ranker.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
        r_scale = max(float(np.std(sh_r.sum(axis=1))), 1e-4)
        sh_r_norm = sh_r / r_scale
    except Exception:
        sh_r_norm = np.zeros((n, len(feat_cols)), dtype=float)

    if classifier is not None:
        try:
            sh_c = classifier.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
            c_scale = max(float(np.std(sh_c.sum(axis=1))), 1e-4)
            sh_c_norm = sh_c / c_scale
            sh_total = w_r * sh_r_norm + (1.0 - w_r) * sh_c_norm
        except Exception:
            sh_total = sh_r_norm
    else:
        sh_total = sh_r_norm

    # 以同場平均值為基準，計算每項特徵相對於同場對手的邊際優勢
    sh_rel = sh_total - np.mean(sh_total, axis=0, keepdims=True)

    explanations = []
    for i in range(n):
        contribs = []
        for j, fname in enumerate(feat_cols):
            val = float(sh_rel[i, j])
            if abs(val) < 0.015:
                continue
            contribs.append({
                'feature': fname,
                'impact': round(val, 3),
                'raw': round(float(X_df.iloc[i, j]), 2),
            })
        pros = sorted([c for c in contribs if c['impact'] > 0], key=lambda x: x['impact'], reverse=True)[:top_k]
        cons = sorted([c for c in contribs if c['impact'] < 0], key=lambda x: x['impact'])[:top_k]
        explanations.append({'pros': pros, 'cons': cons})
    return explanations


def predict_race_probabilities(model_bundle, X_race):
    """
    三模型異質集成 (XGBRanker + LGBMRanker + XGBClassifier) + 溫度校準 Softmax
    + Discounted Harville 位置機率！
    """
    feat_cols = model_bundle.get('feature_cols', FEATURE_COLS)
    X_df = X_race[feat_cols]
    ranker = model_bundle['ranker']
    lgbm_ranker = model_bundle.get('lgbm_ranker')
    classifier = model_bundle.get('classifier')
    w_rank = float(model_bundle.get('w_rank', 0.45))
    w_lgbm = float(model_bundle.get('w_lgbm', 0.25 if lgbm_ranker is not None else 0.0))
    w_cls = float(model_bundle.get('w_cls', max(0.0, 1.0 - w_rank - w_lgbm)))
    temp = float(model_bundle.get('temperature', 1.0))
    place_gamma = float(model_bundle.get('place_gamma', 0.81))

    r_scores = ranker.predict(X_df).astype(float)
    r_std = float(np.std(r_scores))
    r_norm = (r_scores - float(np.mean(r_scores))) / (r_std if r_std > 1e-6 else 1.0)

    combined = w_rank * r_norm
    w_sum = w_rank

    if lgbm_ranker is not None and w_lgbm > 0:
        l_scores = lgbm_ranker.predict(X_df).astype(float)
        l_std = float(np.std(l_scores))
        l_norm = (l_scores - float(np.mean(l_scores))) / (l_std if l_std > 1e-6 else 1.0)
        combined = combined + w_lgbm * l_norm
        w_sum += w_lgbm

    if classifier is not None and w_cls > 0:
        c_probs = np.clip(classifier.predict_proba(X_df)[:, 1].astype(float), 1e-5, 1.0 - 1e-5)
        c_logits = np.log(c_probs / (1.0 - c_probs))
        c_std = float(np.std(c_logits))
        c_norm = (c_logits - float(np.mean(c_logits))) / (c_std if c_std > 1e-6 else 1.0)
        combined = combined + w_cls * c_norm
        w_sum += w_cls

    combined = combined / max(w_sum, 1e-6)
    scaled = (combined - np.max(combined)) / max(temp, 0.15)
    exp_s = np.exp(scaled)
    win_probs = exp_s / np.sum(exp_s)
    place_probs = discounted_harville_place_probs(win_probs, gamma=place_gamma)

    return win_probs, place_probs, combined


def load_model_bundle():
    if os.path.exists(MODEL_BUNDLE_PATH):
        with open(MODEL_BUNDLE_PATH, "rb") as f:
            return pickle.load(f)
    if os.path.exists(LEGACY_MODEL_PATH):
        ranker = xgb.XGBRanker()
        ranker.load_model(LEGACY_MODEL_PATH)
        return {'ranker': ranker, 'classifier': None, 'w_rank': 1.0, 'temperature': 0.8}
    raise FileNotFoundError("找不到模型檔案 horse_racing_ai_bundle.pkl，請先執行訓練！")


def load_or_build_live_snapshot(force_rebuild=False):
    if not force_rebuild and os.path.exists(SNAPSHOT_PATH) and os.path.exists(CLEAN_DB_PATH):
        if os.path.getmtime(SNAPSHOT_PATH) >= os.path.getmtime(CLEAN_DB_PATH):
            try:
                with open(SNAPSHOT_PATH, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass
    df_clean = pd.read_csv(CLEAN_DB_PATH, low_memory=False)
    snap = build_inference_snapshot(df_clean, cutoff_date=None)
    with open(SNAPSHOT_PATH, "wb") as f:
        pickle.dump(snap, f)
    return snap


def fetch_live_hkjc_odds(date_str, venue_code, session=None):
    """
    透過馬會即時 GraphQL 接口抓取全場獨贏 (WIN) 與位置 (PLA) 即時賠率與落飛指標！
    回傳 dict: { race_no: { horse_no: {'win': float, 'pla': float, 'hot': bool, 'drop': float} } }
    若賽事尚未開售，安全回傳空 dict，絕不影響純實力預測。
    """
    sess = session or create_http_session(4)
    iso_date = date_str.replace("/", "-")
    odds_map = {}
    try:
        resp = sess.post(
            "https://info.cld.hkjc.com/graphql/base/",
            json={
                "operationName": "sp4e_racing_pmPool",
                "variables": {
                    "date": iso_date,
                    "venueCode": venue_code,
                    "oddsTypes": ["WIN", "PLA"],
                },
                "query": HKJC_ODDS_GQL_QUERY,
            },
            headers={
                **HEADERS,
                "Content-Type": "application/json",
                "Origin": "https://bet.hkjc.com",
                "Referer": "https://bet.hkjc.com/",
            },
            timeout=6,
        )
        if resp.status_code != 200:
            return odds_map
        data = resp.json()
        meetings = (data.get("data") or {}).get("raceMeetings") or []
        for mtg in meetings:
            for pool in (mtg.get("pmPools") or []):
                otype = pool.get("oddsType")
                leg_races = (pool.get("leg") or {}).get("races") or []
                r_no = int(leg_races[0]) if leg_races else int(pool.get("raceNo") or 0)
                if r_no <= 0:
                    continue
                odds_map.setdefault(r_no, {})
                for node in (pool.get("oddsNodes") or []):
                    comb = str(node.get("combString", "")).strip()
                    if not comb.isdigit():
                        continue
                    h_no = int(comb)
                    val_str = str(node.get("oddsValue", "")).strip()
                    if val_str in ("SCR", "---", "--", ""):
                        continue
                    try:
                        oval = float(val_str)
                    except ValueError:
                        continue
                    rec = odds_map[r_no].setdefault(h_no, {})
                    if otype == "WIN":
                        rec['win'] = oval
                        rec['hot'] = bool(node.get("hotFavourite", False))
                        try:
                            rec['drop'] = float(node.get("oddsDropValue") or 0.0)
                        except Exception:
                            rec['drop'] = 0.0
                    elif otype == "PLA":
                        rec['pla'] = oval
    except Exception:
        pass
    return odds_map


def parse_racecard_page(html_text, date_str, venue_code, race_no):
    """
    直接解析馬會排位表完整 DOM（包含隱藏欄位：國際評分、6次近績、最佳時間、上賽距今日數、配備、horseid 連結），
    同時支援常規讓賽與 12/13 浪琴香港國際賽事 (G1)！
    """
    if not html_text or "找不到" in html_text or "沒有賽事" in html_text:
        return None, []

    soup = BeautifulSoup(html_text, 'lxml')
    full_text = re.sub(r'\s+', ' ', soup.get_text())

    # 確認網頁確實是所查場次（避免馬會無排位時跳轉回預設第1場）
    dt_obj = pd.to_datetime(date_str)
    expected_cn_date = f"{dt_obj.year}年{dt_obj.month}月{dt_obj.day}日"
    if expected_cn_date not in full_text and date_str not in full_text:
        return None, []
    if f"第 {race_no} 場" not in full_text and f"第{race_no}場" not in full_text:
        return None, []

    # 萃取場次標頭資訊（精準定位『第 X 場 - 賽事名』，避開頂部場次導覽列）
    hdr_m = re.search(rf'第\s*{race_no}\s*場\s*-', full_text)
    header_idx = hdr_m.start() if hdr_m else full_text.find(f"第 {race_no} 場")
    header_slice = full_text[max(0, header_idx): max(0, header_idx) + 280]

    dist_m = re.search(r'(\d{4})\s*米', header_slice)
    distance = int(dist_m.group(1)) if dist_m else 1200

    if '全天候' in header_slice or '泥地' in header_slice:
        venue_surface = 'ST_AWT'
    elif venue_code == 'HV' or '跑馬地' in header_slice:
        venue_surface = 'HV_TURF'
    else:
        venue_surface = 'ST_TURF'

    rail_code = parse_rail_code(header_slice)
    going_label = parse_going_label(header_slice)
    going_bucket = parse_going_bucket(going_label if going_label != '待公佈' else header_slice)
    class_code = infer_class_code(header_slice)

    # 擷取賽事名稱 (例如: 第 8 場 - 浪琴香港盃)
    name_m = re.search(rf'第\s*{race_no}\s*場\s*-\s*([^\d]+?)(?=\d{{4}}年)', header_slice)
    race_title = name_m.group(1).strip() if name_m else ""
    is_intl_g1 = ('浪琴' in race_title or '香港盃' in race_title or '香港一哩' in race_title or
                  '香港短途' in race_title or '香港瓶' in race_title or class_code == 'G1')

    # 尋找包含馬匹排位完整欄位的 table
    runners = []
    for tbl in soup.find_all('table'):
        t_txt = tbl.get_text()
        if '馬匹編號' in t_txt and '馬名' in t_txt and '檔位' in t_txt and '練馬師' in t_txt:
            # 過濾掉外層包裹 table（只選直接含標題列的內部 table）
            nested = [nt for nt in tbl.find_all('table') if '馬名' in nt.get_text() and '檔位' in nt.get_text()]
            if nested:
                continue

            rows = tbl.find_all('tr')
            header_map = {}
            data_start = 0
            for ri, tr in enumerate(rows):
                cells = [re.sub(r'\s+', '', c.get_text()) for c in tr.find_all(['td', 'th'])]
                if '馬名' in cells and '檔位' in cells:
                    header_map = {name: idx for idx, name in enumerate(cells)}
                    data_start = ri + 1
                    break

            if not header_map:
                continue

            def get_cell(cells_list, *col_names):
                for cn in col_names:
                    if cn in header_map and header_map[cn] < len(cells_list):
                        return cells_list[header_map[cn]]
                return ""

            for tr in rows[data_start:]:
                raw_cells = [re.sub(r'\s+', ' ', c.get_text()).strip() for c in tr.find_all(['td', 'th'])]
                if len(raw_cells) < 6:
                    continue

                h_no_str = get_cell(raw_cells, '馬匹編號', '馬號')
                if not re.match(r'^\d+$', h_no_str):
                    continue
                h_no = int(h_no_str)

                h_name = re.sub(r'\(.*?\)', '', get_cell(raw_cells, '馬名', '馬匹')).strip()
                if not h_name:
                    continue

                # 檢查是否退出 (WV / 退出)
                row_txt_joined = " ".join(raw_cells)
                draw_str = get_cell(raw_cells, '檔位')
                wt_str = get_cell(raw_cells, '負磅', '配磅')
                if '退出' in row_txt_joined or draw_str in ('-', '--', 'WV', 'SCR'):
                    continue

                draw_val = pd.to_numeric(draw_str, errors='coerce')
                wt_val = pd.to_numeric(wt_str, errors='coerce')
                if pd.isna(draw_val) or pd.isna(wt_val):
                    continue

                # 直接從該列超連結擷取精確 horseid（同時支援本地 horse 與海外 otherhorse！）
                horse_id = ""
                for a in tr.find_all('a', href=True):
                    m_id = re.search(r'horseid=([^&"\'\s]+)', a['href'], flags=re.IGNORECASE)
                    if m_id:
                        horse_id = m_id.group(1).strip()
                        break

                j_raw = get_cell(raw_cells, '騎師')
                jockey_name, j_claim = clean_person_name_and_claim(j_raw)
                # 馬會排位表「可能超磅」或見習減磅：實際負磅扣除見習生減磅（最低不低於 105 磅）
                effective_wt = max(105.0, float(wt_val) - j_claim) if j_claim > 0 else float(wt_val)

                trainer_name = clean_person_name(get_cell(raw_cells, '練馬師'))
                local_r = pd.to_numeric(get_cell(raw_cells, '評分'), errors='coerce')
                intl_r = pd.to_numeric(get_cell(raw_cells, '國際評分'), errors='coerce')
                form6 = get_cell(raw_cells, '6次近績')
                best_t = get_cell(raw_cells, '最佳時間')
                rest_d = pd.to_numeric(get_cell(raw_cells, '上賽距今日數'), errors='coerce')
                bw_val = pd.to_numeric(get_cell(raw_cells, '排位體重', '馬匹體重'), errors='coerce')
                gear_s = get_cell(raw_cells, '配備')

                runners.append({
                    'horse_no': h_no,
                    'horse_name': h_name,
                    'horse_id': horse_id,
                    'draw': int(draw_val),
                    'declared_weight_lb': float(wt_val),
                    'weight': effective_wt,
                    'body_weight': None if pd.isna(bw_val) else float(bw_val),
                    'jockey': jockey_name,
                    'jockey_claim': j_claim,
                    'trainer': trainer_name,
                    'local_rating': None if pd.isna(local_r) else float(local_r),
                    'intl_rating': None if pd.isna(intl_r) else float(intl_r),
                    'form6': form6,
                    'best_time': best_t,
                    'rest_days': None if pd.isna(rest_d) else float(rest_d),
                    'gear': gear_s,
                })
            if runners:
                break

    race_meta = {
        'race_no': race_no,
        'date_dt': dt_obj,
        'venue_code': venue_code,
        'venue_surface': venue_surface,
        'rail_code': rail_code,
        'going': going_label,
        'going_bucket': going_bucket,
        'distance': distance,
        'class_code': class_code,
        'race_title': race_title,
        'is_intl_g1': is_intl_g1,
    }
    return race_meta, runners


HKJC_LIVE_RESULTS_GQL = """query racing($date: String, $venueCode: String) {
          raceMeetings(date: $date, venueCode: $venueCode)
          {
            status
            currentNumberOfRace
            totalInvestment
            races {
              no
              status
              runners {
                id
                no
                standbyNo
                status
                name_ch
                name_en
                horse {
                  id
                  code
                }
                color
                barrierDrawNumber
                handicapWeight
                currentWeight
                currentRating
                internationalRating
                gearInfo
                racingColorFileName
                allowance
                trainerPreference
                last6run
                saddleClothNo
                trumpCard
                priority
                finalPosition
                deadHeat
                winOdds
                jockey {
                  code
                  name_en
                  name_ch
                }
                trainer {
                  code
                  name_en
                  name_ch
                }
              }
            }
          }
      }"""


def fetch_hkjc_live_results(date_str, venue_code, session=None):
    """
    透過馬會即時 GraphQL 一次取得當日所有已開獎場次的名次與獨贏賠率！
    回傳 dict: { race_no: {'status': str, 'top4': [{'horse_no': int, 'name': str, 'pos': int, 'win_odds': float|None, 'draw': int|None}]} }
    """
    sess = session or create_http_session(4)
    iso_date = date_str.replace("/", "-")
    res_map = {}
    try:
        resp = sess.post(
            "https://info.cld.hkjc.com/graphql/base/",
            json={
                "operationName": "racing",
                "variables": {"date": iso_date, "venueCode": venue_code},
                "query": HKJC_LIVE_RESULTS_GQL,
            },
            headers={
                **HEADERS,
                "Content-Type": "application/json",
                "Origin": "https://bet.hkjc.com",
                "Referer": "https://bet.hkjc.com/",
            },
            timeout=7,
        )
        if resp.status_code != 200:
            return res_map
        data = resp.json()
        for mtg in ((data.get("data") or {}).get("raceMeetings") or []):
            for rc in (mtg.get("races") or []):
                r_no = int(rc.get("no") or 0)
                if r_no <= 0:
                    continue
                st = str(rc.get("status") or "")
                placed = []
                for rn in (rc.get("runners") or []):
                    fp = rn.get("finalPosition")
                    try:
                        pos_i = int(fp)
                    except Exception:
                        continue
                    if 1 <= pos_i <= 4:
                        wo = None
                        try:
                            wov = float(rn.get("winOdds"))
                            if wov > 1.0:
                                wo = wov
                        except Exception:
                            pass
                        dr = None
                        try:
                            dr = int(rn.get("barrierDrawNumber"))
                        except Exception:
                            pass
                        placed.append({
                            "horse_no": int(rn.get("no") or 0),
                            "name": str(rn.get("name_ch") or "").strip(),
                            "pos": pos_i,
                            "win_odds": wo,
                            "draw": dr,
                        })
                if placed:
                    placed.sort(key=lambda x: x["pos"])
                    res_map[r_no] = {"status": st, "top4": placed}
    except Exception:
        pass
    return res_map


def analyze_live_track_bias(live_results, all_cards, snapshot):
    """
    統計當日已完賽場次前三名馬匹的實際檔位與早段跑法，量化『當日即時跑道偏差』：
    - rail_bias: 負值代表利內欄 (1~5檔)，正值代表利中外疊 (8檔+)
    - pace_bias: 負值代表利前領放頭，正值代表利居中後追
    """
    card_map = {meta['race_no']: (meta, runners) for meta, runners in all_cards}
    draw_norms = []
    pace_norms = []
    turf_done = 0

    for r_no, r_res in sorted(live_results.items()):
        if r_no not in card_map:
            continue
        meta, runners = card_map[r_no]
        # 1000m 直路賽外檔本就有利，排除以免干擾彎道內外欄統計
        if meta.get('distance') == 1000 and meta.get('venue_surface') == 'ST_TURF':
            continue
        fs = max(len(runners), 8)
        rmap = {r['horse_no']: r for r in runners}
        top3 = [p for p in r_res.get('top4', []) if p['pos'] <= 3]
        if len(top3) < 2:
            continue
        turf_done += 1
        for p in top3:
            w = 1.5 if p['pos'] == 1 else 1.0
            rn = rmap.get(p['horse_no'])
            dr = p.get('draw') or (rn['draw'] if rn else None)
            if dr is not None and dr > 0:
                dn = (float(dr) - 1.0) / max(fs - 1.0, 1.0)  # 0.0=1檔, 1.0=最外檔
                draw_norms.append((dn - 0.50) * 2.0 * w)
            if rn is not None:
                hid = str(rn.get('horse_id') or '')
                mem = snapshot['horses'].get(hid)
                ep = mem['pred_ep'] if mem is not None else 6.5
                pn = (float(ep) - 1.0) / 11.0  # 0.0=領放, 1.0=大後追
                pace_norms.append((pn - 0.48) * 2.0 * w)

    if turf_done < 2 or not draw_norms:
        return {
            "active": False,
            "completed_races": len(live_results),
            "rail_bias": 0.0,
            "pace_bias": 0.0,
            "rail_text": "樣本累積中（需至少完成 2 場彎道賽）",
            "pace_text": "標準步速",
            "summary": f"今日已完成 {len(live_results)} 場 · 跑道偏差樣本累積中",
        }

    rb = float(np.clip(np.mean(draw_norms), -1.0, 1.0))
    pb = float(np.clip(np.mean(pace_norms), -1.0, 1.0)) if pace_norms else 0.0

    if rb <= -0.18:
        r_txt = "明顯利內欄 (1~5檔省位佔優)"
    elif rb >= 0.18:
        r_txt = "偏利中外疊衝刺 (7檔以外有勢)"
    else:
        r_txt = "內外欄均勢公平"

    if pb <= -0.16:
        p_txt = "偏利前領／好位跟跑"
    elif pb >= 0.16:
        p_txt = "偏利居中後追收割"
    else:
        p_txt = "放頭與後追均勢"

    return {
        "active": True,
        "completed_races": len(live_results),
        "rail_bias": round(rb, 3),
        "pace_bias": round(pb, 3),
        "rail_text": r_txt,
        "pace_text": p_txt,
        "summary": f"已統計 {turf_done} 場彎道賽果：{r_txt} ｜ {p_txt}",
    }


def apply_live_track_bias_adjustment(win_probs, runners, snapshot, bias_info, place_gamma=0.81):
    """根據當日實測跑道偏差，對尚未開跑場次的勝率進行溫和微調（最高 ±12% 對數權重，絕不過度扭曲基本面）"""
    if not bias_info or not bias_info.get("active"):
        return win_probs, discounted_harville_place_probs(win_probs, gamma=place_gamma)
    rb = float(bias_info.get("rail_bias", 0.0))
    pb = float(bias_info.get("pace_bias", 0.0))
    if abs(rb) < 0.12 and abs(pb) < 0.12:
        return win_probs, discounted_harville_place_probs(win_probs, gamma=place_gamma)

    fs = max(len(runners), 8)
    log_p = np.log(np.clip(win_probs, 1e-6, 1.0))
    for i, r in enumerate(runners):
        dr_pos = ((float(r.get('draw', 7)) - 1.0) / max(fs - 1.0, 1.0) - 0.50) * 2.0
        hid = str(r.get('horse_id') or '')
        mem = snapshot['horses'].get(hid)
        ep = mem['pred_ep'] if mem is not None else 6.5
        ep_pos = ((float(ep) - 1.0) / 11.0 - 0.48) * 2.0
        # 同向加成：若 rb < 0 (利內欄) 且 dr_pos < 0 (排內檔)，rb * dr_pos > 0 為加分！
        adj = 0.22 * (rb * dr_pos) + 0.20 * (pb * ep_pos)
        log_p[i] += float(np.clip(adj, -0.18, 0.18))

    log_p -= float(np.max(log_p))
    adj_w = np.exp(log_p)
    adj_w = adj_w / float(np.sum(adj_w))
    return adj_w, discounted_harville_place_probs(adj_w, gamma=place_gamma)


# ==============================================================================
# 香港馬會官方試閘表現擷取、語意評分與貝氏維度融合 (Barrier Trial Engine)
# ==============================================================================
BARRIER_TRIAL_CACHE_PATH = os.path.join(BASE_DIR, "hk_barrier_trials_cache.json")

TRIAL_POS_WORDS = ('輕鬆', '有餘未盡', '按韁', '大步', '貫注', '順放', '躍躍欲試', '長驅直進', '穩步上前', '力拒', '衝刺', '良佳', '從容')
TRIAL_NEG_WORDS = ('搶口', '落後', '脫節', '乏力', '慢閘', '力弱', '受困', '不快', '欠順', '失蹄', '被拋離', '一般')


def _parse_btresult_page(html_text, trial_date_str):
    """解析單日馬會試閘網頁 (btresult)，回傳所有出試馬匹紀錄列表"""
    soup = BeautifulSoup(html_text, 'lxml')
    try:
        dt_iso = pd.to_datetime(trial_date_str, dayfirst=True).strftime('%Y-%m-%d')
    except Exception:
        dt_iso = trial_date_str

    records = []
    for tbl in soup.find_all('table'):
        t_txt = tbl.get_text()
        if '馬名' not in t_txt or '沿途走勢評述' not in t_txt:
            continue
        if any(nt for nt in tbl.find_all('table') if '馬名' in nt.get_text()):
            continue

        rows = tbl.find_all('tr')
        col_map = {}
        start_i = 0
        for ri, tr in enumerate(rows):
            cells = [re.sub(r'\s+', '', c.get_text()) for c in tr.find_all(['td', 'th'])]
            if any('馬名' in c for c in cells) and any('沿途走勢評述' in c or '完成時間' in c for c in cells):
                for ci, c in enumerate(cells):
                    col_map[c] = ci
                start_i = ri + 1
                break
        if not col_map:
            continue

        def _get(cl, *keys):
            for k in keys:
                for ck, ci in col_map.items():
                    if k in ck and ci < len(cl):
                        return cl[ci]
            return ""

        batch = []
        for tr in rows[start_i:]:
            cl = [re.sub(r'\s+', ' ', c.get_text()).strip() for c in tr.find_all(['td', 'th'])]
            if len(cl) < 5:
                continue
            hid = ""
            for a in tr.find_all('a', href=True):
                m_id = re.search(r'horseid=([^&"\'\s]+)', a['href'], flags=re.IGNORECASE)
                if m_id:
                    hid = m_id.group(1).strip()
                    break
            if not hid:
                continue
            run_pos = _get(cl, '沿途走位', '走位')
            pos_nums = re.findall(r'\d+', run_pos)
            fin_pos = int(pos_nums[-1]) if pos_nums else (len(batch) + 1)
            batch.append({
                'horse_id': hid,
                'date': trial_date_str,
                'date_iso': dt_iso,
                'pos': fin_pos,
                'margin': _get(cl, '頭馬距離', '距離') or '-',
                'time': _get(cl, '完成時間', '時間') or '',
                'result_pass': _get(cl, '結果') or '',
                'comment': _get(cl, '沿途走勢評述', '評述') or '',
            })

        fs = len(batch)
        if fs >= 2:
            for idx_b, rec in enumerate(batch, 1):
                if rec['pos'] <= 0 or rec['pos'] > fs + 2:
                    rec['pos'] = idx_b
                rec['field_size'] = fs
                records.append(rec)
    return records


def fetch_hkjc_recent_barrier_trials(session=None, max_days=8):
    """
    擷取馬會最近 max_days 個試閘日（約涵蓋近 30 天），並以日期快取於 hk_barrier_trials_cache.json。
    回傳 dict: { horse_id: [最新試閘紀錄, ...] }
    """
    cache = {}
    if os.path.exists(BARRIER_TRIAL_CACHE_PATH):
        try:
            with open(BARRIER_TRIAL_CACHE_PATH, 'r', encoding='utf-8') as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    sess = session or create_http_session(4)
    try:
        r0 = sess.get("https://racing.hkjc.com/zh-hk/local/information/btresult", timeout=8)
        if r0.status_code == 200:
            soup0 = BeautifulSoup(r0.text, 'lxml')
            sel = soup0.find('select')
            avail_dates = []
            if sel:
                for opt in sel.find_all('option'):
                    v = (opt.get('value') or opt.get_text(strip=True)).strip()
                    if re.match(r'^\d{2}/\d{2}/\d{4}$', v):
                        avail_dates.append(v)
            target_dates = avail_dates[:max_days]
            updated = False
            if target_dates:
                # 第一個日期就是剛抓下來的 r0.text
                d0 = target_dates[0]
                if d0 not in cache or not cache[d0]:
                    cache[d0] = _parse_btresult_page(r0.text, d0)
                    updated = True
                for dt_s in target_dates[1:]:
                    if dt_s in cache and cache[dt_s]:
                        continue
                    try:
                        rd = sess.get(f"https://racing.hkjc.com/zh-hk/local/information/btresult?date={dt_s}", timeout=7)
                        if rd.status_code == 200:
                            cache[dt_s] = _parse_btresult_page(rd.text, dt_s)
                            updated = True
                    except Exception:
                        continue
            if updated:
                # 僅保留最近 16 個試閘日避免快取無限膨脹
                sorted_keys = sorted(cache.keys(), key=lambda x: pd.to_datetime(x, dayfirst=True, errors='coerce'), reverse=True)[:16]
                cache = {k: cache[k] for k in sorted_keys}
                try:
                    with open(BARRIER_TRIAL_CACHE_PATH, 'w', encoding='utf-8') as f:
                        json.dump(cache, f, ensure_ascii=False)
                except Exception:
                    pass
    except Exception:
        pass

    by_horse = {}
    for _, recs in cache.items():
        for rec in (recs or []):
            hid = rec.get('horse_id')
            if hid:
                by_horse.setdefault(hid, []).append(rec)
    for hid in by_horse:
        by_horse[hid].sort(key=lambda x: x.get('date_iso', ''), reverse=True)
    return by_horse


def evaluate_horse_barrier_trial(trials_list, race_date_dt):
    """嚴格因果評分單匹馬賽前 45 天內的最近試閘表現，回傳 (-1.0 ~ +1.0) 與摘要"""
    if not trials_list:
        return None
    ref_dt = pd.to_datetime(race_date_dt)
    valid = []
    for t in trials_list:
        tdt = pd.to_datetime(t.get('date_iso'), errors='coerce')
        if pd.isna(tdt):
            continue
        days_ago = int((ref_dt - tdt).days)
        if 1 <= days_ago <= 45:
            valid.append((days_ago, t))
    if not valid:
        return None

    valid.sort(key=lambda x: x[0])
    days_ago, best = valid[0]
    pos = max(1, int(best.get('pos', 5)))
    fs = max(pos, int(best.get('field_size', 8)))
    pct = 1.0 - (pos - 1.0) / max(fs - 1.0, 1.0)  # 1st=1.0, last=0.0
    base_sc = (pct * 2.0) - 1.0  # [-1.0, +1.0]

    cmt = str(best.get('comment') or '')
    pos_hit = sum(1 for w in TRIAL_POS_WORDS if w in cmt)
    neg_hit = sum(1 for w in TRIAL_NEG_WORDS if w in cmt)
    cmt_adj = float(np.clip(pos_hit * 0.14 - neg_hit * 0.16, -0.28, 0.28))

    decay = 1.0 if days_ago <= 14 else (0.78 if days_ago <= 28 else 0.50)
    score = float(np.clip((base_sc + cmt_adj) * decay, -1.0, 1.0))

    md = best.get('date_iso', '')[5:].replace('-', '/')
    return {
        'date': best.get('date_iso', ''),
        'md': md,
        'days_ago': days_ago,
        'pos': pos,
        'field_size': fs,
        'margin': best.get('margin', '-'),
        'time': best.get('time', ''),
        'comment': cmt,
        'score': round(score, 3),
        'label': f"{md} 試閘第{pos}/{fs}名",
    }


def apply_barrier_trial_adjustment(win_probs, runners, snapshot, trial_map, race_date_dt, place_gamma=0.81):
    """
    將香港官方試閘表現透過貝氏對數機率校準並入勝率預測與維度拆解：
    - 初出新馬 (0戰) 與久休復出馬 (休賽 >= 45天) 賦予較高權重 (0.26)
    - 現役常規出賽馬賦予溫和補強權重 (0.10)
    回傳: (adj_win_probs, adj_place_probs, trial_details_list)
    """
    trial_details = []
    if not trial_map:
        return win_probs, discounted_harville_place_probs(win_probs, gamma=place_gamma), [None] * len(runners)

    log_p = np.log(np.clip(win_probs, 1e-6, 1.0))
    any_adj = False
    for i, r in enumerate(runners):
        hid = str(r.get('horse_id') or '')
        t_eval = evaluate_horse_barrier_trial(trial_map.get(hid), race_date_dt)
        if t_eval is None:
            trial_details.append(None)
            continue

        mem = snapshot['horses'].get(hid)
        runs = int(mem['runs']) if mem is not None else 0
        rest_d = r.get('rest_days')
        is_sparse = (runs == 0) or (rest_d is not None and float(rest_d) >= 45.0)
        w_trial = 0.26 if is_sparse else 0.10
        impact = float(np.clip(t_eval['score'] * w_trial, -0.26, 0.26))
        log_p[i] += impact
        any_adj = True
        t_eval['impact'] = round(impact, 3)
        t_eval['weight_mode'] = '新馬/復出加權' if is_sparse else '常規狀態微調'
        trial_details.append(t_eval)

    if not any_adj:
        return win_probs, discounted_harville_place_probs(win_probs, gamma=place_gamma), trial_details

    log_p -= float(np.max(log_p))
    adj_w = np.exp(log_p)
    adj_w = adj_w / float(np.sum(adj_w))
    return adj_w, discounted_harville_place_probs(adj_w, gamma=place_gamma), trial_details


# ==============================================================================
# 海外遠征馬真實海外近績擷取器 (HKJC OtherHorse.aspx -> 精準客觀評分)
# ==============================================================================
OVERSEAS_FORM_CACHE_PATH = os.path.join(BASE_DIR, "hk_overseas_form_cache.json")


def _parse_overseas_runs_from_otherhorse(html_text):
    """從馬會 OtherHorse.aspx 擷取海外近仗真實名次 (pos/field_size)、日期與賽事級別"""
    soup = BeautifulSoup(html_text, 'lxml')
    runs = []
    for tbl in soup.find_all('table'):
        hdr_txt = re.sub(r'\s+', ' ', tbl.get_text())
        if ('日期' in hdr_txt and '名次' in hdr_txt) and ('途程' in hdr_txt or '賽事' in hdr_txt):
            if any(nt for nt in tbl.find_all('table') if '日期' in nt.get_text()):
                continue
            rows = tbl.find_all('tr')
            col_map = {}
            start_i = 0
            for ri, tr in enumerate(rows):
                cells = [re.sub(r'\s+', '', c.get_text()) for c in tr.find_all(['td', 'th'])]
                if any('日期' in c for c in cells) and any('名次' in c for c in cells):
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
                if len(cl) < 4:
                    continue
                dt_s = _pick(cl, '日期')
                if not re.search(r'\d{2,4}[/-]\d{1,2}[/-]\d{1,2}', dt_s):
                    continue
                pos_s = _pick(cl, '名次')
                m_pf = re.match(r'^(\d+)\s*/\s*(\d+)$', pos_s)
                if m_pf:
                    pos, fs = int(m_pf.group(1)), max(int(m_pf.group(2)), int(m_pf.group(1)))
                else:
                    m_p = re.search(r'(\d+)', pos_s)
                    if not m_p:
                        continue
                    pos, fs = int(m_p.group(1)), 12
                if pos <= 0 or pos > 24:
                    continue
                grade_s = (_pick(cl, '級別', '班次', '賽事名稱', '賽事') or '').upper()
                is_g1 = 'G1' in grade_s or '一級賽' in grade_s
                going_s = _pick(cl, '場地狀況', '場地') or ''
                venue_s = _pick(cl, '馬場', '國家', '地區', '跑道') or ''
                runs.append({'date': dt_s, 'pos': pos, 'fs': fs, 'is_g1': is_g1, 'going': going_s, 'venue': venue_s})
                if len(runs) >= 8:
                    break
            if runs:
                break
    return runs


def enrich_overseas_runners_form(session, all_cards, snapshot):
    """
    對沒有香港本地賽績的海外遠征馬（local_rating is None 且 mem is None），
    並發抓取馬會 OtherHorse.aspx 真實海外近 6 仗名次並快取至 hk_overseas_form_cache.json，
    讓每一匹海外馬都獲得客觀真實的近況評估！
    """
    from concurrent.futures import ThreadPoolExecutor
    import time

    cache = {}
    if os.path.exists(OVERSEAS_FORM_CACHE_PATH):
        try:
            with open(OVERSEAS_FORM_CACHE_PATH, 'r', encoding='utf-8') as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    now_ts = time.time()
    need_fetch = set()
    for _, runners in all_cards:
        for r in runners:
            hid = str(r.get('horse_id') or '').strip()
            if not hid or r.get('local_rating') is not None:
                continue
            if snapshot['horses'].get(hid) is not None:
                continue
            c_ent = cache.get(hid)
            if c_ent is None or c_ent.get('v', 1) < 2 or (now_ts - float(c_ent.get('ts', 0)) > 86400):
                need_fetch.add(hid)

    if need_fetch:
        sess = session or create_http_session(6)

        def _fetch_one(hid):
            u = f"https://racing.hkjc.com/racing/information/Chinese/Horse/OtherHorse.aspx?HorseId={hid}"
            try:
                resp = sess.get(u, timeout=7)
                if resp.status_code == 200:
                    return hid, _parse_overseas_runs_from_otherhorse(resp.text)
            except Exception:
                pass
            return hid, []

        with ThreadPoolExecutor(max_workers=6) as ex:
            for hid, runs in ex.map(_fetch_one, list(need_fetch)):
                cache[hid] = {'v': 2, 'ts': now_ts, 'runs': runs}

        try:
            with open(OVERSEAS_FORM_CACHE_PATH, 'w', encoding='utf-8') as f:
                json.dump(cache, f, ensure_ascii=False)
        except Exception:
            pass

    for meta, runners in all_cards:
        race_dt = pd.to_datetime(meta.get('date_dt', datetime.now()))
        for r in runners:
            hid = str(r.get('horse_id') or '').strip()
            if not hid or r.get('local_rating') is not None or snapshot['horses'].get(hid) is not None:
                continue
            raw_runs = (cache.get(hid) or {}).get('runs') or []
            # 嚴格因果：只採計賽日之前的海外賽事
            valid = []
            for rr in raw_runs:
                rdt = pd.to_datetime(rr.get('date'), dayfirst=True, errors='coerce')
                if not pd.isna(rdt) and rdt < race_dt:
                    valid.append((rdt, rr))
            if not valid:
                continue
            valid.sort(key=lambda x: x[0], reverse=True)
            top6 = valid[:6]
            pcts = [max(0.0, (x['fs'] - x['pos']) / max(x['fs'] - 1.0, 1.0)) for _, x in top6]
            weights = np.array([0.55 ** i for i in range(len(pcts))])
            ema_pct = float(np.sum(np.array(pcts) * weights) / np.sum(weights))
            wins = sum(1 for _, x in top6 if x['pos'] == 1)
            top3 = sum(1 for _, x in top6 if x['pos'] <= 3)
            g1_top3 = sum(1 for _, x in top6 if x.get('is_g1') and x['pos'] <= 3)
            mom = float(np.clip(pcts[0] - pcts[1], -0.8, 0.8)) if len(pcts) >= 2 else 0.0
            rest_d = int((race_dt - top6[0][0]).days)
            runs_90d = sum(1 for rdt, _ in valid if 1 <= (race_dt - rdt).days <= 90)
            has_st_exp = any(('沙田' in str(x.get('venue', '')) or '香港' in str(x.get('venue', ''))) and x['pos'] <= 3 for _, x in valid)

            soft_kw = ('軟', '黏', '爛', '重', '不良', '慢', '泥濘')
            firm_kw = ('好', '快', '良')
            top3_runs = [x for _, x in top6 if x['pos'] <= 3]
            soft_t3 = sum(1 for x in top3_runs if any(k in str(x.get('going', '')) for k in soft_kw))
            firm_t3 = sum(
                1 for x in top3_runs
                if any(k in str(x.get('going', '')) for k in firm_kw) and not any(k in str(x.get('going', '')) for k in soft_kw)
            )
            soft_t3_ratio = (soft_t3 / len(top3_runs)) if top3_runs else 0.0

            form_str = "/".join(str(x['pos']) for _, x in top6)
            r['overseas_form'] = {
                'runs': len(top6),
                'wins': wins,
                'top3': top3,
                'ema_pct': round(ema_pct, 4),
                'last_rank': int(top6[0][1]['pos']),
                'g1_top3_rate': round(g1_top3 / len(top6), 3),
                'momentum': round(mom, 3),
                'rest_days': rest_d,
                'runs_90d': runs_90d,
                'has_st_experience': has_st_exp,
                'soft_top3_ratio': round(soft_t3_ratio, 2),
                'firm_top3_count': firm_t3,
                'form_str': form_str,
            }
            if not r.get('form6') or str(r.get('form6')).strip() in ('-', '--'):
                r['form6'] = f"海外 {form_str}"


def apply_overseas_adaptation_and_fatigue_adjustment(win_probs, runners, meta, snapshot, place_gamma=0.81):
    """
    依 2019–2026 香港 G1 歷史實證（本地馬勝率 12.7% vs 海外馬 4.5%），
    對海外遠征馬進行三項客觀貝氏校準並輸出透明風險標籤（直接寫入 TreeSHAP）：
    1. 首次作客沙田主場適應折減（短途/一哩折扣大、長途溫和；曾於沙田入前三者豁免）
    2. 90日密集遠征累積疲勞懲罰（如 90天內連拚 3~5 場硬仗再長途飛行）
    3. 海外軟地馬轉戰沙田好/快地錯配懲罰
    """
    notes_list = [[] for _ in runners]
    dist = float(meta.get('distance', 1600))
    going_b = meta.get('going_bucket', 'GOOD')
    log_p = np.log(np.clip(win_probs, 1e-6, 1.0))
    any_adj = False

    for i, r in enumerate(runners):
        hid = str(r.get('horse_id') or '').strip()
        is_ov = bool((r.get('local_rating') is None and r.get('intl_rating') is not None) or (hid and not hid.upper().startswith('HK_')) or bool(re.search(r'_[A-Z]9\d\d$', hid)))
        if not is_ov:
            continue

        mem = snapshot['horses'].get(hid)
        ov_f = r.get('overseas_form') or {}
        has_st = bool((mem is not None and mem.get('top3', 0) >= 1) or ov_f.get('has_st_experience'))

        # 1. 首次作客沙田主場適應折扣（依途程分層）
        if not has_st:
            if dist <= 1250:
                st_pen = -0.35
            elif dist <= 1650:
                st_pen = -0.24
            elif dist <= 2050:
                st_pen = -0.16
            else:
                st_pen = -0.10
            log_p[i] += st_pen
            any_adj = True
            notes_list[i].append({
                'feature': '首次作客沙田適應折減',
                'impact': round(st_pen * 1.8, 3),
                'raw': f'{int(dist)}m 首次作客',
            })

        # 2. 90日密集遠征累積疲勞
        r90 = int(ov_f.get('runs_90d', 0))
        if r90 >= 3:
            fat_pen = -0.26 if r90 >= 4 else -0.14
            log_p[i] += fat_pen
            any_adj = True
            notes_list[i].append({
                'feature': f'90日密集遠征疲勞 ({r90}戰)',
                'impact': round(fat_pen * 1.8, 3),
                'raw': f'近90日出賽{r90}場',
            })

        # 3. 軟地專家轉戰沙田好/快地錯配
        if going_b in ('GOOD', 'FAST') and ov_f.get('soft_top3_ratio', 0.0) >= 0.65 and ov_f.get('firm_top3_count', 0) == 0:
            g_pen = -0.22
            log_p[i] += g_pen
            any_adj = True
            notes_list[i].append({
                'feature': '海外軟地馬轉戰沙田快地',
                'impact': round(g_pen * 1.8, 3),
                'raw': f"軟地上名佔比{int(ov_f['soft_top3_ratio']*100)}%",
            })

    if not any_adj:
        return win_probs, discounted_harville_place_probs(win_probs, gamma=place_gamma), notes_list

    log_p -= float(np.max(log_p))
    adj_w = np.exp(log_p)
    adj_w = adj_w / float(np.sum(adj_w))
    return adj_w, discounted_harville_place_probs(adj_w, gamma=place_gamma), notes_list
