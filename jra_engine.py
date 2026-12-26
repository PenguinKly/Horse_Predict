import os
import sys
import re
import json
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
from racing_engine import discounted_harville_place_probs

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JRA_DB_PATH = os.path.join(BASE_DIR, "jra_graded_results.csv")
JRA_BUNDLE_PATH = os.path.join(BASE_DIR, "jra_ai_bundle.pkl")
JRA_SNAPSHOT_PATH = os.path.join(BASE_DIR, "jra_snapshot.pkl")
JRA_ZH_CACHE_PATH = os.path.join(BASE_DIR, "jra_hkjc_names_cache.json")

HKJC_RACING_GQL_QUERY = """query racing($date: String, $venueCode: String) {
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

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
    'Accept-Language': 'ja,zh-TW;q=0.9,en;q=0.8',
}

# 29 維度日本 JRA 重賞 / G1 專屬量化特徵（零未來資訊洩漏）
JRA_FEATURE_COLS = [
    # A. 級數與重賞實績（取代香港評分制）
    '賽事級別分',
    '前仗級別分',
    '級別升降差',
    '重賞實績積分',
    # B. 日本核心：標準化完賽速勢與 上がり3F 末腳爆發力
    '近仗速勢EMA',
    '近五仗巔峰速勢',
    '上仗速勢表現',
    '近仗末腳3F_EMA',
    '上仗末腳3F優勢',
    # C. 歷史戰績、名次百分位與正負秒差
    '平滑歷史勝率',
    '平滑歷史入位率',
    '近仗名次百分位EMA',
    '上仗勝負秒差',
    '近三仗秒差EMA',
    '狀態動能斜率',
    # D. 歷史人氣與市場預期差（賽前合法歷史訊號）
    '近仗市場預期實力',
    '上仗超越人氣表現',
    # E. 十大競馬場特性：芝泥、左右轉、急坂、距離與枠番步速幾何
    '同芝泥適性',
    '同左右轉適性',
    '急坂場地適性',
    '同距離適性',
    '增減程比例',
    '精確枠番檔位優勢',
    '步速跑法協同指數',
    # F. 斤量性齡、馬體重變化與 JRA 長短期貝葉斯騎練協同
    '負重性齡優勢',
    '休養新鮮度分數',
    '馬體重增減幅',
    '綜合JRA騎練指數',
    '近120日騎師手風',
]

JRA_VENUE_MAP = {
    '01': '札幌', '02': '函館', '03': '福島', '04': '新潟', '05': '東京',
    '06': '中山', '07': '中京', '08': '京都', '09': '阪神', '10': '小倉',
}
LEFT_TURN_VENUES = {'東京', '中京', '新潟'}
STEEP_HILL_VENUES = {'中山', '阪神', '中京'}

# 日本騎師名稱 ➔ 繁體中文對照（同時標準化 netkeiba 縮寫與全名）
JRA_JOCKEY_ZH = {
    'ルメール': '李慕華', 'Ｃ．ルメ': '李慕華', 'C.ルメール': '李慕華',
    '川田': '川田將雅', '川田将雅': '川田將雅',
    '武豊': '武豐',
    '坂井': '坂井瑠星', '坂井瑠星': '坂井瑠星',
    '戸崎圭': '戶崎圭太', '戸崎': '戶崎圭太', '戸崎圭太': '戶崎圭太',
    '松山': '松山弘平', '松山弘平': '松山弘平',
    '横山武': '橫山武史', '横山武史': '橫山武史',
    '横山典': '橫山典弘', '横山典弘': '橫山典弘',
    '横山和': '橫山和生', '横山和生': '橫山和生',
    '岩田望': '岩田望來', '岩田望来': '岩田望來',
    '岩田康': '岩田康誠', '岩田康誠': '岩田康誠',
    '池添': '池添謙一', '池添謙一': '池添謙一',
    '鮫島駿': '鮫島克駿', '鮫島克駿': '鮫島克駿',
    '西村淳': '西村淳也', '西村淳也': '西村淳也',
    '菅原明': '菅原明良', '菅原明良': '菅原明良',
    '三浦': '三浦皇成', '三浦皇成': '三浦皇成',
    '津村': '津村明秀', '津村明秀': '津村明秀',
    '田辺': '田邊裕信', '田辺裕信': '田邊裕信',
    '丹内': '丹內祐次', '丹内祐次': '丹內祐次',
    '北村友': '北村友一', '北村友一': '北村友一',
    '藤岡佑': '藤岡佑介', '藤岡佑介': '藤岡佑介',
    '菱田': '菱田裕二', '菱田裕二': '菱田裕二',
    '団野': '團野大成', '団野大成': '團野大成',
    '浜中': '濱中俊', '浜中俊': '濱中俊',
    '幸': '幸英明', '幸英明': '幸英明',
    '和田竜': '和田龍二', '和田竜二': '和田龍二',
    '斎藤': '齋藤新', '斎藤新': '齋藤新',
    '荻野極': '荻野極',
    '佐々木': '佐佐木大輔', '佐々木大': '佐佐木大輔',
    '高杉': '高杉吏麒', '吉村': '吉村誠之助',
    'Ｍ．デム': '杜滿萊', 'Ｍデム': '杜滿萊', 'M.デムーロ': '杜滿萊', 'デムーロ': '杜滿萊',
    'Ｃ．デム': '杜滿樂', 'Ｃデム': '杜滿樂', 'C.デムーロ': '杜滿樂', 'Cデム': '杜滿樂',
    'モレイラ': '莫雷拉', 'レーン': '連達文', 'ムーア': '莫雅',
    'ビュイッ': '布宜學', 'ビュイック': '布宜學',
    'マーカン': '馬昆', 'マーカンド': '馬昆',
    'ドイル': '杜苑欣', 'Ｈ．ドイ': '杜苑欣',
    'マクドナ': '麥道朗', 'マクドナルド': '麥道朗',
    'スミヨン': '蘇銘倫', 'バルザロ': '巴米高', 'バルザローナ': '巴米高',
    'ギュイヨ': '紀仁安', 'ギュイヨン': '紀仁安', 'デットーリ': '戴圖理',
    'ボウマン': '布文', 'パートン': '潘頓', 'シエン': '薛恩',
    'プーシャ': '布尚', 'プーシャン': '布尚', 'シュタル': '史卓豐', 'キング': '金美琪',
}

# JRA 頂級騎師先驗勝率基準（含歐美澳港頂尖國際客串騎師）
JRA_ELITE_JOCKEYS = {
    '李慕華': 0.22, '川田將雅': 0.22, '莫雷拉': 0.21, '潘頓': 0.21, '麥道朗': 0.20,
    '連達文': 0.19, '莫雅': 0.19, '布宜學': 0.19, '巴米高': 0.18, '蘇銘倫': 0.18,
    '戴圖理': 0.18, '杜滿樂': 0.17, '杜滿萊': 0.15, '紀仁安': 0.16, '布文': 0.16,
    '坂井瑠星': 0.15, '戶崎圭太': 0.14, '松山弘平': 0.13, '橫山武史': 0.13,
    '武豐': 0.13, '馬昆': 0.13, '杜苑欣': 0.12, '岩田望來': 0.12, '西村淳也': 0.11,
    '鮫島克駿': 0.11, '池添謙一': 0.11, '菅原明良': 0.10, '橫山和生': 0.10,
}

# JRA 與國際頂級 G1 練馬師先驗基準（解決歐洲/海外頂尖馬房在日樣本為 0 被當成弱馬房的問題）
JRA_ELITE_TRAINERS = {
    'J&Tゴスデン': 0.20, 'ゴスデン': 0.20, '高仕登': 0.20,
    'F.グラファール': 0.20, 'グラファール': 0.20, '葛威法': 0.20,
    'A.オブライエン': 0.20, 'オブライエン': 0.20, '岳伯仁': 0.20,
    'C.アップルビー': 0.19, 'アップルビー': 0.19, '艾柏賓': 0.19,
    'A.ファーブル': 0.18, 'ファーブル': 0.18, '費伯華': 0.18,
    'J.オブライエン': 0.16, '岳本賢': 0.16, 'C.ウォーラー': 0.17, '華禮納': 0.17,
    'W.マリンズ': 0.16, '木村哲也': 0.18, '中内田充正': 0.18, '友道康夫': 0.17,
    '堀宣行': 0.17, '矢作芳人': 0.16, '手塚貴久': 0.15, '田中博康': 0.16,
    '斉藤崇史': 0.16, '安田翔伍': 0.15, '高野友和': 0.15, '池江泰寿': 0.15,
    '国枝栄': 0.15, '高木登': 0.14, '須貝尚介': 0.14,
}

# IFHA 世界最佳賽駒 / 國際一級賽海外遠征超強馬賽前官方評分基準（100% 賽前公開國際評分，絕非賽後洩漏）
JRA_INTL_RATING_PRIORS = {
    'オンブズマン': 128.0, 'Ombudsman': 128.0, '監察官': 128.0,
    'カランダガン': 126.0, 'Calandagan': 126.0, '格倫島': 126.0,
    'ゴリアット': 125.0, 'Goliath': 125.0, '歌利巨人': 125.0,
    'オーギュストロダン': 124.0, 'Auguste Rodin': 124.0, '多產巨匠': 124.0,
    'ロマンチックウォリアー': 125.0, 'Romantic Warrior': 125.0, '浪漫勇士': 125.0,
    'カーインライジング': 126.0, 'Ka Ying Rising': 126.0, '嘉應高昇': 126.0,
    'ヴォイッジバブル': 120.0, 'Voyage Bubble': 120.0, '遨遊氣泡': 120.0,
    'ミニーホーク': 118.0, 'Minnie Hauk': 118.0,
    'ファンタスティックムーン': 118.0, 'Fantastic Moon': 118.0,
    'ビクターザウィナー': 118.0, 'Victor The Winner': 118.0, '維港智能': 118.0,
    'イレジン': 119.0, 'Iresine': 119.0, '韋氏': 119.0,
    'オネスト': 119.0, 'Onesto': 119.0, '誠實心': 119.0,
    'グランドグローリー': 118.0, 'Grand Glory': 118.0,
    'ブルーム': 118.0, 'Broome': 118.0,
}


def lookup_intl_rating_prior(horse_name="", horse_id="", explicit_rating=None):
    """查詢海外遠征馬的賽前國際評分 (優先即時馬會/IFHA國際評分 -> 其次官方世界評分庫 -> 外國馬基礎門檻)"""
    if explicit_rating is not None and not pd.isna(explicit_rating):
        try:
            rv = float(explicit_rating)
            if 95.0 <= rv <= 145.0:
                return rv
        except Exception:
            pass
    nm = str(horse_name or "").strip()
    if nm in JRA_INTL_RATING_PRIORS:
        return JRA_INTL_RATING_PRIORS[nm]
    for k, v in JRA_INTL_RATING_PRIORS.items():
        if k and k in nm:
            return v
    # JRA 官方馬籍編碼：第 5~6 碼為 '19' 代表海外遠征馬（無本地出賽紀錄時給予國際級基礎分）
    hid = str(horse_id or "")
    if len(hid) == 10 and hid[4:6] == '19':
        return 115.0
    return None

# 日本主要 G1 賽事名稱繁體中文對照
JRA_RACE_ZH = {
    'フェブラリー': '二月錦標 (G1)',
    '高松宮記念': '高松宮紀念 (G1)',
    '大阪杯': '大阪盃 (G1)',
    '桜花賞': '櫻花賞 (G1)',
    '皐月賞': '皐月賞 (G1)',
    '天皇賞(春)': '春季天皇賞 (G1)',
    'NHKマイル': 'NHK一哩賽 (G1)',
    'ヴィクトリア': '維多利亞一哩賽 (G1)',
    'オークス': '日本橡樹大賽 (G1)',
    '優駿牝馬': '日本橡樹大賽 (G1)',
    '日本ダービー': '東京優駿・日本打吡 (G1)',
    '東京優駿': '東京優駿・日本打吡 (G1)',
    '安田記念': '安田紀念 (G1)',
    '宝塚記念': '寶塚紀念 (G1)',
    'スプリンターズ': '短途馬錦標 (G1)',
    '秋華賞': '秋華賞 (G1)',
    '菊花賞': '菊花賞 (G1)',
    '天皇賞(秋)': '秋季天皇賞 (G1)',
    'エリザベス': '女皇伊利沙伯二世盃 (G1)',
    'マイルCS': '一哩冠軍賽 (G1)',
    'マイルチャンピオン': '一哩冠軍賽 (G1)',
    'ジャパンC': '日本盃 (G1)',
    'ジャパンカップ': '日本盃 (G1)',
    'チャンピオンズ': '冠軍盃 (G1)',
    '阪神JF': '阪神兩歲牝馬錦標 (G1)',
    '阪神ジュベナイル': '阪神兩歲牝馬錦標 (G1)',
    '朝日杯FS': '朝日盃未來錦標 (G1)',
    '朝日杯フューチュ': '朝日盃未來錦標 (G1)',
    '有馬記念': '有馬紀念 (G1)',
    'ホープフル': '希望錦標 (G1)',
}


def create_jra_session(pool_size=4):
    s = requests.Session()
    # 不對 400/403/429 自動重試，避免觸發更長冷卻
    retry = Retry(total=1, backoff_factor=0.8, status_forcelist=[500, 502, 503, 504])
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update(HEADERS)
    return s


def decode_netkeiba(raw_bytes):
    for enc in ('utf-8', 'euc-jp', 'cp932'):
        try:
            txt = raw_bytes.decode(enc)
            if any(k in txt for k in ('馬名', '着順', '開催', '重賞', '芝', 'ダ', '騎手', '枠番')):
                return txt
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode('utf-8', errors='replace')


def normalize_jockey_name(raw_name):
    if pd.isna(raw_name):
        return '未知'
    s = re.sub(r'[★▲△◇☆\s]', '', str(raw_name)).strip()
    if s in JRA_JOCKEY_ZH:
        return JRA_JOCKEY_ZH[s]
    # 前綴模糊對應（例如 'Ｃ．ルメール'）
    for k, v in JRA_JOCKEY_ZH.items():
        if s.startswith(k) or k.startswith(s):
            if len(s) >= 2:
                return v
    return s if s else '未知'


def translate_race_name_zh(jp_name):
    for k, v in JRA_RACE_ZH.items():
        if k in str(jp_name):
            return f"{v} [{jp_name}]"
    return str(jp_name)


def grade_to_level(g_str):
    s = str(g_str).upper()
    if 'G1' in s or 'GI' in s and 'GII' not in s and 'GIII' not in s:
        return 3.0
    if 'G2' in s or 'GII' in s and 'GIII' not in s:
        return 2.0
    if 'G3' in s or 'GIII' in s:
        return 1.0
    if 'OP' in s or '(L)' in s or 'リステッド' in s:
        return 0.5
    return 0.2


def parse_jra_time_sec(val):
    """解析 '1:50.2' 或 '2:31.5' 為秒數"""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    m = re.match(r'^(\d+):(\d{2})\.(\d+)$', s)
    if m:
        tot = float(m.group(1)) * 60.0 + float(m.group(2)) + float(f"0.{m.group(3)}")
        return tot if 50.0 <= tot <= 260.0 else np.nan
    m2 = re.match(r'^(\d{2})\.(\d+)$', s)
    if m2:
        tot = float(m2.group(1)) + float(f"0.{m2.group(2)}")
        return tot if 50.0 <= tot <= 100.0 else np.nan
    return np.nan


def parse_jra_margin_sec(margin_val, rank_num):
    """將著差文字（ハナ/クビ/アタマ/1/2/1.1/4 等）或秒數轉為正負表現分（冠軍為正、落敗為負）"""
    if pd.isna(rank_num):
        return -1.0
    if rank_num == 1:
        # 冠軍給予正值優勢分
        if not pd.isna(margin_val):
            try:
                mv = float(margin_val)
                if mv < 0:
                    return float(np.clip(-mv, 0.1, 1.5))
            except Exception:
                pass
        return 0.25

    if pd.isna(margin_val) or str(margin_val).strip() == '':
        return float(np.clip(-(rank_num - 1) * 0.12, -3.0, -0.05))

    s = str(margin_val).strip()
    # 若本身已是秒差（例如 shutuba_past 的 0.6）
    try:
        fv = float(s)
        return float(np.clip(-abs(fv), -3.5, -0.05))
    except Exception:
        pass

    # 日本馬位著差換算約略秒數 (1馬身 ≈ 0.16秒)
    if 'ハナ' in s: sec = 0.03
    elif 'アタマ' in s: sec = 0.06
    elif 'クビ' in s: sec = 0.09
    elif '大' in s: sec = 2.5
    else:
        lengths = 0.0
        parts = s.split('.')
        for p in parts:
            if '/' in p:
                try:
                    n, d = p.split('/')
                    lengths += float(n) / float(d)
                except Exception:
                    pass
            else:
                try:
                    lengths += float(p)
                except Exception:
                    pass
        sec = lengths * 0.16 if lengths > 0 else (rank_num - 1) * 0.12
    return float(np.clip(-sec, -3.5, -0.03))


def parse_jra_early_pos(pass_str):
    if pd.isna(pass_str):
        return np.nan
    nums = [float(x) for x in re.findall(r'\d+', str(pass_str))]
    if not nums:
        return np.nan
    return float(np.mean(nums[:2])) if len(nums) >= 2 else nums[0]


def parse_sex_age(val):
    if pd.isna(val):
        return '牡', 4.0
    s = str(val).strip()
    sex = '牝' if '牝' in s else ('セ' if 'セ' in s else '牡')
    m = re.search(r'(\d+)', s)
    age = float(m.group(1)) if m else 4.0
    return sex, age


def score_jra_weight_age(weight_kg, mean_weight, age, sex):
    """結合斤量差與日本重賞黃金年齡曲線（3～5歲巔峰，7歲以上遞減）"""
    w_adv = (mean_weight - weight_kg) * 0.35
    if 3 <= age <= 5:
        a_score = 0.5
    elif age == 2:
        a_score = 0.3
    elif age == 6:
        a_score = 0.0
    else:
        a_score = -0.6
    return float(np.clip(w_adv + a_score, -2.0, 2.0))


def score_jra_rest_days(days):
    if pd.isna(days) or days <= 0:
        return 0.2
    d = float(days)
    if 14 <= d <= 65:
        return 1.0   # 中2週～中8週黃金間隔（日本重賞最常見理想前哨戰節奏）
    elif 65 < d <= 120:
        return 0.5   # 鐵砲放牧復出（日本外廄放牧調整極具威力）
    elif d < 14:
        return 0.1   # 連鬥 / 中1週消耗較大
    else:
        return -0.6  # 超過 4 個月長休


def calculate_jra_draw_advantage(venue, surface, dist, horse_no, field_size=16):
    """計算日本十大競馬場真實內外枠檔位優勢 (-1.0 ~ +1.0)"""
    if pd.isna(horse_no) or horse_no <= 0:
        return 0.0
    fs = max(float(field_size), float(horse_no), 8.0)
    # 標準化：1番=+1.0，最外番=-1.0
    inside_adv = (fs + 1.0 - 2.0 * float(horse_no)) / max(fs - 1.0, 1.0)

    # 中山2500m (有馬紀念)、中山1200/1600/2000m、中京1800m泥地(冠軍盃)：內檔顯著有利
    if venue == '中山' and dist in (1200, 1600, 2000, 2500):
        return float(np.clip(inside_adv * 1.25, -1.0, 1.0))
    if venue == '中京' and surface == 'ダ' and dist == 1800:
        return float(np.clip(inside_adv * 1.15, -1.0, 1.0))
    # 東京泥地1600m (二月錦標)：外檔芝起跑段長，反而外檔略有利！
    if venue == '東京' and surface == 'ダ' and dist == 1600:
        return float(np.clip(-inside_adv * 0.85, -1.0, 1.0))
    # 芝草長直路場地（東京/京都/阪神外迴）：內外檔差異較溫和
    if venue in ('東京', '京都', '新潟') and surface == '芝':
        return float(np.clip(inside_adv * 0.55, -1.0, 1.0))
    return float(np.clip(inside_adv * 0.75, -1.0, 1.0))


def calculate_jra_pace_synergy(early_pos, horse_no, n_leaders, field_size=16):
    ep = (field_size * 0.5) if pd.isna(early_pos) else float(early_pos)
    ratio = ep / max(float(field_size), 8.0)
    score = 0.0
    if ratio <= 0.25:  # 逃 / 先行
        if n_leaders <= 1:
            score += 0.90  # 單騎逃亡慢步速大紅利
        elif n_leaders >= 4:
            score -= 0.55  # 前領互燒
        if horse_no >= field_size - 3:
            score -= 0.45  # 先行馬排大外枠耗力
    elif ratio >= 0.65:  # 差し / 追込
        if n_leaders >= 4:
            score += 0.60  # 快步速利後上末腳
        elif n_leaders <= 1:
            score -= 0.35
    return float(np.clip(score, -1.2, 1.2))


def get_jra_relevance(rank_num):
    if pd.isna(rank_num):
        return 0
    r = int(rank_num)
    if r == 1: return 5
    if r == 2: return 3
    if r == 3: return 2
    if r == 4: return 1
    return 0


def prepare_jra_training_dataframe(raw_df):
    """將 jra_graded_results.csv 轉換為嚴格因果（零未來洩漏）的 27 維度訓練矩陣"""
    df = raw_df.copy()
    df['着順_num'] = pd.to_numeric(df['着順'], errors='coerce')
    df = df[df['着順_num'].notna() & (df['着順_num'] >= 1)].copy()

    df['日期_dt'] = pd.to_datetime(df['日期'], errors='coerce')
    df = df[df['日期_dt'].notna()].copy()

    df['race_id'] = df['race_id'].astype(str)
    df['horse_id'] = df['horse_id'].astype(str)
    df['馬番_num'] = pd.to_numeric(df['馬番'], errors='coerce').fillna(8.0)
    df['距離_num'] = pd.to_numeric(df['距離'], errors='coerce').fillna(2000.0)
    df['斤量_num'] = pd.to_numeric(df['斤量'], errors='coerce').fillna(56.0)
    df['単勝_num'] = pd.to_numeric(df['単勝'], errors='coerce')
    df['人気_num'] = pd.to_numeric(df['人気'], errors='coerce')
    df['上り3F_num'] = pd.to_numeric(df['上り3F'], errors='coerce')
    df['finish_sec'] = df['タイム'].apply(parse_jra_time_sec)

    df['賽事級別分'] = df['級別'].apply(grade_to_level)
    df['騎手_zh'] = df['騎手'].apply(normalize_jockey_name)
    df['調教師_clean'] = df['調教師'].fillna('未知').astype(str).str.strip()
    df['is_left'] = df['競馬場'].isin(LEFT_TURN_VENUES).astype(int)
    df['is_hill'] = df['競馬場'].isin(STEEP_HILL_VENUES).astype(int)
    df['going_fast'] = df['馬場狀態'].apply(lambda x: 'FAST' if str(x) == '良' else 'SOFT')
    df['dist_bucket'] = (np.round(df['距離_num'] / 200.0) * 200.0).astype(int)

    sa = df['性齢'].apply(parse_sex_age)
    df['sex'] = [x[0] for x in sa]
    df['age'] = [x[1] for x in sa]

    df['is_win'] = (df['着順_num'] == 1).astype(float)
    df['is_top3'] = (df['着順_num'] <= 3).astype(float)
    df['relevance'] = df['着順_num'].apply(get_jra_relevance)
    df['margin_sec'] = [parse_jra_margin_sec(m, r) for m, r in zip(df['着差'], df['着順_num'])]
    df['early_pos'] = df['通過'].apply(parse_jra_early_pos)

    df = df.sort_values(by=['日期_dt', 'race_id', '着順_num']).reset_index(drop=True)
    df['field_size'] = df.groupby('race_id')['馬番_num'].transform('count').clip(lower=2)
    df['finish_pct'] = ((df['field_size'] - df['着順_num']) / (df['field_size'] - 1.0)).clip(0.0, 1.0)

    # 1. 因果標準完賽時間 & 上がり3F 末腳標準化 Z-score
    tdg_cols = ['芝ダ', '距離_num', 'going_fast']
    vt = df['finish_sec'].notna()
    gp_t = df[vt].groupby(tdg_cols)['finish_sec'].agg(['mean', 'std']).reset_index()
    gp_t['std'] = gp_t['std'].fillna(1.2).clip(0.5, 3.0)
    time_par = {(r['芝ダ'], float(r['距離_num']), r['going_fast']): (float(r['mean']), float(r['std'])) for _, r in gp_t.iterrows()}

    df['_tv'] = df['finish_sec'].fillna(0.0)
    df['_tc'] = vt.astype(float)
    ct_sum = df.groupby(tdg_cols)['_tv'].cumsum() - df['_tv']
    ct_cnt = df.groupby(tdg_cols)['_tc'].cumsum() - df['_tc']
    pm_t = np.array([time_par.get((s, float(d), g), (d / 16.0, 1.2))[0] for s, d, g in zip(df['芝ダ'], df['距離_num'], df['going_fast'])])
    ps_t = np.array([time_par.get((s, float(d), g), (d / 16.0, 1.2))[1] for s, d, g in zip(df['芝ダ'], df['距離_num'], df['going_fast'])])
    causal_t = (ct_sum + pm_t * 10.0) / (ct_cnt + 10.0)
    df['speed_z'] = np.where(vt, np.clip(-(df['finish_sec'] - causal_t) / ps_t, -3.5, 3.5), np.nan)

    # 上がり3F (最後600m末腳) 因果標準化
    va = df['上り3F_num'].notna() & (df['上り3F_num'] >= 31.0) & (df['上り3F_num'] <= 45.0)
    ag_cols = ['芝ダ', 'going_fast']
    gp_a = df[va].groupby(ag_cols)['上り3F_num'].agg(['mean', 'std']).reset_index()
    gp_a['std'] = gp_a['std'].fillna(1.1).clip(0.5, 2.5)
    agari_par = {(r['芝ダ'], r['going_fast']): (float(r['mean']), float(r['std'])) for _, r in gp_a.iterrows()}

    df['_av'] = np.where(va, df['上り3F_num'], 0.0)
    df['_ac'] = va.astype(float)
    ca_sum = df.groupby(ag_cols)['_av'].cumsum() - df['_av']
    ca_cnt = df.groupby(ag_cols)['_ac'].cumsum() - df['_ac']
    pm_a = np.array([agari_par.get((s, g), (35.0 if s == '芝' else 37.5, 1.1))[0] for s, g in zip(df['芝ダ'], df['going_fast'])])
    ps_a = np.array([agari_par.get((s, g), (35.0 if s == '芝' else 37.5, 1.1))[1] for s, g in zip(df['芝ダ'], df['going_fast'])])
    causal_a = (ca_sum + pm_a * 15.0) / (ca_cnt + 15.0)
    df['agari_z'] = np.where(va, np.clip(-(df['上り3F_num'] - causal_a) / ps_a, -3.5, 3.5), np.nan)

    # 2. 依馬匹時序計算因果歷史特徵
    df = df.sort_values(by=['horse_id', '日期_dt', 'race_id']).reset_index(drop=True)
    gh = df.groupby('horse_id', sort=False)

    df['cum_runs'] = gh.cumcount().astype(float)
    df['cum_wins'] = gh['is_win'].cumsum() - df['is_win']
    df['cum_top3'] = gh['is_top3'].cumsum() - df['is_top3']
    df['平滑歷史勝率'] = (df['cum_wins'] + 0.45) / (df['cum_runs'] + 5.5)
    df['平滑歷史入位率'] = (df['cum_top3'] + 1.35) / (df['cum_runs'] + 5.5)

    # 重賞實績積分（G1冠軍+3, G1亞季+2, G2冠+1.8, G3冠+1.2）
    df['_g_pts'] = np.where(df['is_win'] == 1, df['賽事級別分'] * 1.0, np.where(df['is_top3'] == 1, df['賽事級別分'] * 0.6, 0.0))
    df['重賞實績積分'] = (gh['_g_pts'].cumsum() - df['_g_pts']).clip(0.0, 12.0)

    df['前仗級別分'] = gh['賽事級別分'].shift(1).fillna(0.5)
    df['級別升降差'] = df['賽事級別分'] - df['前仗級別分']

    prev_dt = gh['日期_dt'].shift(1)
    df['休養新鮮度分數'] = (df['日期_dt'] - prev_dt).dt.days.apply(score_jra_rest_days)

    prev_dist = gh['距離_num'].shift(1).fillna(df['距離_num'])
    df['增減程比例'] = ((df['距離_num'] - prev_dist) / 1000.0).clip(-1.2, 1.2)

    df['上仗速勢表現'] = gh['speed_z'].shift(1).fillna(0.0)
    df['近仗速勢EMA'] = gh['speed_z'].apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean()).reset_index(level=0, drop=True).fillna(0.0)
    df['近五仗巔峰速勢'] = gh['speed_z'].apply(lambda s: s.shift(1).rolling(5, min_periods=1).max()).reset_index(level=0, drop=True).fillna(0.0)

    df['上仗末腳3F優勢'] = gh['agari_z'].shift(1).fillna(0.0)
    df['近仗末腳3F_EMA'] = gh['agari_z'].apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean()).reset_index(level=0, drop=True).fillna(0.0)

    df['近仗名次百分位EMA'] = gh['finish_pct'].apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean()).reset_index(level=0, drop=True).fillna(0.48)
    p1 = gh['finish_pct'].shift(1).fillna(0.48)
    p2 = gh['finish_pct'].shift(2).fillna(p1)
    df['狀態動能斜率'] = (p1 - p2).clip(-1.0, 1.0)

    df['上仗勝負秒差'] = gh['margin_sec'].shift(1).fillna(-0.6)
    df['近三仗秒差EMA'] = gh['margin_sec'].apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean()).reset_index(level=0, drop=True).fillna(-0.6)

    df['pred_early_pos'] = gh['early_pos'].apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean()).reset_index(level=0, drop=True).fillna(df['field_size'] * 0.5)

    # 過往市場預期與超越人氣表現
    df['past_mkt_prob'] = (0.80 / df['単勝_num'].clip(1.1, 300.0)).fillna(0.06)
    df['近仗市場預期實力'] = gh['past_mkt_prob'].apply(lambda s: s.shift(1).ewm(alpha=0.5, min_periods=1).mean()).reset_index(level=0, drop=True).fillna(0.06)
    pop_pct = ((df['field_size'] - df['人気_num'].fillna(df['field_size'] * 0.5)) / (df['field_size'] - 1.0)).clip(0.0, 1.0)
    df['_vs_pop'] = df['finish_pct'] - pop_pct
    df['上仗超越人氣表現'] = gh['_vs_pop'].shift(1).fillna(0.0)

    # 場地適性（芝/泥、左/右轉、急坂、距離）
    for col_k, out_c in [('芝ダ', '同芝泥適性'), ('is_left', '同左右轉適性'), ('is_hill', '急坂場地適性'), ('dist_bucket', '同距離適性')]:
        r_c = df.groupby(['horse_id', col_k]).cumcount().astype(float)
        t3_c = df.groupby(['horse_id', col_k])['is_top3'].cumsum() - df['is_top3']
        df[out_c] = (t3_c + 1.0) / (r_c + 4.0)

    # 2.5 海外遠征超強馬 (horse_id 第5~6碼為 '19' 或具國際評分且無日本重賞紀錄) 賽前評分補償，避免被誤判為日本條件賽新馬！
    zero_run_mask = (df['cum_runs'] == 0) & (df['賽事級別分'] >= 2.0)
    if zero_run_mask.any():
        for idx_z in df[zero_run_mask].index:
            ir = lookup_intl_rating_prior(df.at[idx_z, '馬名'], df.at[idx_z, 'horse_id'])
            if ir is None:
                continue
            tier = float(np.clip((ir - 110.0) / 10.0, 0.0, 2.0))
            df.at[idx_z, '前仗級別分'] = 3.0 if ir >= 117.0 else 2.2
            df.at[idx_z, '級別升降差'] = df.at[idx_z, '賽事級別分'] - df.at[idx_z, '前仗級別分']
            df.at[idx_z, '重賞實績積分'] = float(np.clip(2.0 + 3.8 * tier, 1.5, 9.5))
            df.at[idx_z, '平滑歷史勝率'] = float(np.clip(0.13 + 0.17 * tier, 0.12, 0.45))
            df.at[idx_z, '平滑歷史入位率'] = float(np.clip(0.34 + 0.22 * tier, 0.30, 0.76))
            df.at[idx_z, '近仗名次百分位EMA'] = float(np.clip(0.58 + 0.18 * tier, 0.55, 0.92))
            df.at[idx_z, '上仗速勢表現'] = float(0.25 + 0.85 * tier)
            df.at[idx_z, '近仗速勢EMA'] = float(0.25 + 0.85 * tier)
            df.at[idx_z, '近五仗巔峰速勢'] = float(0.55 + 0.95 * tier)
            df.at[idx_z, '上仗末腳3F優勢'] = float(0.20 + 0.65 * tier)
            df.at[idx_z, '近仗末腳3F_EMA'] = float(0.20 + 0.65 * tier)
            df.at[idx_z, '上仗勝負秒差'] = float(-0.15 + 0.30 * tier)
            df.at[idx_z, '近三仗秒差EMA'] = float(-0.15 + 0.30 * tier)
            df.at[idx_z, '近仗市場預期實力'] = float(np.clip(0.08 + 0.13 * tier, 0.08, 0.34))
            df.at[idx_z, '同芝泥適性'] = float(np.clip(0.36 + 0.16 * tier, 0.35, 0.68))
            df.at[idx_z, '同距離適性'] = float(np.clip(0.36 + 0.16 * tier, 0.35, 0.68))
            df.at[idx_z, '同左右轉適性'] = float(np.clip(0.34 + 0.14 * tier, 0.34, 0.62))

    # 3. 全域時序因果貝葉斯騎師、練馬師
    df = df.sort_values(by=['日期_dt', 'race_id', '着順_num']).reset_index(drop=True)
    jr = df.groupby('騎手_zh').cumcount().astype(float)
    jw = df.groupby('騎手_zh')['is_win'].cumsum() - df['is_win']
    j3 = df.groupby('騎手_zh')['is_top3'].cumsum() - df['is_top3']
    jpw = np.array([JRA_ELITE_JOCKEYS.get(j, 0.07) for j in df['騎手_zh']])
    jpp = np.clip(jpw * 2.8, 0.20, 0.52)
    j_sk = 0.65 * ((jw + 12.0 * jpw) / (jr + 12.0)) + 0.35 * ((j3 + 12.0 * jpp) / (jr + 12.0))

    tr = df.groupby('調教師_clean').cumcount().astype(float)
    tw = df.groupby('調教師_clean')['is_win'].cumsum() - df['is_win']
    t3 = df.groupby('調教師_clean')['is_top3'].cumsum() - df['is_top3']
    tpw = np.array([JRA_ELITE_TRAINERS.get(t, 0.07) for t in df['調教師_clean']])
    tpp = np.clip(tpw * 2.8, 0.21, 0.50)
    t_sk = 0.65 * ((tw + 12.0 * tpw) / (tr + 12.0)) + 0.35 * ((t3 + 12.0 * tpp) / (tr + 12.0))

    df['綜合JRA騎練指數'] = 0.65 * j_sk + 0.35 * t_sk

    # 馬體重增減幅（例如 498(+6) -> +0.6，極端暴瘦/暴重警訊）
    def _parse_bw_delta(v):
        if pd.isna(v):
            return 0.0
        m = re.search(r'\(([+-]?\d+)\)', str(v))
        if not m:
            return 0.0
        return float(np.clip(float(m.group(1)) / 10.0, -1.5, 1.5))

    df['馬體重增減幅'] = df['馬体重'].apply(_parse_bw_delta) if '馬体重' in df.columns else 0.0

    # 嚴格因果近 120 日騎師重賞手風 (closed='left')
    daily_j = (
        df.groupby(['騎手_zh', '日期_dt'], sort=True)
        .agg(_r=('is_win', 'count'), _w=('is_win', 'sum'), _p3=('is_top3', 'sum'))
        .reset_index()
        .sort_values(['騎手_zh', '日期_dt'])
    )
    j120_frames = []
    for jn, g in daily_j.groupby('騎手_zh', sort=False):
        gi = g.set_index('日期_dt')
        rl = gi[['_r', '_w', '_p3']].rolling('120D', closed='left').sum().fillna(0.0)
        pw = JRA_ELITE_JOCKEYS.get(jn, 0.07)
        pp = min(0.50, max(0.20, pw * 2.8))
        sc = 0.65 * ((rl['_w'] + 8.0 * pw) / (rl['_r'] + 8.0)) + 0.35 * ((rl['_p3'] + 8.0 * pp) / (rl['_r'] + 8.0))
        j120_frames.append(pd.DataFrame({'騎手_zh': jn, '日期_dt': rl.index, '_j120': sc.values}))
    if j120_frames:
        j120_lu = pd.concat(j120_frames, ignore_index=True)
        df['近120日騎師手風'] = df[['騎手_zh', '日期_dt']].merge(j120_lu, on=['騎手_zh', '日期_dt'], how='left')['_j120'].fillna(0.11).values
    else:
        df['近120日騎師手風'] = 0.11

    # 4. 同場相對物理特徵
    mean_w = df.groupby('race_id')['斤量_num'].transform('mean')
    df['負重性齡優勢'] = [score_jra_weight_age(w, mw, a, sx) for w, mw, a, sx in zip(df['斤量_num'], mean_w, df['age'], df['sex'])]
    df['_is_ldr'] = (df['pred_early_pos'] <= df['field_size'] * 0.25).astype(int)
    n_ldr = df.groupby('race_id')['_is_ldr'].transform('sum')

    df['精確枠番檔位優勢'] = [
        calculate_jra_draw_advantage(v, s, d, hno, fs)
        for v, s, d, hno, fs in zip(df['競馬場'], df['芝ダ'], df['距離_num'], df['馬番_num'], df['field_size'])
    ]
    df['步速跑法協同指數'] = [
        calculate_jra_pace_synergy(ep, hno, nl, fs)
        for ep, hno, nl, fs in zip(df['pred_early_pos'], df['馬番_num'], n_ldr, df['field_size'])
    ]

    df['qid'] = df.groupby('race_id', sort=False).ngroup()
    df = df.sort_values(by=['qid', '着順_num']).reset_index(drop=True)
    return df, {'time_par': time_par, 'agari_par': agari_par}


def build_jra_snapshot(raw_df, par_maps=None, cutoff_date=None):
    """建構截至 cutoff_date 之前的 JRA 記憶快照（供實戰預測與無洩漏回測使用）"""
    work = raw_df.copy()
    work['日期_dt'] = pd.to_datetime(work['日期'], errors='coerce')
    work = work[work['日期_dt'].notna()].copy()
    if cutoff_date is not None:
        work = work[work['日期_dt'] < pd.to_datetime(cutoff_date)].copy()

    work['着順_num'] = pd.to_numeric(work['着順'], errors='coerce')
    work = work[work['着順_num'].notna() & (work['着順_num'] >= 1)].copy()
    if work.empty:
        return {'horses': {}, 'jockeys': {}, 'trainers': {}, 'par_maps': par_maps or {'time_par': {}, 'agari_par': {}}}

    work['horse_id'] = work['horse_id'].astype(str)
    work['距離_num'] = pd.to_numeric(work['距離'], errors='coerce').fillna(2000.0)
    work['dist_bucket'] = (np.round(work['距離_num'] / 200.0) * 200.0).astype(int)
    work['賽事級別分'] = work['級別'].apply(grade_to_level)
    work['騎手_zh'] = work['騎手'].apply(normalize_jockey_name)
    work['調教師_clean'] = work['調教師'].fillna('未知').astype(str).str.strip()
    work['is_left'] = work['競馬場'].isin(LEFT_TURN_VENUES).astype(int)
    work['is_hill'] = work['競馬場'].isin(STEEP_HILL_VENUES).astype(int)
    work['going_fast'] = work['馬場狀態'].apply(lambda x: 'FAST' if str(x) == '良' else 'SOFT')
    work['finish_sec'] = work['タイム'].apply(parse_jra_time_sec)
    work['上り3F_num'] = pd.to_numeric(work['上り3F'], errors='coerce')
    work['単勝_num'] = pd.to_numeric(work['単勝'], errors='coerce')
    work['人気_num'] = pd.to_numeric(work['人気'], errors='coerce')
    work['is_win'] = (work['着順_num'] == 1).astype(float)
    work['is_top3'] = (work['着順_num'] <= 3).astype(float)
    work['margin_sec'] = [parse_jra_margin_sec(m, r) for m, r in zip(work['着差'], work['着順_num'])]
    work['early_pos'] = work['通過'].apply(parse_jra_early_pos)
    work['field_size'] = work.groupby('race_id')['馬番'].transform('count').clip(lower=8)
    work['finish_pct'] = ((work['field_size'] - work['着順_num']) / (work['field_size'] - 1.0)).clip(0.0, 1.0)

    if par_maps is None:
        vt = work[work['finish_sec'].notna()]
        gpt = vt.groupby(['芝ダ', '距離_num', 'going_fast'])['finish_sec'].agg(['mean', 'std']).reset_index()
        gpt['std'] = gpt['std'].fillna(1.2).clip(0.5, 3.0)
        tp = {(r['芝ダ'], float(r['距離_num']), r['going_fast']): (float(r['mean']), float(r['std'])) for _, r in gpt.iterrows()}

        va = work[work['上り3F_num'].notna() & (work['上り3F_num'] >= 31.0) & (work['上り3F_num'] <= 45.0)]
        gpa = va.groupby(['芝ダ', 'going_fast'])['上り3F_num'].agg(['mean', 'std']).reset_index()
        gpa['std'] = gpa['std'].fillna(1.1).clip(0.5, 2.5)
        ap = {(r['芝ダ'], r['going_fast']): (float(r['mean']), float(r['std'])) for _, r in gpa.iterrows()}
        par_maps = {'time_par': tp, 'agari_par': ap}

    tp, ap = par_maps['time_par'], par_maps['agari_par']
    pm_t = np.array([tp.get((s, float(d), g), (d / 16.0, 1.2))[0] for s, d, g in zip(work['芝ダ'], work['距離_num'], work['going_fast'])])
    ps_t = np.array([tp.get((s, float(d), g), (d / 16.0, 1.2))[1] for s, d, g in zip(work['芝ダ'], work['距離_num'], work['going_fast'])])
    work['speed_z'] = np.where(work['finish_sec'].notna(), np.clip(-(work['finish_sec'] - pm_t) / ps_t, -3.5, 3.5), np.nan)

    pm_a = np.array([ap.get((s, g), (35.0 if s == '芝' else 37.5, 1.1))[0] for s, g in zip(work['芝ダ'], work['going_fast'])])
    ps_a = np.array([ap.get((s, g), (35.0 if s == '芝' else 37.5, 1.1))[1] for s, g in zip(work['芝ダ'], work['going_fast'])])
    va_m = work['上り3F_num'].notna() & (work['上り3F_num'] >= 31.0) & (work['上り3F_num'] <= 45.0)
    work['agari_z'] = np.where(va_m, np.clip(-(work['上り3F_num'] - pm_a) / ps_a, -3.5, 3.5), np.nan)

    work['past_mkt_prob'] = (0.80 / work['単勝_num'].clip(1.1, 300.0)).fillna(0.06)
    pop_pct = ((work['field_size'] - work['人気_num'].fillna(work['field_size'] * 0.5)) / (work['field_size'] - 1.0)).clip(0.0, 1.0)
    work['vs_pop'] = work['finish_pct'] - pop_pct
    work['g_pts'] = np.where(work['is_win'] == 1, work['賽事級別分'], np.where(work['is_top3'] == 1, work['賽事級別分'] * 0.6, 0.0))

    work = work.sort_values(by=['horse_id', '日期_dt', 'race_id']).reset_index(drop=True)
    horses = {}
    for hid, grp in work.groupby('horse_id', sort=False):
        sz = grp['speed_z'].dropna()
        az = grp['agari_z'].dropna()
        ep = grp['early_pos'].dropna()
        pct = grp['finish_pct']
        horses[hid] = {
            'runs': float(len(grp)),
            'wins': float(grp['is_win'].sum()),
            'top3': float(grp['is_top3'].sum()),
            'g_pts': float(min(12.0, grp['g_pts'].sum())),
            'last_date': grp['日期_dt'].iloc[-1],
            'last_grade': float(grp['賽事級別分'].iloc[-1]),
            'last_dist': float(grp['距離_num'].iloc[-1]),
            'last_sz': float(sz.iloc[-1]) if len(sz) else 0.0,
            'ema_sz': float(sz.ewm(alpha=0.5, min_periods=1).mean().iloc[-1]) if len(sz) else 0.0,
            'best5_sz': float(sz.tail(5).max()) if len(sz) else 0.0,
            'last_az': float(az.iloc[-1]) if len(az) else 0.0,
            'ema_az': float(az.ewm(alpha=0.5, min_periods=1).mean().iloc[-1]) if len(az) else 0.0,
            'ema_pct': float(pct.ewm(alpha=0.5, min_periods=1).mean().iloc[-1]),
            'momentum': float(np.clip(pct.iloc[-1] - (pct.iloc[-2] if len(pct) >= 2 else pct.iloc[-1]), -1.0, 1.0)),
            'last_ms': float(grp['margin_sec'].iloc[-1]),
            'ema_ms': float(grp['margin_sec'].ewm(alpha=0.5, min_periods=1).mean().iloc[-1]),
            'pred_ep': float(ep.ewm(alpha=0.5, min_periods=1).mean().iloc[-1]) if len(ep) else 8.0,
            'ema_mkt': float(grp['past_mkt_prob'].ewm(alpha=0.5, min_periods=1).mean().iloc[-1]),
            'last_vs_pop': float(grp['vs_pop'].iloc[-1]),
            'surf_stats': {k: (float(len(g)), float(g['is_top3'].sum())) for k, g in grp.groupby('芝ダ')},
            'left_stats': {int(k): (float(len(g)), float(g['is_top3'].sum())) for k, g in grp.groupby('is_left')},
            'hill_stats': {int(k): (float(len(g)), float(g['is_top3'].sum())) for k, g in grp.groupby('is_hill')},
            'dist_stats': {int(k): (float(len(g)), float(g['is_top3'].sum())) for k, g in grp.groupby('dist_bucket')},
            'going_stats': {str(k): (float(len(g)), float(g['is_top3'].sum())) for k, g in grp.groupby('going_fast')},
        }

    jockeys = {j: (float(len(g)), float(g['is_win'].sum()), float(g['is_top3'].sum())) for j, g in work.groupby('騎手_zh')}
    trainers = {t: (float(len(g)), float(g['is_win'].sum()), float(g['is_top3'].sum())) for t, g in work.groupby('調教師_clean')}
    ref_dt = pd.to_datetime(cutoff_date) if cutoff_date is not None else (work['日期_dt'].max() + pd.Timedelta(days=1))
    rec120 = work[work['日期_dt'] >= (ref_dt - pd.Timedelta(days=120))]
    jockeys_120d = {j: (float(len(g)), float(g['is_win'].sum()), float(g['is_top3'].sum())) for j, g in rec120.groupby('騎手_zh')}

    return {'horses': horses, 'jockeys': jockeys, 'jockeys_120d': jockeys_120d, 'trainers': trainers, 'par_maps': par_maps}


def parse_past5_cell(cell_text, par_maps):
    """從 netkeiba shutuba_past.html 的單格過去戰績萃取精確數值特徵（支援未跑過重賞的新星！）"""
    txt = re.sub(r'\s+', ' ', str(cell_text)).strip()
    if not txt or len(txt) < 12:
        return None
    dt_m = re.search(r'(\d{4})\.(\d{2})\.(\d{2})', txt)
    if not dt_m:
        return None
    r_dt = pd.Timestamp(f"{dt_m.group(1)}-{dt_m.group(2)}-{dt_m.group(3)}")

    # 競馬場與名次：例如 '2026.11.08 京都 4 みやこS GIII ダ1800 1:50.2 良 16頭 5番 9人 ... 10-10-9-8 (36.1) ... (0.6)'
    rk_m = re.search(r'\d{4}\.\d{2}\.\d{2}\s+\S+\s+(\d+)\s+', txt)
    if not rk_m:
        return None
    rank = int(rk_m.group(1))

    surf_m = re.search(r'(芝|ダ)(\d{4})', txt)
    surf = surf_m.group(1) if surf_m else '芝'
    dist = float(surf_m.group(2)) if surf_m else 1800.0

    # netkeiba 過去戰績單格馬場標記為 良 / 稍(稍重) / 重 / 不(不良)
    if re.search(r'(?:\s|^)(不良|稍重|稍|重|不)(?:\s+\d+頭)', txt):
        going = 'SOFT'
    elif re.search(r'(?:\s|^)良(?:\s+\d+頭)', txt):
        going = 'FAST'
    else:
        going = 'FAST' if ' 良 ' in txt else 'SOFT'
    t_m = re.search(r'(\d+:\d{2}\.\d)', txt)
    f_sec = parse_jra_time_sec(t_m.group(1)) if t_m else np.nan

    fs_m = re.search(r'(\d+)頭', txt)
    fs = float(fs_m.group(1)) if fs_m else 16.0
    pop_m = re.search(r'(\d+)人', txt)
    pop = float(pop_m.group(1)) if pop_m else fs * 0.5

    ag_m = re.search(r'\((\d{2}\.\d)\)', txt)
    ag_sec = float(ag_m.group(1)) if ag_m else np.nan

    pos_m = re.search(r'(\d+(?:-\d+)+)', txt)
    ep = parse_jra_early_pos(pos_m.group(1)) if pos_m else np.nan

    # 最後一個括號通常是秒差，如 (0.6) 或 (-0.1)
    m_secs = re.findall(r'\((-?\d+\.\d)\)', txt)
    margin_sec = -0.5
    if m_secs:
        # 區分上り3F (~33~42) 與秒差 (-3.0 ~ +5.0)
        for ms in reversed(m_secs):
            mv = float(ms)
            if abs(mv) < 15.0:
                margin_sec = float(np.clip(-mv, -3.5, 1.5))
                break

    grade_lv = grade_to_level(txt)
    venue_m = re.search(r'\d{4}\.\d{2}\.\d{2}\s+(\S+)', txt)
    venue = venue_m.group(1) if venue_m else '東京'

    tp = par_maps.get('time_par', {})
    ap = par_maps.get('agari_par', {})
    tm, ts = tp.get((surf, dist, going), (dist / 16.0, 1.2))
    am, as_ = ap.get((surf, going), (35.0 if surf == '芝' else 37.5, 1.1))
    sz = float(np.clip(-(f_sec - tm) / ts, -3.5, 3.5)) if not pd.isna(f_sec) else np.nan
    az = float(np.clip(-(ag_sec - am) / as_, -3.5, 3.5)) if not pd.isna(ag_sec) else np.nan

    fpct = float(np.clip((fs - rank) / max(fs - 1.0, 1.0), 0.0, 1.0))
    pop_pct = float(np.clip((fs - pop) / max(fs - 1.0, 1.0), 0.0, 1.0))
    est_mkt = float(np.clip(1.0 / (pop * 1.45 + 0.5), 0.01, 0.55))

    return {
        'date': r_dt, 'venue': venue, 'rank': rank, 'fs': fs, 'surf': surf, 'dist': dist,
        'grade_lv': grade_lv, 'sz': sz, 'az': az, 'ep': ep, 'margin_sec': margin_sec,
        'fpct': fpct, 'vs_pop': fpct - pop_pct, 'est_mkt': est_mkt,
        'is_left': 1 if venue in LEFT_TURN_VENUES else 0,
        'is_hill': 1 if venue in STEEP_HILL_VENUES else 0,
        'dist_bucket': int(round(dist / 200.0) * 200),
        'going': going,
    }


def _normalize_jra_going_token(tok):
    s = str(tok or '').strip()
    if not s:
        return ''
    if '不良' in s or s == '不':
        return '不良'
    if '稍重' in s or '稍' in s:
        return '稍重'
    if '重' in s:
        return '重'
    if '良' in s:
        return '良'
    return ''


def parse_jra_going_from_netkeiba(soup, d1_text=""):
    """精準解析 netkeiba .RaceData01 的馬場狀態（含單字簡寫『稍』=稍重、『不』=不良）"""
    if soup is not None:
        for sel in ('.RaceData01 .Item03', '.RaceData01 .Item04'):
            for el in soup.select(sel):
                t = re.sub(r'[\s/:：馬場]+', '', el.get_text())
                g = _normalize_jra_going_token(t)
                if g:
                    return g
    d1 = str(d1_text or '')
    m = re.search(r'(?:馬場[：:]\s*|/\s*(?:予報\s*)?|\s)(不良|稍重|重|稍|不|良)(?=\s|/|$)', d1)
    if m:
        return _normalize_jra_going_token(m.group(1))
    return ''


def fetch_yahoo_jra_going(race_id_12, session=None):
    """向 Yahoo スポーツナビ競馬交叉確認最新官方馬場狀態（良/稍重/重/不良）"""
    s_rid = str(race_id_12 or '').strip()
    rid10 = s_rid[2:] if len(s_rid) == 12 else s_rid
    if len(rid10) != 10 or not rid10.isdigit():
        return ''
    sess = session or create_jra_session(4)
    cache_dir = os.path.join(BASE_DIR, "jra_html_cache")
    cache_file = os.path.join(cache_dir, f"yahoo_denma_{rid10}.html")
    html_txt = None
    now_ts = datetime.now().timestamp()
    if os.path.exists(cache_file):
        try:
            age_sec = now_ts - os.path.getmtime(cache_file)
            if age_sec < 300:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cand = f.read()
                if re.search(r'馬場[：:]\s*(不良|稍重|重|良)', cand) or age_sec < 90:
                    html_txt = cand
        except Exception:
            html_txt = None
    if html_txt is None:
        try:
            r = sess.get(f"https://sports.yahoo.co.jp/keiba/race/denma/{rid10}/", timeout=6)
            if r.status_code == 200 and len(r.text) > 1000:
                html_txt = r.text
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    with open(cache_file, "w", encoding="utf-8") as f:
                        f.write(html_txt)
                except Exception:
                    pass
        except Exception:
            pass
    if not html_txt:
        return ''
    m = re.search(r'馬場[：:]\s*(不良|稍重|重|良)', html_txt)
    return m.group(1) if m else ''


def fetch_jra_shutuba_past(race_id, par_maps, session=None):
    """
    抓取 netkeiba 出馬表 (shutuba_past.html) + 即時/予想獨贏賠率！
    一次回傳 (race_meta, runners_list)，每匹馬自帶最近 5 仗完整戰績（含非重賞前哨戰與 上がり3F）。
    內建本地 HTML 快取（30 分鐘內免重複請求 netkeiba；若遇暫時限流自動回退快取）。
    """
    sess = session or create_jra_session(8)
    cache_dir = os.path.join(BASE_DIR, "jra_html_cache")
    cache_file = os.path.join(cache_dir, f"shutuba_{race_id}.html")

    txt = None
    now_ts = datetime.now().timestamp()
    if os.path.exists(cache_file):
        try:
            age_sec = now_ts - os.path.getmtime(cache_file)
            if age_sec < 600:  # 10 分鐘快取；若尚無馬場狀態則縮短為 90 秒以便即時捕捉公佈
                with open(cache_file, "r", encoding="utf-8") as f:
                    cand = f.read()
                has_going_tag = bool(re.search(r'class=["\']Item0[34]["\'][^>]*>\s*(?:不良|稍重|稍|重|不|良)', cand))
                if has_going_tag or age_sec < 90:
                    txt = cand
        except Exception:
            txt = None

    if txt is None:
        url = f"https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}"
        try:
            r = sess.get(url, timeout=10)
            if r.status_code == 200 and len(r.content) > 500:
                txt = decode_netkeiba(r.content)
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    with open(cache_file, "w", encoding="utf-8") as f:
                        f.write(txt)
                except Exception:
                    pass
        except Exception:
            pass

    # 若線上失敗（例如 HTTP 400 限流），嘗試回退較舊的本地快取
    if txt is None and os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                txt = f.read()
        except Exception:
            txt = None

    if not txt:
        return None, []
    soup = BeautifulSoup(txt, 'lxml')

    rname_el = soup.select_one('.RaceName')
    race_name = re.sub(r'\s+', ' ', rname_el.get_text()).strip() if rname_el else f"Race {race_id}"
    d1_el = soup.select_one('.RaceData01')
    d2_el = soup.select_one('.RaceData02')
    d1 = re.sub(r'\s+', ' ', d1_el.get_text()).strip() if d1_el else ""
    d2 = re.sub(r'\s+', ' ', d2_el.get_text()).strip() if d2_el else ""

    surf_m = re.search(r'(芝|ダ)(\d{4})m', d1)
    surface = surf_m.group(1) if surf_m else '芝'
    distance = int(surf_m.group(2)) if surf_m else 2000
    venue = JRA_VENUE_MAP.get(str(race_id)[4:6], '東京')
    direction = '左' if ('左' in d1 or venue in LEFT_TURN_VENUES) else '右'
    going = parse_jra_going_from_netkeiba(soup, d1)
    # 若 netkeiba 尚未標出馬場狀態，即時向 Yahoo スポーツナビ競馬交叉確認（避免誤判成良馬場）
    if not going:
        going = fetch_yahoo_jra_going(race_id, session=sess)

    # 僅在 .RaceName 標題區塊內判斷級別，避免誤判馬匹過去5戰的 G1 圖示
    grade = 'OP'
    rname_html = str(rname_el) if rname_el else ""
    if re.search(r'Icon_GradeType1(?!\d)', rname_html) or 'G1' in race_name or any(k in race_name for k in JRA_RACE_ZH):
        grade = 'G1'
    elif re.search(r'Icon_GradeType2(?!\d)', rname_html) or 'G2' in race_name:
        grade = 'G2'
    elif re.search(r'Icon_GradeType3(?!\d)', rname_html) or 'G3' in race_name:
        grade = 'G3'

    # 嘗試抓取即時賠率 API
    live_odds = {}
    try:
        ro = sess.get(
            f"https://race.netkeiba.com/api/api_get_jra_odds.html?pid=api_get_jra_odds&input=UTF-8&output=json&race_id={race_id}&type=1",
            timeout=6
        )
        if ro.status_code == 200:
            oj = ro.json()
            odds_d = ((oj.get('data') or {}).get('odds') or {}).get('1') or {}
            for k_no, vals in odds_d.items():
                if str(k_no).isdigit() and isinstance(vals, list) and vals:
                    try:
                        ov = float(vals[0])
                        if ov > 0:
                            live_odds[int(k_no)] = ov
                    except Exception:
                        pass
    except Exception:
        pass

    runners = []
    seen_nos = set()
    for tr in soup.select('tr.HorseList'):
        tds = tr.find_all('td')
        if len(tds) < 6:
            continue
        waku_s = tds[0].get_text(strip=True)
        umaban_s = tds[1].get_text(strip=True)
        if not umaban_s.isdigit():
            continue
        h_no = int(umaban_s)
        if h_no in seen_nos:
            continue
        seen_nos.add(h_no)

        # 馬名與 horse_id
        h_name = ""
        horse_id = ""
        h_a = tr.find('a', href=re.compile(r'/horse/\d+'))
        if h_a:
            h_name = h_a.get_text(strip=True)
            hm = re.search(r'/horse/(\d+)', h_a['href'])
            if hm:
                horse_id = hm.group(1)
        if not h_name:
            continue

        # 練馬師
        info_txt = re.sub(r'\s+', ' ', tds[3].get_text()).strip()
        tr_m = re.search(r'(?:美浦|栗東|海外|地方)[・\s]*([^\s]+)', info_txt)
        trainer = tr_m.group(1) if tr_m else '未知'

        # 性齢・騎手・斤量
        j_cell = re.sub(r'\s+', ' ', tds[4].get_text()).strip()
        sa_m = re.search(r'(牡|牝|セ)(\d+)', j_cell)
        sex, age = (sa_m.group(1), float(sa_m.group(2))) if sa_m else ('牡', 4.0)
        wt_m = re.search(r'(\d{2}\.\d)', j_cell)
        weight = float(wt_m.group(1)) if wt_m else 56.0
        j_a = tds[4].find('a', href=re.compile(r'/jockey/'))
        jockey_raw = j_a.get_text(strip=True) if j_a else '未知'
        jockey_zh = normalize_jockey_name(jockey_raw)

        # 若排位表內建予想賠率 (e.g. '3.4' in tds[3]) 作為無即時盤時的輔助
        mkt_odds = live_odds.get(h_no)
        if mkt_odds is None:
            o_el = tr.select_one('.Popular span, .OddsPeople, .Txt_R')
            if o_el:
                om = re.search(r'(\d+\.\d)', o_el.get_text())
                if om:
                    mkt_odds = float(om.group(1))

        # 解析過去 5 仗戰績 (tds[5..9])
        past5 = []
        for p_td in tds[5:10]:
            p_rec = parse_past5_cell(p_td.get_text(" "), par_maps)
            if p_rec is not None:
                past5.append(p_rec)
        # 依時間由舊到新排序
        past5.sort(key=lambda x: x['date'])

        runners.append({
            'waku': int(waku_s) if waku_s.isdigit() else 1,
            'horse_no': h_no,
            'horse_name_jp': h_name,
            'horse_name_zh': '',
            'horse_id': horse_id,
            'sex': sex,
            'age': age,
            'weight': weight,
            'jockey_raw': jockey_raw,
            'jockey_zh': jockey_zh,
            'trainer': trainer,
            'live_odds': mkt_odds,
            'past5': past5,
        })

    # 萃取日期（從 title 或 past 頁面文字）
    dt_m = re.search(r'(\d{4})年(\d{1,2})月(\d{1,2})日', soup.get_text())
    race_date_dt = pd.Timestamp(f"{dt_m.group(1)}-{int(dt_m.group(2)):02d}-{int(dt_m.group(3)):02d}") if dt_m else pd.Timestamp.now()

    race_meta = {
        'race_id': str(race_id),
        'date_dt': race_date_dt,
        'race_name_jp': race_name,
        'race_name_zh': translate_race_name_zh(race_name),
        'grade': grade,
        'venue': venue,
        'surface': surface,
        'distance': distance,
        'direction': direction,
        'going': going,
    }
    return race_meta, runners


def _load_zh_name_cache():
    if os.path.exists(JRA_ZH_CACHE_PATH):
        try:
            with open(JRA_ZH_CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_zh_name_cache(cache_dict):
    try:
        with open(JRA_ZH_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache_dict, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def try_map_hkjc_simulcast_zh_names(race_meta, runners, session=None):
    """
    透過香港賽馬會官方 GraphQL 接口 (S1/S2/S3 越洋轉播賽)，
    依『馬號 == 馬番』100% 精準對應香港馬會官方繁體中文馬名、官方中文騎師名，
    並於 JRA 賠率未開盤時自動帶入馬會越洋轉播即時獨贏賠率！同時自動快取已對應的馬名。
    """
    sess = session or create_jra_session(4)
    iso_date = race_meta['date_dt'].strftime('%Y-%m-%d')
    n_runners = len(runners)
    cache = _load_zh_name_cache()
    cache_updated = False

    # 先套用本地快取中已知的馬會官方譯名
    for r in runners:
        hid = str(r.get('horse_id', ''))
        jp_n = r.get('horse_name_jp', '')
        if hid and hid in cache:
            r['horse_name_zh'] = cache[hid]
        elif jp_n and jp_n in cache:
            r['horse_name_zh'] = cache[jp_n]

    def _norm_jkey(s):
        s = str(s or "").strip()
        for a, b in (("豊", "豐"), ("戸", "戶"), ("横", "橫"), ("浜", "濱"), ("斎", "齋"), ("斉", "齊"), ("内", "內"), ("沢", "澤"), ("広", "廣"), ("竜", "龍"), ("幸", "幸"), ("ルメール", "李慕華"), ("スミヨン", "蘇銘倫"), ("モレイラ", "莫雷拉"), ("ムーア", "莫雅"), ("マーカンド", "馬昆"), ("レーン", "連達文"), ("マクドナルド", "麥道朗"), ("デムーロ", "杜滿")):
            s = s.replace(a, b)
        return re.sub(r'[\s\.・]+', '', s)

    local_j_by_no = {int(r['horse_no']): _norm_jkey(r.get('jockey_zh') or r.get('jockey') or '') for r in runners}

    matched_race = None
    best_score = (-1, -1)
    for v_code in ('S1', 'S2', 'S3'):
        try:
            resp = sess.post(
                "https://info.cld.hkjc.com/graphql/base/",
                json={
                    "operationName": "racing",
                    "variables": {"date": iso_date, "venueCode": v_code},
                    "query": HKJC_RACING_GQL_QUERY,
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
                continue
            data = resp.json()
            for mtg in ((data.get("data") or {}).get("raceMeetings") or []):
                for rc in (mtg.get("races") or []):
                    hk_runners = rc.get("runners") or []
                    if not hk_runners or abs(len(hk_runners) - n_runners) > 2:
                        continue
                    jpn_cnt = sum(1 for x in hk_runners if "(JPN)" in str(x.get("name_en", "")).upper())
                    if jpn_cnt < max(4, len(hk_runners) // 3):
                        continue
                    # 嚴格核對同馬號的騎師姓氏/名字是否一致，杜絕多場越洋賽 (S1-R1~R8) 抓錯場次！
                    j_hits = 0
                    for x in hk_runners:
                        no_s = str(x.get("no", "")).strip()
                        if not no_s.isdigit():
                            continue
                        loc_j = local_j_by_no.get(int(no_s), "")
                        hk_j = _norm_jkey((x.get("jockey") or {}).get("name_ch", ""))
                        if loc_j and hk_j and (loc_j[:2] in hk_j or hk_j[:2] in loc_j or loc_j[:1] == hk_j[:1] and len(loc_j) >= 2 and loc_j[:2] == hk_j[:2]):
                            j_hits += 1
                    exact_len = 1 if len(hk_runners) == n_runners else 0
                    sc = (j_hits, exact_len)
                    if j_hits >= max(4, n_runners // 3) and sc > best_score:
                        best_score = sc
                        matched_race = hk_runners
        except Exception:
            continue

    mapped_cnt = 0
    if matched_race:
        by_no = {}
        for x in matched_race:
            no_s = str(x.get("no", "")).strip()
            if no_s.isdigit():
                by_no[int(no_s)] = x

        for r in runners:
            hk_r = by_no.get(r['horse_no'])
            if not hk_r:
                continue
            zh_n = str(hk_r.get("name_ch", "")).strip()
            if zh_n:
                r['horse_name_zh'] = zh_n
                mapped_cnt += 1
                if r.get('horse_id'):
                    cache[str(r['horse_id'])] = zh_n
                    cache_updated = True
                if r.get('horse_name_jp'):
                    cache[r['horse_name_jp']] = zh_n
                    cache_updated = True

            # 同步使用馬會官方繁體中文騎師譯名（如 石川 -> 石川裕紀人）
            j_ch = str((hk_r.get("jockey") or {}).get("name_ch", "")).strip()
            if j_ch:
                r['jockey_zh'] = j_ch

            # 若馬會越洋轉播提供國際評分與 6 次近績，一併同步給海外遠征馬！
            if hk_r.get('internationalRating') and not r.get('intl_rating'):
                r['intl_rating'] = hk_r.get('internationalRating')
            if hk_r.get('last6run') and not r.get('hkjc_form6'):
                r['hkjc_form6'] = str(hk_r.get('last6run'))

            # 若 netkeiba 尚未有賠率，自動補入馬會越洋轉播即時獨贏賠率
            if r.get('live_odds') is None and hk_r.get('winOdds'):
                try:
                    wo = float(hk_r['winOdds'])
                    if wo > 1.0:
                        r['live_odds'] = wo
                except Exception:
                    pass

    if cache_updated:
        _save_zh_name_cache(cache)

    return sum(1 for r in runners if r.get('horse_name_zh'))


def build_jra_feature_matrix(runners, race_meta, snapshot, ignore_jockey=False):
    """對單場 JRA 比賽建構與訓練集 100% 對齊的 27 維度特徵矩陣（融合本地重賞記憶庫 + shutuba_past 過去5戰）"""
    if not runners:
        return pd.DataFrame(columns=JRA_FEATURE_COLS)

    venue = race_meta['venue']
    surface = race_meta['surface']
    dist = float(race_meta['distance'])
    dist_b = int(round(dist / 200.0) * 200)
    is_left = 1 if venue in LEFT_TURN_VENUES else 0
    is_hill = 1 if venue in STEEP_HILL_VENUES else 0
    grade_lv = grade_to_level(race_meta['grade'])
    race_dt = pd.to_datetime(race_meta['date_dt'])
    fs = len(runners)

    mean_w = float(np.mean([r['weight'] for r in runners]))

    # 先估計各駒早段跑法以計算同場逃馬步速壓力
    enriched = []
    for r in runners:
        hid = str(r.get('horse_id', ''))
        mem = snapshot['horses'].get(hid)
        p5 = r.get('past5') or []
        if p5:
            eps = [x['ep'] for x in p5 if not pd.isna(x['ep'])]
            pred_ep = float(pd.Series(eps).ewm(alpha=0.5, min_periods=1).mean().iloc[-1]) if eps else (mem['pred_ep'] if mem else fs * 0.5)
        elif mem:
            pred_ep = mem['pred_ep']
        else:
            pred_ep = fs * 0.5
        enriched.append({**r, '_mem': mem, '_p5': p5, '_ep': pred_ep})

    n_leaders = sum(1 for x in enriched if x['_ep'] <= fs * 0.25)

    rows = []
    for x in enriched:
        mem = x['_mem']
        p5 = x['_p5']

        # 優先融合過去 5 仗實時資料 (p5，包含非重賞前哨戰！) 與重賞記憶庫 (mem)
        if p5:
            runs = max(float(len(p5)), mem['runs'] if mem else 0.0)
            p5_wins = sum(1.0 for k in p5 if k['rank'] == 1)
            p5_top3 = sum(1.0 for k in p5 if k['rank'] <= 3)
            wins = max(p5_wins, mem['wins'] if mem else 0.0)
            top3 = max(p5_top3, mem['top3'] if mem else 0.0)

            szs = [k['sz'] for k in p5 if not pd.isna(k['sz'])]
            azs = [k['az'] for k in p5 if not pd.isna(k['az'])]
            pcts = [k['fpct'] for k in p5]
            mss = [k['margin_sec'] for k in p5]
            mkts = [k['est_mkt'] for k in p5]

            last_sz = szs[-1] if szs else (mem['last_sz'] if mem else 0.0)
            ema_sz = float(pd.Series(szs).ewm(alpha=0.5, min_periods=1).mean().iloc[-1]) if szs else (mem['ema_sz'] if mem else 0.0)
            best5_sz = max(szs) if szs else (mem['best5_sz'] if mem else 0.0)
            last_az = azs[-1] if azs else (mem['last_az'] if mem else 0.0)
            ema_az = float(pd.Series(azs).ewm(alpha=0.5, min_periods=1).mean().iloc[-1]) if azs else (mem['ema_az'] if mem else 0.0)

            ema_pct = float(pd.Series(pcts).ewm(alpha=0.5, min_periods=1).mean().iloc[-1])
            momentum = float(np.clip(pcts[-1] - (pcts[-2] if len(pcts) >= 2 else pcts[-1]), -1.0, 1.0))
            last_ms = mss[-1]
            ema_ms = float(pd.Series(mss).ewm(alpha=0.5, min_periods=1).mean().iloc[-1])
            ema_mkt = float(pd.Series(mkts).ewm(alpha=0.5, min_periods=1).mean().iloc[-1])
            last_vs_pop = p5[-1]['vs_pop']

            prev_grade = p5[-1]['grade_lv']
            last_dist = p5[-1]['dist']
            rest_days = (race_dt - p5[-1]['date']).days
            g_pts = mem['g_pts'] if mem else min(12.0, sum(
                k['grade_lv'] if k['rank'] == 1 else (k['grade_lv'] * 0.6 if k['rank'] <= 3 else 0.0)
                for k in p5 if k['grade_lv'] >= 1.0
            ))

            # 結合 p5 與 mem 計算場地/左右/急坂/距離適性
            def aff(key_name, target_v, mem_key):
                pr = sum(1.0 for k in p5 if k[key_name] == target_v)
                p3 = sum(1.0 for k in p5 if k[key_name] == target_v and k['rank'] <= 3)
                mr, m3 = mem[mem_key].get(target_v, (0.0, 0.0)) if mem else (0.0, 0.0)
                return (max(p3, m3) + 1.0) / (max(pr, mr) + 4.0)

            surf_aff = aff('surf', surface, 'surf_stats')
            left_aff = aff('is_left', is_left, 'left_stats')
            hill_aff = aff('is_hill', is_hill, 'hill_stats')
            dist_aff = aff('dist_bucket', dist_b, 'dist_stats')
        elif mem:
            runs, wins, top3 = mem['runs'], mem['wins'], mem['top3']
            last_sz, ema_sz, best5_sz = mem['last_sz'], mem['ema_sz'], mem['best5_sz']
            last_az, ema_az = mem['last_az'], mem['ema_az']
            ema_pct, momentum = mem['ema_pct'], mem['momentum']
            last_ms, ema_ms = mem['last_ms'], mem['ema_ms']
            ema_mkt, last_vs_pop = mem['ema_mkt'], mem['last_vs_pop']
            prev_grade, last_dist = mem['last_grade'], mem['last_dist']
            rest_days = (race_dt - mem['last_date']).days
            g_pts = mem['g_pts']

            sr, s3 = mem['surf_stats'].get(surface, (0.0, 0.0))
            lr, l3 = mem['left_stats'].get(is_left, (0.0, 0.0))
            hr, h3 = mem['hill_stats'].get(is_hill, (0.0, 0.0))
            dr_, d3 = mem['dist_stats'].get(dist_b, (0.0, 0.0))
            surf_aff = (s3 + 1.0) / (sr + 4.0)
            left_aff = (l3 + 1.0) / (lr + 4.0)
            hill_aff = (h3 + 1.0) / (hr + 4.0)
            dist_aff = (d3 + 1.0) / (dr_ + 4.0)
        else:
            runs, wins, top3 = 0.0, 0.0, 0.0
            last_sz, ema_sz, best5_sz, last_az, ema_az = 0.0, 0.0, 0.0, 0.0, 0.0
            ema_pct, momentum, last_ms, ema_ms = 0.48, 0.0, -0.6, -0.6
            ema_mkt, last_vs_pop, prev_grade, last_dist, rest_days, g_pts = 0.06, 0.0, 0.5, dist, 28, 0.0
            surf_aff = left_aff = hill_aff = dist_aff = 0.25

        # 貝葉斯騎練指數 + 近120日騎師手風
        if ignore_jockey:
            p_idx = 0.11
            j120_idx = 0.11
        else:
            j_zh = x['jockey_zh']
            jpw = JRA_ELITE_JOCKEYS.get(j_zh, 0.07)
            jpp = min(0.52, max(0.20, jpw * 2.8))
            jr, jw, j3 = snapshot['jockeys'].get(j_zh, (0.0, 0.0, 0.0))
            j_sk = 0.65 * ((jw + 12.0 * jpw) / (jr + 12.0)) + 0.35 * ((j3 + 12.0 * jpp) / (jr + 12.0))

            tr_n = x.get('trainer', '未知')
            tpw = JRA_ELITE_TRAINERS.get(tr_n, 0.07)
            tpp = min(0.50, max(0.21, tpw * 2.8))
            tr, tw, t3 = snapshot['trainers'].get(tr_n, (0.0, 0.0, 0.0))
            t_sk = 0.65 * ((tw + 12.0 * tpw) / (tr + 12.0)) + 0.35 * ((t3 + 12.0 * tpp) / (tr + 12.0))
            p_idx = 0.65 * j_sk + 0.35 * t_sk

            jr120, jw120, j3120 = (snapshot.get('jockeys_120d') or {}).get(j_zh, (0.0, 0.0, 0.0))
            j120_idx = 0.65 * ((jw120 + 8.0 * jpw) / (jr120 + 8.0)) + 0.35 * ((j3120 + 8.0 * jpp) / (jr120 + 8.0))

        # 若有從 HKJC 越洋轉播帶入 6 次近績且本地無過去5戰，推估近仗百分位與勝率
        if not p5 and mem is None and x.get('hkjc_form6'):
            f_nums = [int(v) for v in re.findall(r'\d+', str(x['hkjc_form6'])) if 1 <= int(v) <= 20]
            if f_nums:
                runs = float(len(f_nums))
                wins = float(sum(1 for v in f_nums if v == 1))
                top3 = float(sum(1 for v in f_nums if v <= 3))
                f_pcts = [max(0.0, (14.0 - v) / 13.0) for v in f_nums]
                fw = np.array([0.55 ** i for i in range(len(f_pcts))])
                ema_pct = float(np.sum(np.array(f_pcts) * fw) / np.sum(fw))
                ema_ms = (ema_pct - 0.55) * 1.4
                last_ms = 0.25 if f_nums[0] == 1 else -min(2.0, (f_nums[0] - 1) * 0.16)

        # 海外遠征超強馬國際評分對齊下限（無論有無 past5，絕不讓 125+ 世界級 G1 霸主被當成日本條件馬！）
        ir_val = lookup_intl_rating_prior(
            x.get('horse_name_zh') or x.get('horse_name_jp', ''),
            x.get('horse_id', ''),
            explicit_rating=x.get('intl_rating')
        )
        if ir_val is not None and (mem is None or mem.get('runs', 0) < 2) and grade_lv >= 2.0:
            tier = float(np.clip((ir_val - 110.0) / 10.0, 0.0, 2.0))
            prev_grade = max(prev_grade, 3.0 if ir_val >= 117.0 else 2.2)
            g_pts = max(g_pts, float(np.clip(2.0 + 3.8 * tier, 1.5, 9.5)))
            ema_sz = max(ema_sz, float(0.25 + 0.85 * tier))
            best5_sz = max(best5_sz, float(0.55 + 0.95 * tier))
            last_sz = max(last_sz, float(0.25 + 0.85 * tier))
            ema_az = max(ema_az, float(0.20 + 0.65 * tier))
            last_az = max(last_az, float(0.20 + 0.65 * tier))
            ema_pct = max(ema_pct, float(np.clip(0.58 + 0.18 * tier, 0.55, 0.92)))
            ema_ms = max(ema_ms, float(-0.15 + 0.30 * tier))
            last_ms = max(last_ms, float(-0.15 + 0.30 * tier))
            ema_mkt = max(ema_mkt, float(np.clip(0.08 + 0.13 * tier, 0.08, 0.34)))
            surf_aff = max(surf_aff, float(np.clip(0.36 + 0.16 * tier, 0.35, 0.68)))
            dist_aff = max(dist_aff, float(np.clip(0.36 + 0.16 * tier, 0.35, 0.68)))
            left_aff = max(left_aff, float(np.clip(0.34 + 0.14 * tier, 0.34, 0.62)))
            if runs < 3:
                runs = 6.0
                wins = max(wins, round(runs * min(0.48, 0.14 + 0.17 * tier), 1))
                top3 = max(top3, round(runs * min(0.80, 0.36 + 0.22 * tier), 1))

        bw_delta = float(np.clip(float(x.get('bw_delta', 0.0)), -1.5, 1.5))

        rows.append({
            '賽事級別分': float(grade_lv),
            '前仗級別分': float(prev_grade),
            '級別升降差': float(grade_lv - prev_grade),
            '重賞實績積分': float(g_pts),
            '近仗速勢EMA': float(ema_sz),
            '近五仗巔峰速勢': float(best5_sz),
            '上仗速勢表現': float(last_sz),
            '近仗末腳3F_EMA': float(ema_az),
            '上仗末腳3F優勢': float(last_az),
            '平滑歷史勝率': float((wins + 0.45) / (runs + 5.5)),
            '平滑歷史入位率': float((top3 + 1.35) / (runs + 5.5)),
            '近仗名次百分位EMA': float(ema_pct),
            '上仗勝負秒差': float(last_ms),
            '近三仗秒差EMA': float(ema_ms),
            '狀態動能斜率': float(momentum),
            '近仗市場預期實力': float(ema_mkt),
            '上仗超越人氣表現': float(last_vs_pop),
            '同芝泥適性': float(surf_aff),
            '同左右轉適性': float(left_aff),
            '急坂場地適性': float(hill_aff),
            '同距離適性': float(dist_aff),
            '增減程比例': float(np.clip((dist - last_dist) / 1000.0, -1.2, 1.2)),
            '精確枠番檔位優勢': float(calculate_jra_draw_advantage(venue, surface, dist, x['horse_no'], fs)),
            '步速跑法協同指數': float(calculate_jra_pace_synergy(x['_ep'], x['horse_no'], n_leaders, fs)),
            '負重性齡優勢': float(score_jra_weight_age(x['weight'], mean_w, x['age'], x['sex'])),
            '休養新鮮度分數': float(score_jra_rest_days(rest_days)),
            '馬體重增減幅': bw_delta,
            '綜合JRA騎練指數': float(p_idx),
            '近120日騎師手風': float(j120_idx),
        })

    return pd.DataFrame(rows)[JRA_FEATURE_COLS]


def explain_jra_predictions(model_bundle, X_race, top_k=4):
    """使用 XGBoost 原生 TreeSHAP 拆解日本 JRA 每匹馬的預測理由（正向優勢 / 負向風險）"""
    feat_cols = model_bundle.get('feature_cols', JRA_FEATURE_COLS)
    X_df = X_race[feat_cols]
    n = len(X_df)
    if n == 0:
        return []

    dmat = xgb.DMatrix(X_df, feature_names=list(feat_cols))
    ranker = model_bundle['ranker']
    cls = model_bundle.get('classifier')
    w_r = float(model_bundle.get('w_rank', 0.55))

    try:
        sh_r = ranker.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
        sh_r_norm = sh_r / max(float(np.std(sh_r.sum(axis=1))), 1e-4)
    except Exception:
        sh_r_norm = np.zeros((n, len(feat_cols)), dtype=float)

    if cls is not None:
        try:
            sh_c = cls.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
            sh_c_norm = sh_c / max(float(np.std(sh_c.sum(axis=1))), 1e-4)
            sh_total = w_r * sh_r_norm + (1.0 - w_r) * sh_c_norm
        except Exception:
            sh_total = sh_r_norm
    else:
        sh_total = sh_r_norm

    sh_rel = sh_total - np.mean(sh_total, axis=0, keepdims=True)
    out = []
    for i in range(n):
        items = []
        for j, fn in enumerate(feat_cols):
            val = float(sh_rel[i, j])
            if abs(val) < 0.015:
                continue
            items.append({'feature': fn, 'impact': round(val, 3), 'raw': round(float(X_df.iloc[i, j]), 2)})
        out.append({
            'pros': sorted([x for x in items if x['impact'] > 0], key=lambda x: x['impact'], reverse=True)[:top_k],
            'cons': sorted([x for x in items if x['impact'] < 0], key=lambda x: x['impact'])[:top_k],
        })
    return out


def fetch_jra_races_from_hkjc_simulcast(date_str, session=None):
    """
    【雙資料源備援】當 netkeiba.com 暫時限流 (HTTP 400) 時，
    直接從香港賽馬會官方 GraphQL (S1/S2/S3 越洋轉播賽) 擷取當日日本 G1/重賞排位、
    官方繁體中文馬名、騎師、即時獨贏賠率與近績，並反查本地 horse_id 記憶庫進行完整預測！
    """
    sess = session or create_jra_session(4)
    dt_obj = pd.to_datetime(date_str)
    iso_date = dt_obj.strftime('%Y-%m-%d')
    zh_cache = _load_zh_name_cache()
    # 建立 中文馬名 -> 10碼 horse_id 反查表
    zh_to_hid = {}
    for k, v in zh_cache.items():
        if re.match(r'^\d{10}$', str(k)):
            zh_to_hid[str(v).strip()] = str(k)

    # 常見冬季/主要越洋轉播 G1 場地預設（當 GraphQL 未回傳途程細節時對應真實條件）
    known_g1_by_md = {
        '12-06': ('冠軍盃 (G1) · 馬會越洋轉播備援', '中京', 'ダ', 1800, '左', 'G1'),
        '12-13': ('阪神兩歲牝馬錦標 (G1) · 馬會越洋轉播備援', '阪神', '芝', 1600, '右', 'G1'),
        '12-20': ('朝日盃未來錦標 (G1) · 馬會越洋轉播備援', '阪神', '芝', 1600, '右', 'G1'),
        '12-27': ('有馬紀念 (G1) · 馬會越洋轉播備援', '中山', '芝', 2500, '右', 'G1'),
    }
    md_key = dt_obj.strftime('%m-%d')

    found = []
    for v_code in ('S1', 'S2', 'S3'):
        try:
            resp = sess.post(
                "https://info.cld.hkjc.com/graphql/base/",
                json={
                    "operationName": "racing",
                    "variables": {"date": iso_date, "venueCode": v_code},
                    "query": HKJC_RACING_GQL_QUERY,
                },
                headers={
                    **HEADERS,
                    "Content-Type": "application/json",
                    "Origin": "https://bet.hkjc.com",
                    "Referer": "https://bet.hkjc.com/",
                },
                timeout=8,
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            for mtg in ((data.get("data") or {}).get("raceMeetings") or []):
                for rc in (mtg.get("races") or []):
                    hk_runners = rc.get("runners") or []
                    if len(hk_runners) < 4:
                        continue
                    jpn_cnt = sum(1 for x in hk_runners if "(JPN)" in str(x.get("name_en", "")).upper())
                    if jpn_cnt < max(4, len(hk_runners) // 2):
                        continue

                    r_no = int(rc.get("no") or 1)
                    n_total = len(hk_runners)
                    runners = []
                    for idx_h, hr in enumerate(hk_runners):
                        st = str(hr.get("status", "")).upper()
                        if "SCR" in st or "WITHDRAWN" in st:
                            continue
                        h_no = int(hr.get("no") or (idx_h + 1))
                        # 依 JRA 8枠規則推算枠番
                        waku = min(8, max(1, int(np.ceil(h_no * 8.0 / max(n_total, 8)))))
                        name_ch = str(hr.get("name_ch") or "").strip()
                        name_en = str(hr.get("name_en") or "").strip()
                        hid = zh_to_hid.get(name_ch, "")
                        j_ch = str((hr.get("jockey") or {}).get("name_ch") or "未知").strip()
                        t_ch = str((hr.get("trainer") or {}).get("name_ch") or "未知").strip()

                        # 磅轉公斤 (128 lb -> ~58.0 kg)
                        wt_lb = pd.to_numeric(hr.get("handicapWeight"), errors='coerce')
                        wt_kg = round(float(wt_lb) * 0.453592, 1) if not pd.isna(wt_lb) else 57.0

                        wo = None
                        try:
                            wov = float(hr.get("winOdds"))
                            if wov > 1.0:
                                wo = wov
                        except Exception:
                            pass

                        runners.append({
                            'waku': waku,
                            'horse_no': h_no,
                            'horse_id': hid,
                            'horse_name_jp': name_ch or name_en,
                            'horse_name_zh': name_ch,
                            'sex': '牡',
                            'age': 4,
                            'weight': wt_kg,
                            'jockey_raw': j_ch,
                            'jockey_zh': normalize_jockey_name(j_ch),
                            'trainer': t_ch,
                            'live_odds': wo,
                            'past5': [],
                            'hkjc_form6': str(hr.get("last6run") or ""),
                            'intl_rating': hr.get("internationalRating"),
                            'bw_delta': 0.0,
                        })

                    if len(runners) >= 4:
                        matched_cache_cnt = sum(1 for rr in runners if rr['horse_id'])
                        intl_cnt = sum(1 for rr in runners if rr.get('intl_rating'))
                        if md_key in known_g1_by_md and (matched_cache_cnt >= 6 or intl_cnt >= 4 or len(mtg.get("races") or []) == 1):
                            title_zh, venue, surf, dist, direction, grade = known_g1_by_md[md_key]
                        else:
                            title_zh = f"日本越洋轉播賽 {v_code} 第 {r_no} 場（馬會備援）"
                            venue = known_g1_by_md[md_key][1] if md_key in known_g1_by_md else '中京'
                            surf, dist, direction, grade = '芝', 1800, ('左' if venue in LEFT_TURN_VENUES else '右'), 'OP'
                        meta = {
                            'race_id': f"HKJC_{v_code}_{r_no}",
                            'date_dt': dt_obj,
                            'race_name_jp': title_zh,
                            'race_name_zh': title_zh,
                            'venue': venue,
                            'surface': surf,
                            'distance': dist,
                            'direction': direction,
                            'going': '',
                            'grade': grade,
                            'source': 'hkjc_simulcast_fallback',
                        }
                        found.append((meta, runners))
        except Exception:
            continue
    return found


_JP_NAME_TO_HID_CACHE = None


def _get_jp_name_to_hid_map():
    global _JP_NAME_TO_HID_CACHE
    if _JP_NAME_TO_HID_CACHE is not None:
        return _JP_NAME_TO_HID_CACHE
    mp = {}
    if os.path.exists(JRA_DB_PATH):
        try:
            df_h = pd.read_csv(JRA_DB_PATH, usecols=['馬名', 'horse_id'], dtype=str, low_memory=False).dropna()
            for nm, hid in zip(df_h['馬名'], df_h['horse_id']):
                mp[str(nm).strip()] = str(hid).strip()
        except Exception:
            pass
    zh_c = _load_zh_name_cache()
    zh_to_hid = {v: k for k, v in zh_c.items() if re.match(r'^\d{10}$', str(k))}
    for k, v in zh_c.items():
        if not re.match(r'^\d{10}$', str(k)) and v in zh_to_hid:
            mp[str(k).strip()] = zh_to_hid[v]
    _JP_NAME_TO_HID_CACHE = mp
    return mp


def discover_yahoo_keiba_races_by_date(date_str, session=None):
    """
    【第二備援源：Yahoo スポーツナビ競馬】
    支援全年所有 G1 / G2 / G3 / 11R 主賽（不限於馬會轉播日），當 netkeiba 限流時無縫接手！
    回傳 12 碼標準 race_id 清單（例如 ['202607040211']）。
    """
    sess = session or create_jra_session(4)
    dt = pd.to_datetime(date_str)
    url = f"https://sports.yahoo.co.jp/keiba/schedule/monthly?year={dt.year}&month={dt.month}"
    try:
        r = sess.get(url, timeout=8)
        if r.status_code != 200:
            return []
    except Exception:
        return []

    soup = BeautifulSoup(r.text, 'lxml')
    graded_rids = []
    main11_rids = []
    cur_day = None
    yr_prefix = str(dt.year)[:2]

    for tr in soup.find_all('tr'):
        for td in tr.find_all(['td', 'th']):
            dm = re.match(r'^(\d{1,2})日[（(]', re.sub(r'\s+', '', td.get_text()))
            if dm:
                cur_day = int(dm.group(1))
                break
        if cur_day != dt.day:
            continue

        for a in tr.find_all('a', href=True):
            href = a['href']
            m_idx = re.search(r'/keiba/race/(?:index|denma|result)/(\d{10})', href)
            if m_idx:
                rid12 = yr_prefix + m_idx.group(1)
                if rid12 not in graded_rids:
                    graded_rids.append(rid12)
            m_lst = re.search(r'/keiba/race/list/(\d{8})', href)
            if m_lst:
                rid12_11 = yr_prefix + m_lst.group(1) + "11"
                if rid12_11 not in main11_rids:
                    main11_rids.append(rid12_11)

    return graded_rids if graded_rids else main11_rids


def fetch_jra_denma_from_yahoo(race_id_12, session=None):
    """
    從 Yahoo スポーツナビ競馬抓取完整出馬表 (denma)：
    包含枠番、馬番、日文馬名、10碼 horse_id、騎師、斤量、即時馬體重增減、即時 JRA 獨贏賠率與馬場狀態！
    若該場已完賽，同步嘗試擷取官方前四名賽果！
    """
    sess = session or create_jra_session(4)
    s_rid = str(race_id_12).strip()
    rid10 = s_rid[2:] if len(s_rid) == 12 else s_rid
    if len(rid10) != 10:
        return None, []

    cache_dir = os.path.join(BASE_DIR, "jra_html_cache")
    cache_file = os.path.join(cache_dir, f"yahoo_denma_{rid10}.html")
    html_txt = None
    now_ts = datetime.now().timestamp()
    if os.path.exists(cache_file):
        try:
            age_sec = now_ts - os.path.getmtime(cache_file)
            if age_sec < 600:  # 10 分鐘快取；若尚為「馬場：-」則縮短為 90 秒
                with open(cache_file, "r", encoding="utf-8") as f:
                    cand = f.read()
                if re.search(r'馬場[：:]\s*(不良|稍重|重|良)', cand) or age_sec < 90:
                    html_txt = cand
        except Exception:
            html_txt = None

    if html_txt is None:
        url = f"https://sports.yahoo.co.jp/keiba/race/denma/{rid10}/"
        try:
            r = sess.get(url, timeout=9)
            if r.status_code == 200 and len(r.text) > 1000:
                html_txt = r.text
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    with open(cache_file, "w", encoding="utf-8") as f:
                        f.write(html_txt)
                except Exception:
                    pass
        except Exception:
            pass

    if not html_txt:
        return None, []

    soup = BeautifulSoup(html_txt, 'lxml')
    full_head = " ".join(re.sub(r'\s+', ' ', e.get_text()).strip() for e in soup.select('[class*="Race"], h1, h2, title'))

    dt_m = re.search(r'(\d{4})年(\d{1,2})月(\d{1,2})日', full_head)
    date_dt = pd.Timestamp(f"{int(dt_m.group(1)):04d}-{int(dt_m.group(2)):02d}-{int(dt_m.group(3)):02d}") if dt_m else pd.Timestamp.now().normalize()

    # 解析賽事名稱
    tit_m = re.search(r'競馬\s*-\s*\d{4}年(.+?)\s*出馬表', full_head)
    race_name_jp = tit_m.group(1).strip() if tit_m else f"Race {s_rid}"

    grade = 'OP'
    if re.search(r'(?:\bGI\b|\bG1\b)', full_head) or any(k in race_name_jp and '(G1)' in v for k, v in JRA_RACE_ZH.items()):
        grade = 'G1'
    elif re.search(r'(?:\bGII\b|\bG2\b)', full_head):
        grade = 'G2'
    elif re.search(r'(?:\bGIII\b|\bG3\b)', full_head):
        grade = 'G3'

    surface = 'ダ' if 'ダート' in full_head else '芝'
    dist_m = re.search(r'(\d{4})m', full_head)
    distance = int(dist_m.group(1)) if dist_m else 2000
    venue = JRA_VENUE_MAP.get(rid10[2:4], '東京')
    direction = '左' if ('左' in full_head or venue in LEFT_TURN_VENUES) else '右'
    going_m = re.search(r'馬場[：:]\s*(不良|稍重|重|良)', full_head)
    going = going_m.group(1) if going_m else ''

    jp_hid_map = _get_jp_name_to_hid_map()
    runners = []
    for tr in soup.select('table tr'):
        tds = tr.find_all('td')
        if len(tds) < 6:
            continue
        cells = [re.sub(r'\s+', ' ', c.get_text()).strip() for c in tds]
        if not (cells[0].isdigit() and cells[1].isdigit()):
            continue
        waku = int(cells[0])
        h_no = int(cells[1])

        # 馬名 + 性齢: 'パイロマンサー 牡3/黒鹿毛'
        c2 = cells[2]
        if '取消' in c2 or '除外' in " ".join(cells):
            continue
        hm = re.match(r'^(\S+)\s+(牡|牝|せん|セ)(\d+)', c2)
        if hm:
            h_name_jp = hm.group(1).strip()
            sex = 'セ' if hm.group(2) in ('せん', 'セ') else hm.group(2)
            age = int(hm.group(3))
        else:
            h_name_jp = c2.split()[0] if c2 else f"Horse_{h_no}"
            sex, age = '牡', 4

        hid = ""
        for a in tr.find_all('a', href=True):
            m_h = re.search(r'/directory/horse/(\d{10})', a['href'])
            if m_h:
                hid = m_h.group(1)
                break
        if not hid:
            hid = jp_hid_map.get(h_name_jp, "")

        # 騎手 + 斤量: 'C.ルメール57.0' 或 '斎藤 新58.0'
        c3 = cells[3]
        jm = re.match(r'^(.+?)(\d{2}(?:\.\d)?)$', c3)
        if jm:
            j_raw = re.sub(r'^[A-ZＡ-Ｚ]\.', '', jm.group(1)).replace(' ', '').strip()
            wt = float(jm.group(2))
        else:
            j_raw = c3.replace(' ', '')
            wt = 57.0

        t_clean = re.sub(r'\(.*?\)', '', cells[4]).replace(' ', '').strip() if len(cells) > 4 else '未知'

        bw_delta = 0.0
        if len(cells) > 6:
            bwm = re.search(r'\(([+-]?\d+)\)', cells[6])
            if bwm:
                bw_delta = float(np.clip(float(bwm.group(1)) / 10.0, -1.5, 1.5))

        live_odds = None
        if len(cells) > 7:
            om = re.search(r'\((\d+(?:\.\d+)?)\)', cells[7])
            if om:
                try:
                    ov = float(om.group(1))
                    if ov > 1.0:
                        live_odds = ov
                except Exception:
                    pass

        runners.append({
            'waku': waku,
            'horse_no': h_no,
            'horse_id': hid,
            'horse_name_jp': h_name_jp,
            'horse_name_zh': None,
            'sex': sex,
            'age': age,
            'weight': wt,
            'jockey_raw': j_raw,
            'jockey_zh': normalize_jockey_name(j_raw),
            'trainer': t_clean,
            'live_odds': live_odds,
            'past5': [],
            'bw_delta': bw_delta,
        })

    if len(runners) < 4:
        return None, []

    # 若比賽日期 <= 今日，順便檢查 Yahoo 是否已開出賽果 (result/{rid10}/)
    live_res_top4 = []
    if date_dt <= pd.Timestamp.now().normalize():
        try:
            rr = sess.get(f"https://sports.yahoo.co.jp/keiba/race/result/{rid10}/", timeout=6)
            if rr.status_code == 200 and '着順' in rr.text:
                rsoup = BeautifulSoup(rr.text, 'lxml')
                for rtr in rsoup.select('table tr'):
                    rtds = [re.sub(r'\s+', ' ', x.get_text()).strip() for x in rtr.find_all('td')]
                    if len(rtds) >= 4 and rtds[0].isdigit() and rtds[2].isdigit():
                        pos_i = int(rtds[0])
                        if 1 <= pos_i <= 4:
                            live_res_top4.append({
                                'pos': pos_i,
                                'horse_no': int(rtds[2]),
                                'name_jp': rtds[3].split()[0] if rtds[3] else '',
                            })
                live_res_top4.sort(key=lambda x: x['pos'])
        except Exception:
            pass

    meta = {
        'race_id': f"20{rid10}" if len(s_rid) != 12 else s_rid,
        'date_dt': date_dt,
        'race_name_jp': race_name_jp,
        'race_name_zh': translate_race_name_zh(race_name_jp),
        'venue': venue,
        'surface': surface,
        'distance': distance,
        'direction': direction,
        'going': going,
        'grade': grade,
        'source': 'yahoo_keiba',
        'live_result': live_res_top4,
    }
    return meta, runners


def predict_jra_probabilities(model_bundle, X_race):
    feat_cols = model_bundle.get('feature_cols', JRA_FEATURE_COLS)
    X_df = X_race[feat_cols]
    ranker = model_bundle['ranker']
    lgbm_ranker = model_bundle.get('lgbm_ranker')
    cls = model_bundle.get('classifier')
    w_r = float(model_bundle.get('w_rank', 0.45))
    w_l = float(model_bundle.get('w_lgbm', 0.25 if lgbm_ranker is not None else 0.0))
    w_c = float(model_bundle.get('w_cls', max(0.0, 1.0 - w_r - w_l)))
    temp = float(model_bundle.get('temperature', 1.2))
    place_gamma = float(model_bundle.get('place_gamma', 0.81))

    rs = ranker.predict(X_df).astype(float)
    r_std = float(np.std(rs))
    rn = (rs - float(np.mean(rs))) / (r_std if r_std > 1e-6 else 1.0)

    comb = w_r * rn
    w_sum = w_r

    if lgbm_ranker is not None and w_l > 0:
        ls = lgbm_ranker.predict(X_df).astype(float)
        l_std = float(np.std(ls))
        ln = (ls - float(np.mean(ls))) / (l_std if l_std > 1e-6 else 1.0)
        comb = comb + w_l * ln
        w_sum += w_l

    if cls is not None and w_c > 0:
        cp = np.clip(cls.predict_proba(X_df)[:, 1].astype(float), 1e-5, 1.0 - 1e-5)
        cl = np.log(cp / (1.0 - cp))
        c_std = float(np.std(cl))
        cn = (cl - float(np.mean(cl))) / (c_std if c_std > 1e-6 else 1.0)
        comb = comb + w_c * cn
        w_sum += w_c

    comb = comb / max(w_sum, 1e-6)
    scaled = (comb - np.max(comb)) / max(temp, 0.2)
    ex = np.exp(scaled)
    win_probs = ex / np.sum(ex)
    place_probs = discounted_harville_place_probs(win_probs, gamma=place_gamma)

    return win_probs, place_probs, comb


def apply_jra_soft_going_adjustment(win_probs, runners, race_meta, snapshot, shap_list=None, place_gamma=0.81):
    """
    【日本道惡 / 黏軟地適應力貝葉斯修正】
    當 JRA 官方馬場狀態為『稍重 / 重 / 不良』時，結合每匹馬在重賞資料庫與近5仗之
    非良馬場實績 (SOFT runs/top3)，以及海外遠征歐系草地馬對軟地適應先驗，
    對勝率進行嚴格因果的對數幾率微調，並同步寫入 TreeSHAP 解釋！
    """
    raw_going = str((race_meta or {}).get('going') or '').strip()
    sev_map = {'稍重': 0.55, '重': 0.85, '不良': 1.00}
    sev = sev_map.get(raw_going, 0.0)
    if sev <= 0.0 or not runners or len(win_probs) != len(runners):
        return win_probs, discounted_harville_place_probs(win_probs, gamma=place_gamma)

    horses_mem = (snapshot or {}).get('horses') or {}
    log_p = np.log(np.clip(np.asarray(win_probs, dtype=float), 1e-6, 1.0))
    deltas = np.zeros(len(runners), dtype=float)

    for idx, r in enumerate(runners):
        hid = str(r.get('horse_id') or '')
        mem = horses_mem.get(hid) or {}
        gs = mem.get('going_stats') or {}
        m_sr, m_s3 = gs.get('SOFT', (0.0, 0.0))

        p5 = r.get('past5') or []
        p_sr = sum(1.0 for k in p5 if k.get('going') == 'SOFT')
        p_s3 = sum(1.0 for k in p5 if k.get('going') == 'SOFT' and int(k.get('rank', 99)) <= 3)

        soft_runs = max(float(m_sr), float(p_sr))
        soft_top3 = max(float(m_s3), float(p_s3))

        is_overseas = bool(len(hid) >= 6 and hid[4:6] == '19')
        delta = 0.0
        reason_lbl = None

        if soft_runs >= 1.0:
            # 貝葉斯平滑道惡入位率 vs 基準 0.285
            soft_rate = (soft_top3 + 1.0) / (soft_runs + 3.5)
            raw_edge = (soft_rate - 0.285) * 1.45 * sev
            delta = float(np.clip(raw_edge, -0.32 * sev, 0.36 * sev))
            if delta >= 0.04:
                reason_lbl = f'道惡/黏地適性({int(soft_top3)}/{int(soft_runs)}入位)'
            elif delta <= -0.04:
                reason_lbl = f'道惡/黏地往績偏弱({int(soft_top3)}/{int(soft_runs)})'
        elif is_overseas:
            # 歐洲/海外遠征馬慣跑變化地，於日本稍重/重馬場略佔優勢
            delta = float(0.12 * sev)
            reason_lbl = '海外遠征變化地適應'

        deltas[idx] = delta
        if shap_list is not None and idx < len(shap_list) and reason_lbl and abs(delta) >= 0.04:
            item = {'feature': reason_lbl, 'impact': round(float(delta), 3), 'raw': round(float(soft_top3 / max(soft_runs, 1.0)), 2)}
            if delta > 0:
                shap_list[idx]['pros'] = sorted(shap_list[idx]['pros'] + [item], key=lambda x: x['impact'], reverse=True)[:4]
            else:
                shap_list[idx]['cons'] = sorted(shap_list[idx]['cons'] + [item], key=lambda x: x['impact'])[:4]

    if float(np.max(np.abs(deltas))) < 1e-4:
        return win_probs, discounted_harville_place_probs(win_probs, gamma=place_gamma)

    adj_log = log_p + deltas
    adj_log = adj_log - np.max(adj_log)
    ex = np.exp(adj_log)
    new_win = ex / np.sum(ex)
    new_pla = discounted_harville_place_probs(new_win, gamma=place_gamma)
    return new_win, new_pla


def load_jra_bundle():
    if not os.path.exists(JRA_BUNDLE_PATH):
        raise FileNotFoundError("找不到日本 JRA 模型檔 jra_ai_bundle.pkl，請先執行訓練！")
    with open(JRA_BUNDLE_PATH, "rb") as f:
        return pickle.load(f)


def load_or_build_jra_snapshot(force_rebuild=False):
    if not force_rebuild and os.path.exists(JRA_SNAPSHOT_PATH) and os.path.exists(JRA_DB_PATH):
        if os.path.getmtime(JRA_SNAPSHOT_PATH) >= os.path.getmtime(JRA_DB_PATH):
            try:
                with open(JRA_SNAPSHOT_PATH, "rb") as f:
                    snap = pickle.load(f)
                sample_h = next(iter((snap.get('horses') or {}).values()), None)
                if sample_h is None or 'going_stats' in sample_h:
                    return snap
            except Exception:
                pass
    raw_df = pd.read_csv(JRA_DB_PATH, dtype={'race_id': str, 'horse_id': str}, low_memory=False)
    snap = build_jra_snapshot(raw_df, cutoff_date=None)
    with open(JRA_SNAPSHOT_PATH, "wb") as f:
        pickle.dump(snap, f)
    return snap
