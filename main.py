import os
import sys
import io
import re
import time
import shutil
import warnings
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup

warnings.filterwarnings('ignore')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

BASE_URL = "https://racing.hkjc.com"
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
    'Accept-Language': 'zh-TW,zh-HK;q=0.9,zh;q=0.8,en;q=0.7',
}

EXPECTED_COLS = [
    '場次', '名次', '日期', '馬場/跑道/賽道', '途程', '場地狀況', '賽事班次',
    '檔位', '評分', '練馬師', '騎師', '頭馬距離', '獨贏賠率', '實際負磅',
    '沿途走位', '完成時間', '排位體重', '配備', '賽事重播', '馬匹編號'
]


def create_session(pool_size=20):
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.4,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"]
    )
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(HEADERS)
    return session


def parse_hkjc_date_val(val):
    """安全解析 HKJC 各種日期格式: dd/mm/yy, dd/mm/yyyy, yyyy-mm-dd, yyyy/mm/dd"""
    if pd.isna(val):
        return pd.NaT
    s = str(val).strip()
    if not s or s.lower() in ('nan', 'nat', 'none', '--', '-'):
        return pd.NaT

    # 1. dd/mm/yyyy or dd/mm/yy
    m = re.match(r'^(\d{1,2})/(\d{1,2})/(\d{2,4})$', s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 70 else 1900
        try:
            return pd.Timestamp(year=y, month=mo, day=d)
        except ValueError:
            return pd.NaT

    # 2. yyyy-mm-dd or yyyy/mm/dd
    m2 = re.match(r'^(\d{4})[-/](\d{1,2})[-/](\d{1,2})', s)
    if m2:
        y, mo, d = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
        try:
            return pd.Timestamp(year=y, month=mo, day=d)
        except ValueError:
            return pd.NaT

    return pd.to_datetime(s, errors='coerce')


def parse_hkjc_date_series(series):
    return series.apply(parse_hkjc_date_val)


def extract_horse_ids_from_html(html_text):
    ids = set()
    for m in re.finditer(r'horseid=(HK_\d{4}_[A-Z0-9]+|[A-Z]\d{3})', html_text, flags=re.IGNORECASE):
        hid = m.group(1).strip()
        if hid:
            ids.add(hid)
    return ids


def parse_horse_profile_html(html_text, horse_id):
    """使用 BeautifulSoup (lxml) 高速解析馬匹往績表，完整保留雙位數與四位數年份日期"""
    if not html_text or '負磅' not in html_text or '名次' not in html_text:
        return None

    soup = BeautifulSoup(html_text, 'lxml')
    records = []

    for tbl in soup.find_all('table'):
        # 跳過外層容器 table（避免誤讀外層標題列）
        nested_perf = [nt for nt in tbl.find_all('table') if '負磅' in nt.get_text() and '名次' in nt.get_text()]
        if nested_perf:
            continue

        rows = tbl.find_all('tr')
        if len(rows) < 2:
            continue

        header_cells = [re.sub(r'\s+', '', c.get_text()) for c in rows[0].find_all(['td', 'th'])]
        if '名次' not in header_cells or '實際負磅' not in header_cells:
            continue

        col_idx = {name: idx for idx, name in enumerate(header_cells)}
        for tr in rows[1:]:
            cells = [re.sub(r'\s+', ' ', c.get_text()).strip() for c in tr.find_all(['td', 'th'])]
            if len(cells) < 8:
                continue

            rank_val = cells[col_idx['名次']] if '名次' in col_idx and col_idx['名次'] < len(cells) else ''
            weight_val = cells[col_idx['實際負磅']] if '實際負磅' in col_idx and col_idx['實際負磅'] < len(cells) else ''
            if not rank_val or '馬季' in rank_val or '沒有出賽' in rank_val or '沒有出賽' in weight_val:
                continue

            is_numeric_rank = re.match(r'^\d+$', rank_val) is not None
            is_special_code = re.search(r'WV|WX|PU|UR|FE|DISQ|DNF|TNP', rank_val.upper()) is not None
            if not (is_numeric_rank or is_special_code):
                continue

            rec = {'馬匹編號': horse_id}
            for col in EXPECTED_COLS:
                if col == '馬匹編號':
                    continue
                if col in col_idx and col_idx[col] < len(cells):
                    val = cells[col_idx[col]]
                    # 移除賽事重播圖示多餘空白
                    rec[col] = val if val != '' else None
                else:
                    rec[col] = None
            records.append(rec)

    if not records:
        return None
    return pd.DataFrame(records)


def fetch_single_horse(session, horse_id, prefer_active=False):
    """自動嘗試 horse 與 otherhorse 雙端點，確保本地現役馬、退役馬及海外國際賽馬皆可抓齊"""
    endpoints = ["horse", "otherhorse"] if prefer_active else ["otherhorse", "horse"]
    for ep in endpoints:
        url = f"{BASE_URL}/zh-hk/local/information/{ep}?horseid={horse_id}&Option=1"
        try:
            res = session.get(url, timeout=10)
            if res.status_code == 200:
                df_h = parse_horse_profile_html(res.text, horse_id)
                if df_h is not None and not df_h.empty:
                    return horse_id, df_h
        except Exception:
            continue
    return horse_id, None


def scan_recent_and_upcoming_horse_ids(session, start_date, today_dt):
    """
    掃描 start_date 至今的所有賽果日 + 未來 14 天報名表/排位表 (含國際賽外隊馬)，
    極速找出近期有出賽或即將出賽的所有馬匹 ID！
    """
    recent_ids = set()
    upcoming_ids = set()

    # 1. 掃描近期已完賽日期的賽果表
    days_to_scan = max(0, (today_dt - start_date).days)
    if days_to_scan > 120:
        # 若超過 4 個月未更新，改以掃描現役馬總表搭配最近 45 天賽果
        days_to_scan = 45

    print(f"📡 正在並行掃描最近 {days_to_scan + 1} 天馬會賽果與未來 14 天排位/國際賽報名表...")
    date_list = [today_dt - timedelta(days=d) for d in range(days_to_scan, -1, -1)]

    def probe_past_day(dt):
        d_str = dt.strftime("%Y/%m/%d")
        for venue in ("ST", "HV"):
            u1 = f"{BASE_URL}/racing/information/Chinese/Racing/LocalResults.aspx?RaceDate={d_str}&Racecourse={venue}&RaceNo=1"
            try:
                r1 = session.get(u1, timeout=5)
                if "找不到" in r1.text or "沒有賽事" in r1.text or d_str not in r1.text:
                    continue
                day_ids = extract_horse_ids_from_html(r1.text)
                for r_no in range(2, 13):
                    ur = f"{BASE_URL}/racing/information/Chinese/Racing/LocalResults.aspx?RaceDate={d_str}&Racecourse={venue}&RaceNo={r_no}"
                    rr = session.get(ur, timeout=5)
                    if "沒有賽事" in rr.text or "找不到" in rr.text:
                        break
                    day_ids |= extract_horse_ids_from_html(rr.text)
                return (d_str, venue, day_ids)
            except Exception:
                continue
        return None

    with ThreadPoolExecutor(max_workers=12) as ex:
        for res_day in ex.map(probe_past_day, date_list):
            if res_day is not None:
                d_str, venue, day_ids = res_day
                recent_ids |= day_ids
                print(f"   ✅ 發現賽日 {d_str} [{venue}]：擷取 {len(day_ids)} 匹出賽馬")

    # 2. 並行掃描未來 14 天報名表 (Entries) 與排位表 (RaceCard) — 包含 12/13 浪琴香港國際賽事外隊馬！
    def probe_future_day(ahead):
        f_dt = today_dt + timedelta(days=ahead)
        d_str = f_dt.strftime("%Y/%m/%d")
        found_ids = set()
        msg = None
        try:
            re_ent = session.get(f"{BASE_URL}/zh-hk/local/information/entries?racedate={d_str}", timeout=5)
            if re_ent.status_code == 200 and d_str.split('/')[2].lstrip('0') in re_ent.text:
                ids_ent = extract_horse_ids_from_html(re_ent.text)
                if len(ids_ent) >= 10:
                    found_ids |= ids_ent
        except Exception:
            pass

        for venue, v_cn in (("ST", "沙田"), ("HV", "跑馬地")):
            try:
                cn_dt = f"{f_dt.year}年{f_dt.month}月{f_dt.day}日"
                rc1 = session.get(f"{BASE_URL}/racing/information/Chinese/Racing/RaceCard.aspx?RaceDate={d_str}&Racecourse={venue}&RaceNo=1", timeout=5)
                if "找不到" in rc1.text or "沒有賽事" in rc1.text or cn_dt not in rc1.text:
                    continue
                idx = rc1.text.find(cn_dt)
                if v_cn not in rc1.text[max(0, idx - 50): idx + 120]:
                    continue
                card_ids = extract_horse_ids_from_html(rc1.text)
                for r_no in range(2, 13):
                    rcn = session.get(f"{BASE_URL}/racing/information/Chinese/Racing/RaceCard.aspx?RaceDate={d_str}&Racecourse={venue}&RaceNo={r_no}", timeout=5)
                    if f"第 {r_no} 場" not in rcn.text:
                        break
                    card_ids |= extract_horse_ids_from_html(rcn.text)
                if card_ids:
                    found_ids |= card_ids
                    msg = f"   🏇 發現未來排位表 {d_str} [{venue}]：擷取 {len(card_ids)} 匹參賽馬 (含國際賽/海外馬)"
                break
            except Exception:
                continue
        return found_ids, msg

    with ThreadPoolExecutor(max_workers=8) as ex:
        for f_ids, msg in ex.map(probe_future_day, range(0, 15)):
            upcoming_ids |= f_ids
            if msg:
                print(msg)

    return recent_ids, upcoming_ids


def scan_all_active_horses(session):
    """掃描馬會現役練馬師旗下所有馬匹 ID"""
    active_ids = set()
    try:
        res = session.get(f"{BASE_URL}/zh-hk/local/information/selecthorse", timeout=10)
        soup = BeautifulSoup(res.text, 'lxml')
        trainer_urls = []
        for table in soup.find_all('table'):
            if '所屬練馬師' in table.get_text():
                for link in table.find_all('a', href=True):
                    href = link['href']
                    full_url = href if href.startswith('http') else (
                        BASE_URL + href if href.startswith('/') else BASE_URL + "/racing/information/Chinese/Horse/" + href
                    )
                    if full_url not in trainer_urls:
                        trainer_urls.append(full_url)
                break

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(session.get, u, timeout=8) for u in trainer_urls]
            for f in as_completed(futs):
                try:
                    r = f.result()
                    active_ids |= extract_horse_ids_from_html(r.text)
                except Exception:
                    pass
    except Exception as e:
        print(f"   ⚠️ 掃描現役馬總表發生例外: {e}")
    return active_ids


def main():
    t0 = time.time()
    session = create_session(pool_size=24)

    print("=" * 68)
    print(" 🚀 啟動高速多執行緒資料庫修復與增量更新引擎 (支援國際賽外隊馬)")
    print("=" * 68)

    # 快速檢測網路連線，避免離線時空轉等待逾時
    try:
        probe_resp = requests.get(f"{BASE_URL}/zh-hk/local/information/selecthorse", headers=HEADERS, timeout=6)
        if probe_resp.status_code >= 500:
            raise ConnectionError(f"HKJC HTTP {probe_resp.status_code}")
    except Exception as e:
        print(f"❌ 無法連線至香港賽馬會網站 ({e})，請確認網路連線後重試。")
        sys.exit(1)

    historical_ids = set()
    if os.path.exists("all_historical_horse_ids.txt"):
        with open("all_historical_horse_ids.txt", "r", encoding="utf-8") as f:
            historical_ids = {line.strip() for line in f if line.strip()}
        print(f"1. 載入歷史馬匹清單：{len(historical_ids)} 匹")

    existing_db_path = "cleaned_horses_results.csv"
    bak_path = "cleaned_horses_results.bak.csv"
    old_df = pd.DataFrame()
    existing_ids = set()
    broken_date_ids = set()
    latest_db_date = datetime.now() - timedelta(days=45)

    load_path = bak_path if (os.path.exists(bak_path) and os.path.getsize(bak_path) > os.path.getsize(existing_db_path)) else existing_db_path
    if os.path.exists(load_path):
        print(f"2. 檢查現有資料庫 {load_path}...")
        old_df = pd.read_csv(load_path, low_memory=False)
        old_df['日期_parsed'] = parse_hkjc_date_series(old_df['日期'])

        existing_ids = set(old_df['馬匹編號'].dropna().astype(str).unique())
        valid_dates = old_df['日期_parsed'].dropna()
        if not valid_dates.empty:
            latest_db_date = valid_dates.max().to_pydatetime()

        # 找出任何含有缺失日期的馬匹 ID（修復先前 %d/%m/%y 造成的日期遺失）
        null_mask = old_df['日期_parsed'].isna()
        if null_mask.any():
            broken_date_ids = set(old_df.loc[null_mask, '馬匹編號'].dropna().astype(str).unique())
            print(f"   🛠️ 偵測到 {null_mask.sum()} 筆紀錄遺失日期（共 {len(broken_date_ids)} 匹馬），已排入自動修復佇列！")
        else:
            print("   ✅ 現有資料庫日期完整無缺漏！")
        print(f"   📅 現有資料庫最新賽日：{latest_db_date.strftime('%Y-%m-%d')}")

    today_dt = datetime.now()
    recent_raced_ids, upcoming_ids = scan_recent_and_upcoming_horse_ids(
        session, latest_db_date - timedelta(days=2), today_dt
    )

    # 若資料庫不存在，或距離上次更新超過 60 天，額外掃描一次全體現役馬
    active_ids = set()
    if old_df.empty or (today_dt - latest_db_date).days > 60:
        print("3. 正在同步全港現役練馬師旗下馬匹名單...")
        active_ids = scan_all_active_horses(session)
        print(f"   ✅ 掃描到 {len(active_ids)} 匹現役馬")

    # 決定哪些馬需要連線重抓：
    # (a) 日期缺漏需修復的馬匹
    # (b) 上次更新後有出賽紀錄的馬匹
    # (c) 未來排位/報名表上但尚未收錄於資料庫的新馬/海外國際賽馬
    # (d) 歷史清單中尚未收錄的馬匹
    missing_upcoming = upcoming_ids - (existing_ids - broken_date_ids)
    missing_historical = historical_ids - existing_ids
    to_scrape_ids = sorted(broken_date_ids | recent_raced_ids | missing_upcoming | missing_historical | active_ids)

    # 可直接沿用舊資料庫的完整馬匹
    preserve_ids = existing_ids - set(to_scrape_ids)

    print(f"\n🎯 智慧分流統計：")
    print(f"   - 修復歷史缺失日期馬匹 : {len(broken_date_ids)} 匹")
    print(f"   - 近期出賽需更新馬匹   : {len(recent_raced_ids)} 匹")
    print(f"   - 新增未來/海外參戰馬  : {len(missing_upcoming)} 匹")
    print(f"   - 合計需高速連線抓取   : {len(to_scrape_ids)} 匹")
    print(f"   - 完整保留免重抓馬匹   : {len(preserve_ids)} 匹\n")

    frames = []
    if not old_df.empty and preserve_ids:
        preserved = old_df[old_df['馬匹編號'].isin(preserve_ids)].drop(columns=['日期_parsed'], errors='ignore').copy()
        frames.append(preserved)

    if to_scrape_ids:
        print(f"🚀 啟動 16 執行緒高速抓取 ({len(to_scrape_ids)} 匹)...")
        prefer_active_set = recent_raced_ids | upcoming_ids | active_ids
        scraped_count = 0
        succeeded_ids = set()

        with ThreadPoolExecutor(max_workers=16) as executor:
            future_map = {
                executor.submit(fetch_single_horse, session, hid, hid in prefer_active_set): hid
                for hid in to_scrape_ids
            }
            total = len(to_scrape_ids)
            for fut in as_completed(future_map):
                scraped_count += 1
                hid, df_h = fut.result()
                if df_h is not None and not df_h.empty:
                    frames.append(df_h)
                    succeeded_ids.add(hid)
                if scraped_count % 100 == 0 or scraped_count == total:
                    elapsed = time.time() - t0
                    print(f"   ⏳ 進度: [{scraped_count}/{total}] 成功: {len(succeeded_ids)} (耗時 {elapsed:.1f}s)")

        # 若有極少數馬匹連線逾時，保留其舊資料避免遺失
        failed_existing = (set(to_scrape_ids) - succeeded_ids) & existing_ids
        if not old_df.empty and failed_existing:
            fallback_df = old_df[old_df['馬匹編號'].isin(failed_existing)].drop(columns=['日期_parsed'], errors='ignore').copy()
            frames.append(fallback_df)

    if not frames:
        print("❌ 未取得任何有效賽績資料，中止寫入以保護現有檔案。")
        return

    print("\n📦 正在清洗日期、去重並建立標準化資料庫...")
    final_df = pd.concat(frames, ignore_index=True)

    for col in EXPECTED_COLS:
        if col not in final_df.columns:
            final_df[col] = None

    # 統一轉換所有日期格式為 YYYY-MM-DD
    parsed_dates = parse_hkjc_date_series(final_df['日期'])
    final_df['日期'] = parsed_dates.dt.strftime('%Y-%m-%d')

    # 標準化場次字串避免 '452' 與 452 重複
    final_df['場次'] = final_df['場次'].astype(str).str.strip()
    final_df['_sort_dt'] = parsed_dates

    # 去除重複紀錄
    final_df = final_df.drop_duplicates(subset=['馬匹編號', '日期', '場次', '途程'], keep='last')
    final_df = final_df.sort_values(by=['馬匹編號', '_sort_dt', '場次']).drop(columns=['_sort_dt'])

    # 更新歷史馬匹 ID 索引檔
    all_known_ids = sorted(set(final_df['馬匹編號'].dropna().astype(str).unique()) | historical_ids)
    with open("all_historical_horse_ids.txt", "w", encoding="utf-8") as f:
        for hid in all_known_ids:
            f.write(hid + "\n")

    # 備份舊資料庫（首次修復時保留備份）
    bak_path = "cleaned_horses_results.bak.csv"
    if os.path.exists(existing_db_path) and not os.path.exists(bak_path):
        shutil.copy2(existing_db_path, bak_path)

    tmp_path = existing_db_path + ".tmp"
    final_df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    os.replace(tmp_path, existing_db_path)

    valid_dt_cnt = final_df['日期'].notna().sum()
    max_dt_str = final_df['日期'].dropna().max() if valid_dt_cnt > 0 else "N/A"
    print("=" * 68)
    print(f"✅ 資料庫更新與修復完成！總耗時：{time.time() - t0:.1f} 秒")
    print(f"📊 總賽績筆數：{len(final_df):,} 筆 | 有效日期筆數：{valid_dt_cnt:,} 筆 ({valid_dt_cnt / len(final_df) * 100:.2f}%)")
    print(f"📅 最新收錄賽果日期：{max_dt_str} | 總收錄馬匹：{final_df['馬匹編號'].nunique():,} 匹")
    print("=" * 68)


if __name__ == "__main__":
    main()
