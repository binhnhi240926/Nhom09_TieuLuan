from __future__ import annotations

import json
import math
import os
import re
import requests
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import hashlib
# Cấu hình chung
RANDOM_STATE = 42
DATA_RAW = "data/raw/"
DATA_PROCESSED = "data/processed/"
COHORT_YEAR = 2024              # Giới hạn dữ liệu chỉ gồm những videos có lần trending đầu tiên trong năm này
RETAINED_QUANTILE = 2 / 3       # Video thuộc khoảng top 1/3 tức là video giữ được sức hút
DAYS_PER_MONTH = 30.44          # Có tháng 30 có tháng 31 ngày
API_BATCH_SIZE = 50             # YouTube API chỉ gửi được tối đa 50 video_id mỗi lần gọi
API_ENDPOINT = "https://www.googleapis.com/youtube/v3/videos"

# Từ khóa để nhận diện loại nội dung trong tiêu đề video
TITLE_KEYWORDS = {
    "official": r"\bofficial\b",
    "trailer": r"\btrailer\b|\bteaser\b",
    "music_video": r"\bmusic video\b|\blyrics?\b|\baudio\b|\bmv\b",
    "review": r"\breview\b|\bunboxing\b",
    "how_to": r"\bhow to\b|\btutorial\b|\bguide\b",
    "versus": r"\bvs\.?\b|\bversus\b",
    "highlights": r"\bhighlights?\b|\brecap\b",
    "live": r"\blive\b|\bstreaming?\b",
    "reaction": r"\breacts?\b|\breaction\b",
    "challenge": r"\bchallenge\b",
    "news": r"\bbreaking\b|\bnews\b|\bupdate\b",
}

# Các mẫu nhận diện thông tin cần ẩn danh hoặc định dạng thời lượng
_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_DURATION_RE = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")


class QuotaExceededError(Exception):
    """
    Lỗi dùng hết quota YouTube Data API trong ngày
    """
    pass

# NGUYỄN CÁT MINH - THU THẬP DỮ LIỆU (Notebook 01)
def aggregate_trending_panel(
    panel,
    id_col="video_id",
    date_col="trending_date",
    views_col="view_count",
    likes_col="likes",
    comments_col="comment_count",
):
    """
    Gộp lịch sử nhiều ngày xuất hiện trên bảng Trending của từng video thành 1 dòng duy nhất.
    Tác giả: Nguyễn Cát Minh
    Tham số:
        df (pd.DataFrame): Bảng dữ liệu đã chuẩn hóa cột trending_date sang datetime.
    Trả về:
        pd.DataFrame: Bảng tóm tắt mỗi video_id gồm ngày đầu, ngày cuối, tổng số ngày trending
                      và lượt xem tại ngày đầu/ngày cuối.
    """
    # Gộp từ nhiều ngày trending thành 1 dòng duy nhất cho mỗi video
    df = panel.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    df = df.dropna(subset=[id_col, date_col])

    # Sắp xếp theo video và ngày tăng dần, giữ bản ghi cuối cùng nếu trùng ngày
    df = df.sort_values([id_col, date_col])
    df = df.drop_duplicates(subset=[id_col, date_col], keep="last")

    # Lấy thông tin ở ngày đầu tiên video lên trending
    first = df.drop_duplicates(subset=[id_col], keep="first").copy()
    first = first.rename(columns={
        date_col: "first_trending_date",
        views_col: "views_first_trending",
        likes_col: "likes_first_trending",
        comments_col: "comments_first_trending",
    })

    # Lấy ngày và lượt xem ở ngày cuối cùng video còn trên trending
    last = df.drop_duplicates(subset=[id_col], keep="last")[[id_col, date_col, views_col]].copy()
    last = last.rename(columns={
        date_col: "last_trending_date",
        views_col: "views_last_trending",
    })

    # Đếm tổng số ngày video xuất hiện trên bảng trending
    days = df.groupby(id_col)[date_col].nunique().reset_index()
    days = days.rename(columns={date_col: "days_on_trending"})

    # Ghép 3 bảng lại theo khóa video_id
    ket_qua = pd.merge(first, last, on=id_col, how="left")
    ket_qua = pd.merge(ket_qua, days, on=id_col, how="left")
    return ket_qua.reset_index(drop=True)

def get_api_key(env_var="YOUTUBE_API_KEY"):
    """
    Đọc key API từ file .env.
    Tác giả: Nguyễn Cát Minh
    Tham số:
        env_var (str): Tên biến môi trường chứa key API.
    Trả về:
        str hoặc None: Chuỗi khóa API nếu tồn tại, ngược lại trả về None.
    """
    # Lấy API từ file .env
    key = os.getenv(env_var)
    if not key:
        raise ValueError(f"Không tìm thấy {env_var}, kiểm tra lại tệp .env.")
    return key


def save_raw(df, filepath):
    # Lưu DataFrame thành CSV
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False, encoding="utf-8")
    print(f"Đã lưu thành công: {filepath} ({len(df):,} dòng × {df.shape[1]} cột)")


def fetch_videos_batch(batch_ids, api_key, max_retries=3, retry_wait=2.0):
    # Call YouTube Data API v3 cho 1 lần tối đa 50 video_id"""
    url = "https://www.googleapis.com/youtube/v3/videos"
    params = {
        "part": "snippet,contentDetails,statistics,status,topicDetails",
        "id": ",".join(batch_ids),
        "key": api_key,
    }
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 200:
                return resp.json().get("items", [])
            if resp.status_code in (429, 500, 502, 503):
                time.sleep(retry_wait * (attempt + 1))
                continue
            resp.raise_for_status()
        except requests.RequestException as err:
            if attempt == max_retries - 1:
                print(f"Lỗi khi gọi API cho lô bắt đầu từ {batch_ids[0]}: {err}")
                return []
            time.sleep(retry_wait)
    return []


def collect_videos(video_ids, api_key, batch_size=50, sleep_sec=0.2):
    # Thu thập dữ liệu danh sách video_id từ YouTube API theo từng batch
    all_items = []
    total = len(video_ids)
    for start in range(0, total, batch_size):
        batch = video_ids[start : start + batch_size]
        items = fetch_videos_batch(batch, api_key)
        all_items.extend(items)
        if (start // batch_size + 1) % 20 == 0 or start + batch_size >= total:
            print(f"Đã xử lý {min(start + batch_size, total):,}/{total:,} video...")
        time.sleep(sleep_sec)
    return all_items


def api_items_to_frame(items):
    # Chuyển danh sách JSON item từ YouTube API thành DataFrame
    rows = []
    for item in items:
        snippet = item.get("snippet", {})
        content = item.get("contentDetails", {})
        stats = item.get("statistics", {})
        status = item.get("status", {})
        topic = item.get("topicDetails", {})

        rows.append(
            {
                "video_id": item.get("id"),
                "views_now": int(stats["viewCount"]) if "viewCount" in stats else np.nan,
                "likes_now": int(stats["likeCount"]) if "likeCount" in stats else np.nan,
                "comments_now": int(stats["commentCount"]) if "commentCount" in stats else np.nan,
                "duration": content.get("duration"),
                "definition": content.get("definition"),
                "caption": content.get("caption"),
                "licensed_content": status.get("licensedContent"),
                "made_for_kids": status.get("madeForKids"),
                "audio_language": snippet.get("defaultAudioLanguage"),
                "topic_categories": "|".join(topic.get("topicCategories", [])),
            }
        )
    return pd.DataFrame(rows)



# Tên category của YouTube-dùng để đổi categoryId thành tên dễ đọc
#Mạc Thị Bình Nhi
CATEGORY_NAMES = {
    1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 15: "Pets & Animals",
    17: "Sports", 19: "Travel & Events", 20: "Gaming", 22: "People & Blogs",
    23: "Comedy", 24: "Entertainment", 25: "News & Politics", 26: "Howto & Style",
    27: "Education", 28: "Science & Technology",
}

# Quy tắc gom topic_categories (URL Wikipedia) về nhóm lớn, nhóm đứng trước được ưu tiên
TOPIC_RULES = [
    ("music", ["music"]),
    ("gaming", ["game"]),
    ("sport", ["sport"]),
    ("film_tv", ["film", "television"]),
    ("entertainment", ["entertainment"]),
    ("lifestyle", ["lifestyle"]),
]


# ĐÁNH GIÁ CHẤT LƯỢNG VÀ LÀM SẠCH
def log_step(nhat_ky, thao_tac, ly_do, truoc, sau):
    '''
    Ghi một bước vào nhật ký làm sạch và in ra số dòng trước/sau của bước đó.

    Tham số:
        nhat_ky: danh sách chứa các bước đã ghi (hàm thêm trực tiếp vào danh sách này).
        thao_tac: mô tả việc đã làm.
        ly_do: lý do làm.
        truoc: số dòng trước khi làm.
        sau: số dòng sau khi làm.
    '''
    nhat_ky.append({
        "Bước": len(nhat_ky) + 1,
        "Thao tác": thao_tac,
        "Lý do": ly_do,
        "Số dòng trước": int(truoc),
        "Số dòng sau": int(sau),
    })
    print(f"[Bước {len(nhat_ky)}] {thao_tac}: {truoc:,} -> {sau:,} dòng (thay đổi {sau - truoc:+,})")


def quality_report(df):
    '''
    Lập bảng đánh giá chất lượng dữ liệu thô theo từng cột.
    Tham số:
        df (DataFrame): bảng dữ liệu cần kiểm tra.

    Trả về:
        DataFrame: mỗi dòng là một cột của df, gồm kiểu dữ liệu, số ô thiếu,
        tỷ lệ thiếu (%) và số giá trị duy nhất.
    '''
    return pd.DataFrame({
        "kieu_du_lieu": df.dtypes.astype(str),
        "so_thieu": df.isna().sum(),
        "ty_le_thieu_%": (df.isna().mean() * 100).round(2),
        "so_gia_tri_duy_nhat": df.nunique(),
    })


def count_outliers_iqr(df, cols, k=1.5):
    '''
    Đếm số giá trị ngoại lai của các cột số theo quy tắc IQR.
    Một giá trị là ngoại lai nếu nhỏ hơn Q1 - k*IQR hoặc lớn hơn Q3 + k*IQR.
    Tham số:
        df (DataFrame): bảng dữ liệu.
        cols (list): danh sách tên cột số cần kiểm tra.
        k (float): hệ số IQR, mặc định 1.5.
    Trả về:
        DataFrame: gồm Q1, Q3, ngưỡng dưới, ngưỡng trên, số và tỷ lệ ngoại lai của từng cột.
    '''
    rows = []
    for c in cols:
        x = df[c].dropna()
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        thap, cao = q1 - k * iqr, q3 + k * iqr
        so_ngoai_lai = int(((x < thap) | (x > cao)).sum())
        rows.append({
            "cot": c, "Q1": q1, "Q3": q3,
            "nguong_duoi": thap, "nguong_tren": cao,
            "so_ngoai_lai": so_ngoai_lai,
            "ty_le_%": round(so_ngoai_lai / max(len(x), 1) * 100, 2),
        })
    return pd.DataFrame(rows).set_index("cot")


def flag_invalid_rows(df):
    '''
    Đánh dấu các dòng có dữ liệu sai về logic (nguồn Kaggle, đã gộp theo video).
    Một dòng bị coi là sai nếu thỏa ít nhất một điều kiện:
        - lượt xem ở lần trending đầu tiên bằng 0;
        - số like lớn hơn số lượt xem (like đã được đặt NaN nếu bị ẩn nên không tính nhầm)
        - lượt xem ngày cuối trending nhỏ hơn lượt xem ngày đầu.
    Tham số:
        df (DataFrame): cần có views_first_trending, likes_first_trending, views_last_trending.
    Trả về:
        Series bool: True tại các dòng sai.
    '''
    views_dau_bang_0 = df["views_first_trending"] == 0
    like_hon_view = df["likes_first_trending"] > df["views_first_trending"]
    view_cuoi_nho_hon_dau = df["views_last_trending"] < df["views_first_trending"]
    return (views_dau_bang_0 | like_hon_view | view_cuoi_nho_hon_dau).fillna(False)


def anonymize_column(series, salt=""):
    '''
    Đổi cột định danh (ví dụ channelId) thành mã ngẫu nhiên để không biết là kênh nào.

    Tham số:
        series: cột cần ẩn danh.
        salt: chuỗi nối thêm vào trước khi mã hóa (để người khác khó đoán lại).

    Trả về:
        Series gồm các mã 12 ký tự. Ô thiếu thì giữ nguyên.
    '''
    def _hash(v):
        if pd.isna(v):
            return np.nan
        return hashlib.sha256((salt + str(v)).encode("utf-8")).hexdigest()[:12]

    return series.apply(_hash)


def merge_two_sources(trai, phai, key="video_id"):
    '''
    Ghép hai bảng theo khóa (left join) và kiểm tra tính hợp lệ của phép ghép.

    Dùng validate="one_to_one" để báo lỗi nếu khóa bị trùng ở một trong hai bảng.
    Thêm cột in_api (True nếu dòng có dữ liệu ở bảng phải) để theo dõi video bị mất.

    Tham số:
        trai (DataFrame): bảng chính (cohort Kaggle).
        phai (DataFrame): bảng ghép thêm (dữ liệu API).
        key (str): tên cột khóa chung.

    Trả về:
        DataFrame: bảng sau khi ghép, giữ toàn bộ dòng của bảng trái.
    '''
    ket_qua = pd.merge(trai, phai, on=key, how="left", validate="one_to_one", indicator=True)
    ket_qua["in_api"] = ket_qua["_merge"] == "both"
    ket_qua = ket_qua.drop(columns="_merge")
    print(f"Bảng trái: {len(trai):,} dòng | bảng phải: {len(phai):,} dòng")
    print(f"Ghép được: {ket_qua['in_api'].sum():,} | không có ở bảng phải: {(~ket_qua['in_api']).sum():,}")
    return ket_qua

# TẠO BIẾN MỚI
def parse_iso8601_duration(s):
    '''
    Đổi thời lượng dạng ISO 8601 của YouTube (ví dụ "PT1H2M3S") thành số giây.
    Tham số:
        s (str): chuỗi thời lượng, ví dụ "PT2M26S", "PT5M", "P1DT2H".
    Trả về:
        float: số giây; NaN nếu chuỗi rỗng hoặc sai định dạng.
    '''
    if not isinstance(s, str):
        return np.nan
    m = _DURATION_RE.match(s.strip())
    if not m:
        return np.nan
    ngay, gio, phut, giay = (int(x) if x else 0 for x in m.groups())
    return float(ngay * 86400 + gio * 3600 + phut * 60 + giay)


def extract_title_features(titles):
    '''
    Trích các đặc trưng từ tiêu đề video.
    Các cột trả về: title_len (số ký tự), n_words (số từ), caps_ratio (tỷ lệ chữ
    in hoa trong các chữ cái Latin), has_question (có dấu ?), has_exclaim (có dấu !),
    has_emoji (có emoji) và các cờ kw_* theo từ điển TITLE_KEYWORDS.
    Tham số:
        titles (Series): cột tiêu đề.
    Trả về:
        DataFrame: cùng chỉ mục với titles, mỗi cột là một đặc trưng.
    '''
    t = titles.fillna("").astype(str)
    out = pd.DataFrame(index=titles.index)
    out["title_len"] = t.str.len()
    out["n_words"] = t.str.split().str.len()
    so_chu_cai = t.str.count(r"[A-Za-z]")
    so_chu_hoa = t.str.count(r"[A-Z]")
    out["caps_ratio"] = (so_chu_hoa / so_chu_cai.replace(0, np.nan)).fillna(0).round(3)
    out["has_question"] = t.str.contains(r"\?", regex=True).astype(int)
    out["has_exclaim"] = t.str.contains("!", regex=False).astype(int)
    out["has_emoji"] = t.apply(lambda s: int(bool(_EMOJI_RE.search(s))))
    for ten, mau in TITLE_KEYWORDS.items():
        out[f"kw_{ten}"] = t.str.contains(mau, case=False, regex=True).astype(int)
    return out


def extract_text_features(df, desc_col="description", tags_col="tags"):
    '''
    Trích đặc trưng từ mô tả và thẻ tag để có thể bỏ văn bản thô (nhằm bảo vệ dữ liệu).
    Các cột trả về: desc_len (độ dài mô tả), has_url_in_desc (mô tả có link),
    n_tags (số tag, các tag ngăn cách bằng dấu |).
    Tham số:
        df (DataFrame): bảng có cột mô tả và tag.
        desc_col (str): tên cột mô tả.
        tags_col (str): tên cột tag.
    Trả về:
        DataFrame: cùng chỉ mục với df.
    '''
    desc = df[desc_col].fillna("").astype(str)
    tags = df[tags_col].fillna("").astype(str)
    out = pd.DataFrame(index=df.index)
    out["desc_len"] = desc.str.len()
    out["has_url_in_desc"] = desc.apply(lambda s: int(bool(_URL_RE.search(s))))
    out["n_tags"] = tags.apply(lambda s: 0 if s.strip() in ("", "[none]") else len(s.split("|")))
    return out


def parse_topic_group(topic_str):
    '''
    Gom chuỗi topic_categories (nhiều URL Wikipedia ngăn cách bởi |) về một nhóm chủ đề.
    Duyệt theo thứ tự ưu tiên trong TOPIC_RULES (music, gaming, sport, film_tv,
    entertainment, lifestyle). Không khớp nhóm nào trả về "other"; chuỗi rỗng trả về "unknown".
    Tham số:
        topic_str (str): chuỗi các URL chủ đề.
    Trả về:
        str: tên nhóm chủ đề.
    '''
    if not isinstance(topic_str, str) or topic_str.strip() == "":
        return "unknown"
    ten_chu_de = " ".join(u.rsplit("/", 1)[-1].lower() for u in topic_str.split("|"))
    for nhom, tu_khoa in TOPIC_RULES:
        if any(k in ten_chu_de for k in tu_khoa):
            return nhom
    return "other"


def compute_trending_metrics(df, censor_days=2):
    '''
    Tạo các biến về giai đoạn trending, tương tác ban đầu và thời điểm đăng.
    Các cột tạo thêm:
        lag_to_trending_days: số ngày từ lúc đăng đến lúc lên trending lần đầu;
        trend_span_days: số ngày từ ngày đầu đến ngày cuối trên bảng trending;
        reentered_trending: 1 nếu video rời bảng rồi quay lại (span > days_on_trending);
        is_censored: 1 nếu ngày cuối trending nằm sát cuối cửa sổ dữ liệu (còn có thể đang trending);
        trend_growth: views_last_trending / views_first_trending;
        like_rate, comment_rate, engagement_rate: tính trên views_first_trending;
        publish_hour, publish_dow: giờ (UTC) và thứ trong tuần (0 = Thứ Hai) của thời điểm đăng.
    Tham số:
        df (DataFrame): bảng đã đổi kiểu ngày và đặt NaN cho like/comment bị ẩn.
        censor_days (int): số ngày cuối cửa sổ dữ liệu bị coi là có thể bị cắt cụt.
    Trả về:
        DataFrame: bản sao của df kèm các cột mới.
    '''
    d = df.copy()
    d["lag_to_trending_days"] = (d["first_trending_date"].dt.normalize() - d["publishedAt"].dt.normalize()).dt.days
    d["trend_span_days"] = (d["last_trending_date"] - d["first_trending_date"]).dt.days + 1
    d["reentered_trending"] = (d["trend_span_days"] > d["days_on_trending"]).astype(int)
    ngay_cuoi_du_lieu = d["last_trending_date"].max()
    d["is_censored"] = (d["last_trending_date"] >= ngay_cuoi_du_lieu - pd.Timedelta(days=censor_days)).astype(int)

    views_dau = d["views_first_trending"].where(d["views_first_trending"] > 0)
    d["trend_growth"] = d["views_last_trending"] / views_dau
    d["like_rate"] = d["likes_first_trending"] / views_dau
    d["comment_rate"] = d["comments_first_trending"] / views_dau
    d["engagement_rate"] = (d["likes_first_trending"] + d["comments_first_trending"]) / views_dau

    d["publish_hour"] = d["publishedAt"].dt.hour
    d["publish_dow"] = d["publishedAt"].dt.dayofweek
    return d


def compute_retention_metrics(df, crawl_date, days_per_month=DAYS_PER_MONTH):
    '''
    Tạo các biến đo khả năng duy trì sức hút sau khi video rời bảng trending.
    Các cột tạo thêm:
        days_since_last_trending: số ngày từ ngày cuối trending đến ngày thu thập API;
        retention_ratio: views_now / views_last_trending (biến mục tiêu chính);
        log_retention_ratio: logarit tự nhiên của retention_ratio (dùng cho hồi quy);
        long_tail_share: phần lượt xem đến sau khi rời trending / views_now, nằm trong [0, 1];
        post_trending_velocity: lượt xem tăng thêm mỗi tháng kể từ khi rời trending.
    Tham số:
        df (DataFrame): bảng đã ghép với dữ liệu API (có views_now).
        crawl_date (Timestamp): ngày chạy API.
        days_per_month (float): số ngày trung bình của một tháng.
    Trả về:
        DataFrame: bản sao của df kèm các cột mới.
    '''
    d = df.copy()
    d["days_since_last_trending"] = (pd.Timestamp(crawl_date) - d["last_trending_date"]).dt.days
    views_cuoi = d["views_last_trending"].where(d["views_last_trending"] > 0)
    views_nay = d["views_now"].where(d["views_now"] > 0)
    d["retention_ratio"] = d["views_now"] / views_cuoi
    d["log_retention_ratio"] = np.log(d["retention_ratio"])
    tang_them = (d["views_now"] - d["views_last_trending"]).clip(lower=0)
    d["long_tail_share"] = tang_them / views_nay
    so_thang = d["days_since_last_trending"] / days_per_month
    d["post_trending_velocity"] = tang_them / so_thang.where(so_thang > 0)
    return d
def make_retained_labels(df, col="retention_ratio", quantile=RETAINED_QUANTILE, group_col=None):
    '''
    Tạo nhãn "giữ được sức hút" (1) hoặc không (0) theo phân vị của một cột.
    Nếu group_col là None, ngưỡng tính chung cho toàn bộ video (nhãn toàn cục).
    Nếu có group_col (ví dụ category_name), ngưỡng tính riêng trong từng nhóm,
    tránh việc nhãn chỉ phản ánh sự khác biệt giữa các category.
    Tham số:
        df (DataFrame): bảng dữ liệu.
        col (str): cột dùng để xếp hạng.
        quantile (float): phân vị làm ngưỡng; mặc định 2/3 tức top 1/3 là nhóm giữ được.
        group_col (str hoặc None): cột nhóm để tính ngưỡng riêng.
    Trả về:
        Series: 1.0 / 0.0, và NaN tại các dòng không có giá trị col.
    '''
    x = df[col]
    if group_col is None:
        nguong = x.quantile(quantile)
    else:
        nguong = df.groupby(group_col)[col].transform(lambda s: s.quantile(quantile))
    return (x >= nguong).astype(float).where(x.notna())