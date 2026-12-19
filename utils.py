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

# Từ khóa nội dung trong tiêu đề video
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

# Nhận diện URL, emoji và thời gian
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_DURATION_RE = re.compile(
    r"""
    ^P
    (?:(\d+)D)?          # số ngày
    (?:T
        (?:(\d+)H)?      # số giờ
        (?:(\d+)M)?      # số phút
        (?:(\d+)S)?      # số giây
    )?
    $
    """,
    re.VERBOSE,
)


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
    """
    # Gộp từ nhiều ngày trending thành 1 dòng duy nhất cho mỗi video
    df = panel.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    df = df.dropna(subset=[id_col, date_col])

    # Sắp xếp theo video và ngày tăng dần, giữ bản ghi cuối cùng nếu trùng ngày
    df = df.sort_values([id_col, date_col])
    df = df.drop_duplicates(subset=[id_col, date_col], keep="last")

    # Lấy danh sách video rồi xử lý từng video một
    danh_sach_video = list(df[id_col].unique())
    cac_dong_ket_qua = []

    ten_cot_moi = {
        date_col: "first_trending_date",
        views_col: "views_first_trending",
        likes_col: "likes_first_trending",
        comments_col: "comments_first_trending",
    }

    # Tạo sẵn tên các cột để cả khi không có dòng nào thì kết quả vẫn có cột
    cac_cot_ket_qua = []
    for ten_cot in df.columns:
        if ten_cot in ten_cot_moi:
            cac_cot_ket_qua.append(ten_cot_moi[ten_cot])
        else:
            cac_cot_ket_qua.append(ten_cot)

    if "last_trending_date" not in cac_cot_ket_qua:
        cac_cot_ket_qua.append("last_trending_date")
    if "views_last_trending" not in cac_cot_ket_qua:
        cac_cot_ket_qua.append("views_last_trending")
    if "days_on_trending" not in cac_cot_ket_qua:
        cac_cot_ket_qua.append("days_on_trending")

    for ma_video in danh_sach_video:
        # Lọc lại bảng một lần cho mỗi video
        cac_dong_cua_video = df[df[id_col] == ma_video]
        dong_dau_tien = cac_dong_cua_video.iloc[0]
        dong_cuoi_cung = cac_dong_cua_video.iloc[-1]

        dong_ket_qua = {}
        for ten_cot in df.columns:
            if ten_cot == date_col:
                dong_ket_qua["first_trending_date"] = dong_dau_tien[ten_cot]
            elif ten_cot == views_col:
                dong_ket_qua["views_first_trending"] = dong_dau_tien[ten_cot]
            elif ten_cot == likes_col:
                dong_ket_qua["likes_first_trending"] = dong_dau_tien[ten_cot]
            elif ten_cot == comments_col:
                dong_ket_qua["comments_first_trending"] = dong_dau_tien[ten_cot]
            else:
                dong_ket_qua[ten_cot] = dong_dau_tien[ten_cot]

        dong_ket_qua["last_trending_date"] = dong_cuoi_cung[date_col]
        dong_ket_qua["views_last_trending"] = dong_cuoi_cung[views_col]
        dong_ket_qua["days_on_trending"] = cac_dong_cua_video[date_col].nunique()
        cac_dong_ket_qua.append(dong_ket_qua)

    ket_qua = pd.DataFrame(cac_dong_ket_qua, columns=cac_cot_ket_qua)
    ket_qua["first_trending_date"] = pd.to_datetime(ket_qua["first_trending_date"])
    ket_qua["last_trending_date"] = pd.to_datetime(ket_qua["last_trending_date"])
    ket_qua["days_on_trending"] = ket_qua["days_on_trending"].astype(int)
    return ket_qua.reset_index(drop=True)

def get_api_key(env_var="YOUTUBE_API_KEY"):
    """
    Đọc key API từ file .env.
    Tác giả: Nguyễn Cát Minh
    """
    key = os.getenv(env_var)
    if not key:
        raise ValueError(f"Không tìm thấy {env_var}, kiểm tra lại tệp .env.")
    return key


def save_raw(df, filepath):
    """
    Lưu DataFrame thành CSV.
    Tác giả: Nguyễn Cát Minh
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False, encoding="utf-8")
    print(f"Đã lưu thành công: {filepath} ({len(df):,} dòng × {df.shape[1]} cột)")


def fetch_videos_batch(batch_ids, api_key, max_retries=3, retry_wait=2.0):
    """
    Call YouTube Data API v3 cho 1 lần tối đa 50 video_id.
    Tác giả: Nguyễn Cát Minh
    """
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
    """
    Thu thập dữ liệu danh sách video_id từ YouTube API theo từng batch.
    Tác giả: Nguyễn Cát Minh
    """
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
    """
    Chuyển danh sách JSON item từ YouTube API thành DataFrame
    Tác giả: Nguyễn Cát Minh
    """
    rows = []
    for item in items:
        snippet = item.get("snippet", {})
        content = item.get("contentDetails", {})
        stats = item.get("statistics", {})
        status = item.get("status", {})
        topic = item.get("topicDetails", {})

        # Đổi số lượt xem, lượt thích và bình luận sang kiểu số
        if "viewCount" in stats:
            views_now = int(stats["viewCount"])
        else:
            views_now = np.nan

        if "likeCount" in stats:
            likes_now = int(stats["likeCount"])
        else:
            likes_now = np.nan

        if "commentCount" in stats:
            comments_now = int(stats["commentCount"])
        else:
            comments_now = np.nan

        # Nối các topic vào cùng một chuỗi, ngăn cách bằng dấu |
        topic_categories = ""
        danh_sach_topic = topic.get("topicCategories", [])
        vi_tri_topic = 0
        for mot_topic in danh_sach_topic:
            if vi_tri_topic == 0:
                topic_categories = mot_topic
            else:
                topic_categories = topic_categories + "|" + mot_topic
            vi_tri_topic = vi_tri_topic + 1

        mot_dong = {}
        mot_dong["video_id"] = item.get("id")
        mot_dong["views_now"] = views_now
        mot_dong["likes_now"] = likes_now
        mot_dong["comments_now"] = comments_now
        mot_dong["duration"] = content.get("duration")
        mot_dong["definition"] = content.get("definition")
        mot_dong["caption"] = content.get("caption")
        mot_dong["licensed_content"] = status.get("licensedContent")
        mot_dong["made_for_kids"] = status.get("madeForKids")
        mot_dong["audio_language"] = snippet.get("defaultAudioLanguage")
        mot_dong["topic_categories"] = topic_categories

        rows.append(mot_dong)
    return pd.DataFrame(rows)

# Mạc Thị Bình Nhi
# Tên category của YouTube - dùng để đổi categoryId thành tên dễ đọc
CATEGORY_NAMES = {
    1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 15: "Pets & Animals",
    17: "Sports", 19: "Travel & Events", 20: "Gaming", 22: "People & Blogs",
    23: "Comedy", 24: "Entertainment", 25: "News & Politics", 26: "Howto & Style",
    27: "Education", 28: "Science & Technology",
}
# ĐÁNH GIÁ CHẤT LƯỢNG VÀ LÀM SẠCH
def log_step(nhat_ky, thao_tac, ly_do, truoc, sau):
    """Lưu lại từng bước làm sạch và in số dòng trước/sau để dễ kiểm tra.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        nhat_ky: danh sách lưu các bước làm sạch.
        thao_tac: tên việc vừa làm.
        ly_do: lý do thực hiện bước này.
        truoc: số dòng trước khi làm.
        sau: số dòng sau khi làm.
    """
    nhat_ky.append({
        "Bước": len(nhat_ky) + 1,
        "Thao tác": thao_tac,
        "Lý do": ly_do,
        "Số dòng trước": int(truoc),
        "Số dòng sau": int(sau),
    })
    print(f"[Bước {len(nhat_ky)}] {thao_tac}: {truoc:,} -> {sau:,} dòng (thay đổi {sau - truoc:+,})")

def quality_report(df):
    """Xem nhanh kiểu dữ liệu, số ô thiếu, % thiếu và số giá trị khác nhau của từng cột.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        df: bảng dữ liệu cần kiểm tra.
    """
    return pd.DataFrame({
        "kieu_du_lieu": df.dtypes.astype(str),
        "so_thieu": df.isna().sum(),
        "ty_le_thieu_%": (df.isna().mean() * 100).round(2),
        "so_gia_tri_duy_nhat": df.nunique(),
    })

def count_outliers_iqr(df, cols, k=1.5):
    """Đếm số giá trị ngoại lai của từng cột số theo công thức IQR.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        df: bảng dữ liệu.
        cols: danh sách tên cột số cần đếm ngoại lai.
        k: hệ số nhân với IQR, mặc định là 1.5.
    """
    rows = []
    for c in cols:
        x = df[c].dropna()
        q1 = x.quantile(0.25)
        q3 = x.quantile(0.75)
        iqr = q3 - q1
        thap = q1 - k * iqr
        cao = q3 + k * iqr
        so_ngoai_lai = int(((x < thap) | (x > cao)).sum())
        ty_le = round(so_ngoai_lai / max(len(x), 1) * 100, 2)
        rows.append({
            "cot": c, "Q1": q1, "Q3": q3,
            "nguong_duoi": thap, "nguong_tren": cao,
            "so_ngoai_lai": so_ngoai_lai, "ty_le_%": ty_le,
        })
    return pd.DataFrame(rows).set_index("cot")

def flag_invalid_rows(df):
    """Tìm các dòng vô lý: view đầu bằng 0, like nhiều hơn view, hoặc view cuối nhỏ hơn view đầu.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        df: bảng dữ liệu có các cột view và like lúc trending.
    """
    view_dau_0 = df["views_first_trending"] == 0
    like_lon_hon_view = df["likes_first_trending"] > df["views_first_trending"]
    view_cuoi_nho_hon_dau = df["views_last_trending"] < df["views_first_trending"]
    return (view_dau_0 | like_lon_hon_view | view_cuoi_nho_hon_dau).fillna(False)

def merge_two_sources(trai, phai, key="video_id"):
    """Ghép bảng nguồn 1 (trái) với nguồn 2 (phải) theo khóa và đánh dấu dòng có dữ liệu API.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        trai: bảng dữ liệu nguồn 1 (Kaggle).
        phai: bảng dữ liệu nguồn 2 (YouTube API).
        key: tên cột khóa dùng để ghép, mặc định là video_id.
    """
    ket_qua = pd.merge(trai, phai, on=key, how="left", validate="one_to_one", indicator=True)
    ket_qua["in_api"] = ket_qua["_merge"] == "both"
    ket_qua = ket_qua.drop(columns="_merge")
    print(f"Bảng trái: {len(trai):,} dòng | bảng phải: {len(phai):,} dòng")
    print(f"Ghép được: {ket_qua['in_api'].sum():,} | không có ở bảng phải: {(~ket_qua['in_api']).sum():,}")
    return ket_qua


# TẠO BIẾN MỚI
def parse_iso8601_duration(s):
    """Đổi thời lượng kiểu 'PT2M26S' của YouTube thành tổng số giây.
     Tác giả: Mạc Thị Bình Nhi
     Tham số:
        s: chuỗi thời lượng định dạng ISO 8601 lấy từ API.
    """
    if not isinstance(s, str):
        return np.nan
    match = _DURATION_RE.match(s.strip())
    if not match:
        return np.nan
    ngay, gio, phut, giay = match.groups()
    tong_giay = (
        (int(ngay) if ngay else 0) * 86400
        + (int(gio) if gio else 0) * 3600
        + (int(phut) if phut else 0) * 60
        + (int(giay) if giay else 0)
    )
    return float(tong_giay)

def extract_title_features(titles):
    """Tạo vài cột đếm từ tiêu đề: độ dài, số từ, tỷ lệ chữ hoa, dấu ?, dấu !, emoji và từ khóa.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        titles: cột chứa tiêu đề video.
    """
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
    """Lấy độ dài mô tả, có link trong mô tả hay không, và số lượng tag trước khi bỏ chữ thô.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        df: bảng dữ liệu có cột mô tả và tag.
        desc_col: tên cột mô tả, mặc định là description.
        tags_col: tên cột tag, mặc định là tags.
    """
    desc = df[desc_col].fillna("").astype(str)
    tags = df[tags_col].fillna("").astype(str)
    out = pd.DataFrame(index=df.index)
    out["desc_len"] = desc.str.len()
    out["has_url_in_desc"] = desc.apply(lambda s: int(bool(_URL_RE.search(s))))
    out["n_tags"] = tags.apply(lambda s: 0 if s.strip() in ("", "[none]") else len(s.split("|")))
    return out

def extract_topic_names(topic_str):
    """Tách chuỗi link topic_categories thành danh sách tên chủ đề (chữ thường).
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        topic_str: chuỗi link Wikipedia ngăn bằng '|' lấy từ API.
    Ví dụ: "https://en.wikipedia.org/wiki/Music|https://en.wikipedia.org/wiki/Pop_music"
           -> ["music", "pop_music"]
    """
    # Ô trống (NaN) hoặc chuỗi rỗng thì không có chủ đề nào
    if not isinstance(topic_str, str) or topic_str.strip() == "":
        return []

    danh_sach_ten = []
    for link in topic_str.split("|"):          # tách theo dấu gạch đứng, mỗi phần là 1 link
        link = link.strip()                    # bỏ khoảng trắng thừa hai đầu
        if link == "":
            continue                           # bỏ qua phần rỗng

        ten = link.split("/")[-1]              # lấy phần cuối của link: ".../wiki/Pop_music" -> "Pop_music"
        ten = ten.lower()                      # viết thường: "pop_music"
        # Bỏ ký tự lạ để làm tên cột cho đẹp: "Lifestyle_(sociology)" -> "lifestyle_sociology"
        ten = ten.replace("(", "").replace(")", "").replace("-", "_")
        danh_sach_ten.append(ten)

    return danh_sach_ten

def build_topic_multi_hot(topic_series, min_videos=100, prefix="topic_"):
    """Tạo các cột 0/1 cho từng chủ đề xuất hiện ở ít nhất min_videos video.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        topic_series: cột topic_categories.
        min_videos: chủ đề xuất hiện ở ít video hơn ngưỡng này thì không có cột riêng.
        prefix: tiền tố đặt trước tên cột, mặc định là "topic_".
    Trả về: (bảng các cột 0/1, bảng đếm số video của từng chủ đề).
    """
    # Bước 1: mỗi video -> một danh sách tên chủ đề
    ds_chu_de = []
    for chuoi in topic_series:
        ds_chu_de.append(extract_topic_names(chuoi))

    # Bước 2: đếm mỗi chủ đề xuất hiện ở bao nhiêu video
    dem = {}
    for danh_sach in ds_chu_de:
        for ten in set(danh_sach):             # set() để một video chỉ được đếm 1 lần cho mỗi chủ đề
            dem[ten] = dem.get(ten, 0) + 1     # chưa có thì bắt đầu từ 0 rồi cộng 1
    dem = pd.Series(dem, dtype="int64").sort_values(ascending=False)

    # Bước 3: chọn các chủ đề đủ phổ biến (xuất hiện ít nhất min_videos video)
    chu_de_giu = []
    for ten, so_video in dem.items():
        if so_video >= min_videos:
            chu_de_giu.append(ten)

    # Bước 4: mỗi chủ đề được giữ -> một cột 0/1
    out = pd.DataFrame(index=topic_series.index)
    for ten in chu_de_giu:
        cot = []
        for danh_sach in ds_chu_de:
            if ten in danh_sach:
                cot.append(1)
            else:
                cot.append(0)
        out[prefix + ten] = cot

    # Bước 5: hai cột phụ
    #   topic_missing = 1: video không có chủ đề nào (API không trả về)
    #   topic_other   = 1: video có chủ đề nhưng chủ đề nào cũng hiếm (không nằm trong chu_de_giu)
    cot_missing = []
    cot_other = []
    for danh_sach in ds_chu_de:
        if len(danh_sach) == 0:
            cot_missing.append(1)
            cot_other.append(0)
        else:
            co_chu_de_pho_bien = False
            for ten in danh_sach:
                if ten in chu_de_giu:
                    co_chu_de_pho_bien = True
            cot_missing.append(0)
            if co_chu_de_pho_bien:
                cot_other.append(0)
            else:
                cot_other.append(1)
    out[prefix + "other"] = cot_other
    out[prefix + "missing"] = cot_missing

    return out, dem

def compute_trending_metrics(df, censor_days=2):
    """Tính các biến lúc video đang trending: ngày chờ lên top, số ngày trending, tỷ lệ tương tác...
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        df: bảng dữ liệu đã đổi kiểu ngày và xử lý like/comment ẩn.
        censor_days: số ngày cuối dữ liệu dùng để đánh dấu video có thể còn đang trending.
    """
    d = df.copy()
    d["lag_to_trending_days"] = (d["first_trending_date"].dt.normalize() - d["publishedAt"].dt.normalize()).dt.days
    d["trend_span_days"] = (d["last_trending_date"] - d["first_trending_date"]).dt.days + 1
    d["reentered_trending"] = (d["trend_span_days"] > d["days_on_trending"]).astype(int)

    ngay_cuoi = d["last_trending_date"].max()
    d["is_censored"] = (d["last_trending_date"] >= ngay_cuoi - pd.Timedelta(days=censor_days)).astype(int)

    view_dau = d["views_first_trending"].where(d["views_first_trending"] > 0)
    d["trend_growth"] = d["views_last_trending"] / view_dau
    d["like_rate"] = d["likes_first_trending"] / view_dau
    d["comment_rate"] = d["comments_first_trending"] / view_dau
    d["engagement_rate"] = (d["likes_first_trending"] + d["comments_first_trending"]) / view_dau

    d["publish_hour"] = d["publishedAt"].dt.hour
    d["publish_dow"] = d["publishedAt"].dt.dayofweek
    return d


def compute_retention_metrics(df, crawl_date, days_per_month=DAYS_PER_MONTH):
    """Tính các biến sau khi rời trending: retention_ratio, log_retention_ratio, long_tail_share...
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        df: bảng dữ liệu đã ghép với nguồn 2 (có views_now).
        crawl_date: ngày thu thập dữ liệu từ API.
        days_per_month: số ngày trung bình của một tháng để tính tốc độ tăng view/tháng.
    """
    d = df.copy()
    d["days_since_last_trending"] = (pd.Timestamp(crawl_date) - d["last_trending_date"]).dt.days

    view_cuoi = d["views_last_trending"].where(d["views_last_trending"] > 0)
    view_nay = d["views_now"].where(d["views_now"] > 0)

    d["retention_ratio"] = d["views_now"] / view_cuoi
    d["log_retention_ratio"] = np.log(d["retention_ratio"])

    view_tang_them = (d["views_now"] - d["views_last_trending"]).clip(lower=0)
    d["long_tail_share"] = view_tang_them / view_nay

    so_thang = d["days_since_last_trending"] / days_per_month
    d["post_trending_velocity"] = view_tang_them / so_thang.where(so_thang > 0)
    return d


def make_retained_labels(df, col="retention_ratio", quantile=RETAINED_QUANTILE, group_col=None):
    """Gắn nhãn 1 nếu video đạt từ phân vị quantile trở lên (mặc định top 1/3), còn lại gắn 0.
    Tác giả: Mạc Thị Bình Nhi
    Tham số:
        df: bảng dữ liệu.
        col: tên cột dùng để xếp hạng và đặt ngưỡng.
        quantile: mức phân vị làm ngưỡng chia nhóm (ví dụ 2/3 là lấy top 1/3 cao nhất).
        group_col: tên cột nhóm nếu muốn tính ngưỡng riêng trong từng nhóm, để None nếu tính chung.
    """
    x = df[col]
    if group_col is None:
        nguong = x.quantile(quantile)
    else:
        nguong = df.groupby(group_col)[col].transform(lambda s: s.quantile(quantile))
    return (x >= nguong).astype(float).where(x.notna())


# TRẦN NHƯ QUỲNH - TRỰC QUAN HÓA (Notebook 03)
import matplotlib.pyplot as plt
import seaborn as sns

def plot_box_by_group(df, x, y, title, xlabel, ylabel, log_scale=False):
    """Vẽ boxplot so sánh phân phối của y giữa các nhóm x.
    Tác giả: Trần Như Quỳnh
    Tham số:
        df: bảng dữ liệu.
        x, y: tên cột nhóm và cột số.
        title, xlabel, ylabel: tiêu đề và nhãn trục.
        log_scale: True nếu muốn trục y theo thang log.
    """
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x=x, y=y)
    if log_scale:
        plt.yscale("log")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


import plotly.express as px
def plot_interactive_scatter(df, x, y, color, title, labels):
    """Vẽ scatter tương tác bằng Plotly, hai trục theo thang log.
     Tác giả: Trần Như Quỳnh
    Tham số:
        df: bảng dữ liệu.
        x, y: tên cột trục ngang và trục dọc.
        color: tên cột dùng để tô màu.
        title: tiêu đề biểu đồ.
        labels: dict đổi tên cột thành nhãn hiển thị.
    """
    fig = px.scatter(df, x=x, y=y, color=color, title=title, labels=labels,
                     log_x=True, log_y=True, opacity=0.5)
    fig.show()
# TRẦN NHƯ QUỲNH - MÔ HÌNH (Notebook 04)
def group_time_split(df, group_col="channelId", test_size=0.2, random_state=RANDOM_STATE):
    """Chia train/test theo nhóm kênh: mỗi kênh chỉ nằm ở một tập để chống rò rỉ.
    Tác giả: Trần Như Quỳnh
    """
    from sklearn.model_selection import GroupShuffleSplit

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))
    return df.iloc[train_idx], df.iloc[test_idx]


def evaluate_classification(model, X_test, y_test, name):
    """Tính các chỉ số của mô hình phân lớp trên tập test.
    Tác giả: Trần Như Quỳnh
    """
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {"Mô hình": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba)}


def evaluate_regression(model, X_test, y_test, name):
    """Tính MAE, RMSE, R² của mô hình hồi quy trên tập test.
    Tác giả: Trần Như Quỳnh
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    pred = model.predict(X_test)
    return {"Mô hình": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2": r2_score(y_test, pred)}


#Mạc Thị Bình Nhi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def prepare_clustering_data(df, feature_cols, scaler_type="robust", log_cols=None):
    """
    Chuẩn bị dữ liệu số để phân cụm:
    - Điền giá trị thiếu bằng trung vị (median)
    - Lấy log1p cho các biến lệch phải mạnh (nếu có)
    - Chuẩn hóa bằng RobustScaler hoặc StandardScaler
    Tác giả: Mạc Thị Bình Nhi

    """
    data = df[feature_cols].copy()

    # 1. Điền giá trị thiếu (nếu có) bằng trung vị để tránh bị lệch bởi ngoại lệ
    for col in feature_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].fillna(data[col].median())

    # 2. Biến đổi log1p cho các cột có giá trị >= 0 và lệch phải mạnh
    if log_cols:
        for col in log_cols:
            if col in data.columns:
                data[col] = np.log1p(np.clip(data[col], a_min=0, a_max=None))

    # 3. Chuẩn hóa dữ liệu
    if scaler_type == "standard":
        scaler = StandardScaler()
    else:
        scaler = RobustScaler()

    X_scaled = scaler.fit_transform(data)
    return data, X_scaled, scaler


def evaluate_k_range(X_scaled, k_values=range(2, 7), random_state=42):
    """
    Chạy thử K-Means với nhiều giá trị k để tính Inertia (Elbow) và Silhouette score.
    Tác giả: Mạc Thị Bình Nhi

    """
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": sil
        })
    return pd.DataFrame(rows)


def plot_elbow_silhouette(k_df):
    """
    Vẽ biểu đồ Elbow và Silhouette score cạnh nhau để chọn số cụm k.
    Tác giả: Mạc Thị Bình Nhi

    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Biểu đồ 1: Elbow
    axes[0].plot(k_df["k"], k_df["inertia"], marker="o")
    axes[0].set_title("Phương pháp Elbow (Inertia)")
    axes[0].set_xlabel("Số cụm k")
    axes[0].set_ylabel("Inertia (Tổng bình phương khoảng cách)")
    axes[0].set_xticks(k_df["k"])
    axes[0].grid(True, alpha=0.3)

    # Biểu đồ 2: Silhouette
    axes[1].plot(k_df["k"], k_df["silhouette"], marker="o")
    axes[1].set_title("Chỉ số Silhouette theo k")
    axes[1].set_xlabel("Số cụm k")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_df["k"])
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()