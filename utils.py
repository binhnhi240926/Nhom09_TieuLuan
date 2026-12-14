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
    # Lỗi dùng hết quota YouTube Data API trong ngày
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
