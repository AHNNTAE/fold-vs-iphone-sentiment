"""Resumable collection of public YouTube top-level comments via Data API v3."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .common import BRANDS, PRIVATE, save_json
from .prepare import FOLD, GENERIC_GALAXY, IPHONE, OTHER_GALAXY

BASE = "https://www.googleapis.com/youtube/v3/"
QUERIES = {
    "FOLD": ["갤럭시 Z 폴드 실사용 후기", "갤럭시 Z 폴드 장단점", "삼성 Z 폴드 사용 후기",
             "갤럭시 Z 폴드7 리뷰", "갤럭시 Z 폴드6 리뷰", "폴드 한달 사용기"],
    "IPHONE": ["아이폰 실사용 후기", "아이폰 프로 맥스 장단점", "아이폰 사용자 후기",
               "아이폰 17 리뷰", "아이폰 16 리뷰", "아이폰 한달 사용기"],
}


def relevant_title(brand, title):
    """Avoid comparison videos and unrelated devices when attributing comments."""
    if brand == "FOLD":
        return bool(FOLD.search(title)) and not IPHONE.search(title) and not OTHER_GALAXY.search(title)
    return bool(IPHONE.search(title)) and not GENERIC_GALAXY.search(title) and not FOLD.search(title)


def api(endpoint, params, key):
    url = BASE + endpoint + "?" + urllib.parse.urlencode({**params, "key": key})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=35) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:  # keep the machine-readable reason even if the message is long
                reasons = [e.get("reason", "") for e in json.loads(body)["error"].get("errors", [])]
            except (ValueError, KeyError, TypeError, AttributeError):
                reasons = []
            body = f"reason={','.join(reasons)} " + body[:400]
            # Never log the URL: it contains the API key.
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"YouTube API {endpoint}: HTTP {exc.code} {body}") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"YouTube API {endpoint} 연결 오류: {exc}") from None


def manifest(key, max_videos, videos_file):
    if videos_file:
        data = json.loads(Path(videos_file).read_text(encoding="utf-8"))
        if any(brand not in data or not isinstance(data[brand], list) for brand in BRANDS):
            raise ValueError("videos.json에는 FOLD와 IPHONE 영상 ID 배열이 필요합니다.")
        return {brand: list(dict.fromkeys(data[brand]))[:max_videos] for brand in BRANDS}
    path = PRIVATE / "video_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {brand: [] for brand in BRANDS}
    # Queries already paged to the end are skipped on re-runs: search.list costs
    # 100 quota units per call, so repeating them would waste the daily quota.
    done = data.setdefault("_exhausted_queries", [])
    for brand in BRANDS:
        found = set(data[brand])
        if len(found) >= max_videos:
            continue
        for query in QUERIES[brand]:
            if f"{brand}:{query}" in done:
                continue
            page = None
            while len(found) < max_videos:
                params = {"part": "snippet", "q": query, "type": "video", "relevanceLanguage": "ko",
                          "maxResults": 50, "order": "relevance"}
                if page:
                    params["pageToken"] = page
                result = api("search", params, key)  # search.list costs more quota than comments.list
                for item in result.get("items", []):
                    video_id = item.get("id", {}).get("videoId")
                    title = item.get("snippet", {}).get("title", "")
                    if video_id and video_id not in found and relevant_title(brand, title):
                        data[brand].append(video_id)
                        found.add(video_id)
                save_json(path, data)
                page = result.get("nextPageToken")
                if not page:
                    done.append(f"{brand}:{query}")
                    save_json(path, data)
                    break
            if len(found) >= max_videos:
                break
        if len(found) < max_videos:
            print(f"{brand}: 조건에 맞는 영상 {len(found)}개 (요청 {max_videos}개). "
                  "QUERIES에 검색어를 추가하거나 --videos-file을 사용하세요.")
    return {brand: data[brand][:max_videos] for brand in BRANDS}


def parse_date(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def collect(per_brand=500, max_videos=20, videos_file=None, after=None, before=None,
            per_video_limit=200):
    if per_brand < 1 or max_videos < 1 or per_video_limit < 1:
        raise ValueError("수집 목표와 영상당 최대 댓글 수는 양수여야 합니다.")
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        raise RuntimeError("YOUTUBE_API_KEY 환경변수가 필요합니다. 키를 코드에 적지 마세요.")
    after_dt, before_dt = parse_date(after), parse_date(before)
    if after_dt and before_dt and after_dt > before_dt:
        raise ValueError("--after는 --before보다 이전이어야 합니다.")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    path = PRIVATE / "raw_comments.jsonl"
    seen, counts, video_counts = set(), Counter(), Counter()
    if path.exists():
        with path.open(encoding="utf-8") as existing:
            for line in existing:
                item = json.loads(line)
                identity = (item["brand"], item["comment_id"])
                if identity not in seen:
                    seen.add(identity)
                    counts[item["brand"]] += 1
                    video_counts[(item["brand"], item["video_id"])] += 1
    videos = manifest(key, max_videos, videos_file)
    with path.open("a", encoding="utf-8") as handle:
        for brand in BRANDS:
            for video_id in videos[brand]:
                if counts[brand] >= per_brand:
                    break
                if video_counts[(brand, video_id)] >= per_video_limit:
                    continue
                page = None
                while counts[brand] < per_brand and video_counts[(brand, video_id)] < per_video_limit:
                    try:
                        result = api("commentThreads", {
                            "part": "snippet", "videoId": video_id, "maxResults": 100,
                            "textFormat": "plainText", "order": "time",
                            **({"pageToken": page} if page else {}),
                        }, key)
                    except RuntimeError as exc:
                        # Comments can be disabled on individual videos. Other failures are fatal.
                        message = str(exc)
                        if ("HTTP 403" in message and ("commentsDisabled" in message
                                                       or "disabled comments" in message)) or \
                                ("HTTP 404" in message and "videoNotFound" in message):
                            print(f"{brand} 영상 {video_id}: 댓글 사용 불가/삭제된 영상, 건너뜀")
                            break
                        raise
                    reached_older = False
                    for item in result.get("items", []):
                        snippet = item["snippet"]["topLevelComment"]["snippet"]
                        date = snippet.get("publishedAt", "")
                        dt = parse_date(date)
                        if (after_dt or before_dt) and dt is None:
                            continue
                        if after_dt and dt < after_dt:
                            # order=time returns newest first: the rest are older still.
                            reached_older = True
                            break
                        if before_dt and dt > before_dt:
                            continue
                        identity = (brand, item["snippet"]["topLevelComment"]["id"])
                        if identity in seen:
                            continue
                        row = {"brand": brand, "comment_id": identity[1], "video_id": video_id,
                               "published_at": date, "text": snippet.get("textDisplay", "")}
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        seen.add(identity)
                        counts[brand] += 1
                        video_counts[(brand, video_id)] += 1
                        if counts[brand] >= per_brand or video_counts[(brand, video_id)] >= per_video_limit:
                            break
                    page = result.get("nextPageToken")
                    if not page or reached_older:
                        break
                print(f"{brand}: 저장된 고유 댓글 {counts[brand]}개 / 목표 {per_brand}개 "
                      f"(영상 {video_id}: {video_counts[(brand, video_id)]}개)")
    print("수집 완료:", dict(counts))
    for brand in BRANDS:
        if counts[brand] < per_brand:
            print(f"경고: {brand} 목표에 {per_brand - counts[brand]}개 부족합니다. "
                  "수집 대상 영상·기간을 점검하세요.")