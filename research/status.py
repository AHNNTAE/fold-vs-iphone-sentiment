"""Show verified collection progress without requiring ML or plotting packages."""
import csv
import json
from collections import defaultdict

from .common import BRANDS, PRIVATE

TARGET_PER_PRODUCT = 25000


def summary():
    raw_ids = defaultdict(set)
    video_ids = defaultdict(lambda: defaultdict(set))
    clean_ids = defaultdict(set)
    sentences = defaultdict(int)
    raw = PRIVATE / "raw_comments.jsonl"
    clean = PRIVATE / "clean.csv"

    if raw.exists():
        with raw.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["brand"] in BRANDS:
                    raw_ids[row["brand"]].add(row["comment_id"])
                    video_ids[row["brand"]][row["video_id"]].add(row["comment_id"])
    if clean.exists():
        with clean.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["brand"] in BRANDS:
                    clean_ids[row["brand"]].add(row["comment_id"])
                    sentences[row["brand"]] += 1

    return {
        brand: {
            "raw_comments": len(raw_ids[brand]),
            "source_videos": len(video_ids[brand]),
            "largest_video_comments": max((len(ids) for ids in video_ids[brand].values()), default=0),
            "clean_comments": len(clean_ids[brand]),
            "clean_sentences": sentences[brand],
            "remaining_clean_comments": max(0, TARGET_PER_PRODUCT - len(clean_ids[brand])),
        }
        for brand in BRANDS
    }


def show():
    counts = summary()
    for brand, item in counts.items():
        print(f"{brand}: 원본 고유 댓글 {item['raw_comments']:,}건 "
              f"({item['source_videos']}개 영상, 가장 많은 영상 {item['largest_video_comments']:,}건) / "
              f"정제 후 고유 댓글 {item['clean_comments']:,}건 / "
              f"정제 문장 {item['clean_sentences']:,}건 / "
              f"목표까지 {item['remaining_clean_comments']:,}건")
    print("원본과 정제 후 댓글 수는 다릅니다. 목표는 제품별 정제 후 고유 댓글 25,000건입니다.")