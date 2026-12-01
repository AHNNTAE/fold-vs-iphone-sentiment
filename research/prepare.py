"""Conservative cleaning: preserve informal Korean, punctuation and emoticons."""
import hashlib
import json
import re
from collections import Counter, defaultdict

from .common import PRIVATE, save_json, write_csv

URL = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\d)(?:01[016789])[-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)")
HANGUL = re.compile(r"[가-힣]")
SPLIT = re.compile(r"(?<=[.!?。！？])\s+|\n+")
FIELDS = ["sentence_id", "comment_id", "brand", "video_id", "published_at", "text"]
FOLD = re.compile(r"갤럭시\s*(?:z\s*)?폴드|galaxy\s*z\s*fold|(?<![가-힣])z\s*폴드|(?<![a-z])z\s*fold|갤폴드|폴드\s*[2-9]", re.I)
IPHONE = re.compile(r"아이폰|iphone", re.I)
OTHER_GALAXY = re.compile(r"갤럭시\s*(?:s\s*\d+|z\s*플립|탭)|galaxy\s*(?:s\s*\d+|z\s*flip|tab)", re.I)
GENERIC_GALAXY = re.compile(r"갤럭시|galaxy|삼성\s*(?:폰|스마트폰)", re.I)


def clean_text(text):
    text = URL.sub("[URL]", text)
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE.sub("[PHONE]", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def mentions(sentence):
    found = set()
    if FOLD.search(sentence):
        found.add("FOLD")
    if IPHONE.search(sentence):
        found.add("IPHONE")
    if OTHER_GALAXY.search(sentence):
        found.add("OTHER_GALAXY")
    if GENERIC_GALAXY.search(sentence) and "FOLD" not in found and "OTHER_GALAXY" not in found:
        found.add("GENERIC_GALAXY")
    return found


def prepare():
    path = PRIVATE / "raw_comments.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} 파일이 없습니다. collect를 먼저 실행하세요.")
    unique, rows, reason = set(), [], Counter()
    original = defaultdict(set)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            brand = item["brand"]
            original[brand].add(item["comment_id"])
            text = clean_text(item["text"])
            for position, sentence in enumerate(SPLIT.split(text)):
                sentence = sentence.strip()
                normalized = re.sub(r"\s+", "", sentence).casefold()
                if not HANGUL.search(sentence) or len(normalized) < 4:
                    reason["짧음/비한국어"] += 1
                    continue
                # Implicit remarks refer to the reviewed product. An unspecific
                # "Galaxy" in a Fold video can too; in an iPhone video it cannot.
                # Explicit other models and cross-product comments are excluded.
                mentioned = mentions(sentence)
                if mentioned == {"GENERIC_GALAXY"} and brand == "FOLD":
                    mentioned = {"FOLD"}
                if mentioned and mentioned != {brand}:
                    reason["다른 제품 언급/복합 비교"] += 1
                    continue
                key = (brand, normalized)
                if key in unique:
                    reason["중복 문장"] += 1
                    continue
                unique.add(key)
                digest = hashlib.sha256(f"{brand}:{item['comment_id']}:{position}".encode()).hexdigest()[:20]
                rows.append({"sentence_id": digest, "comment_id": item["comment_id"], "brand": brand,
                             "video_id": item["video_id"], "published_at": item["published_at"],
                             "text": sentence})
    write_csv(PRIVATE / "clean.csv", rows, FIELDS)
    retained_comments = {(row["brand"], row["comment_id"]) for row in rows}
    # EDA uses these counts to report how much each cleaning rule removed.
    save_json(PRIVATE / "prepare_stats.json", {
        "raw_comments": {brand: len(ids) for brand, ids in original.items()},
        "clean_sentences": len(rows),
        "clean_comments": dict(Counter(brand for brand, _ in retained_comments)),
        "excluded_sentences": dict(reason),
    })
    print("원본 고유 댓글:", {brand: len(ids) for brand, ids in original.items()},
          "정제 문장:", len(rows),
          "정제 후 고유 댓글:", dict(Counter(brand for brand, _ in retained_comments)),
          "제외:", dict(reason))