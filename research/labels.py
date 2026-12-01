"""Human-in-the-loop label sampling, AI pre-label import, review and audit.

AI tools (Gems/GPTs) may only fill ``ai_label``. The training label column
``label`` is written exclusively by the person in ``review``.
"""
import random
from collections import Counter, defaultdict
from pathlib import Path

from .common import BRANDS, LABELS, PRIVATE, read_csv, write_csv

FIELDS = ["sentence_id", "comment_id", "brand", "video_id", "text", "ai_label", "label"]

ALIASES = {
    "1": "긍정", "2": "부정", "3": "중립", "4": "관계없음",
    "positive": "긍정", "negative": "부정", "neutral": "중립", "irrelevant": "관계없음",
    "무관": "관계없음", "관계 없음": "관계없음",
}
PROMPT = """너는 한국어 YouTube 댓글 문장의 1차 라벨러다. 대상은 갤럭시 Z 폴드 또는 아이폰 리뷰 영상의 댓글이며,
brand 열이 그 영상의 제품이다. 각 문장에 아래 4개 중 하나만 붙인다.

- 긍정: 해당 제품의 사용 경험·기능·디자인·가격 등에 대한 만족, 칭찬, 추천
- 부정: 해당 제품에 대한 불만, 비판, 불편, 개선 요구, 구매 포기
- 중립: 해당 제품과 관련된 사실 전달·질문·정보이며 평가 방향이 뚜렷하지 않음
- 관계없음: 제품 사용·평가와 무관 (유튜버·영상 편집·촬영 장비 칭찬, 광고, 인사, 잡담, 정치 등)

규칙: 반어법은 실제 의도로 판단한다. 긍정과 부정이 섞이면 문장의 핵심 평가로 정한다.
애매하다는 이유만으로 중립을 고르지 않는다.

입력 CSV의 모든 행에 대해 다음 형식의 CSV만 출력한다. 설명은 쓰지 않는다.
sentence_id,ai_label
"""


def sample(count=3000, seed=42):
    if count < 2000:
        print("주의: 과제 요건은 직접 검수 2,000건 이상입니다.")
    path = PRIVATE / "labels.csv"
    if path.exists():
        raise FileExistsError(f"{path}가 이미 존재합니다. 기존 검수를 보존하려면 직접 확인 후 관리하세요.")
    rows = read_csv(PRIVATE / "clean.csv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["brand"]].append(row)
    rng = random.Random(seed)
    targets = {BRANDS[0]: count // 2, BRANDS[1]: count - count // 2}
    selected = []
    for brand, target in targets.items():
        if len(grouped[brand]) < target:
            raise ValueError(f"{brand} 문장 {len(grouped[brand])}개. {target}개 검수 표본이 필요합니다.")
        selected += rng.sample(grouped[brand], target)
    rng.shuffle(selected)
    write_csv(path, [{key: row.get(key, "") for key in FIELDS} for row in selected], FIELDS)
    print(f"검수 표본 {len(selected)}개 저장: {path}")


def normalize_label(value):
    value = (value or "").strip().strip('"').strip()
    if value in LABELS:
        return value
    return ALIASES.get(value.casefold(), "")


def export_ai(batch_size=500):
    """Write unlabeled sample rows in small CSV batches to paste into a Gem/GPT."""
    if batch_size < 1:
        raise ValueError("--batch-size는 양수여야 합니다.")
    rows = [row for row in read_csv(PRIVATE / "labels.csv") if row["label"] not in LABELS]
    AI_DIR = PRIVATE / "ai_batches"
    AI_DIR.mkdir(parents=True, exist_ok=True)
    (AI_DIR / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    count = 0
    for start in range(0, len(rows), batch_size):
        count += 1
        write_csv(AI_DIR / f"batch_{count:03d}.csv",
                  [{"sentence_id": r["sentence_id"], "brand": r["brand"], "text": r["text"]}
                   for r in rows[start:start + batch_size]], ["sentence_id", "brand", "text"])
    print(f"미검수 {len(rows)}건을 {count}개 파일로 저장: {AI_DIR}")
    print("prompt.txt를 Gem 지침에 넣고 batch 파일을 하나씩 첨부하세요. "
          "결과 CSV는 import-ai로 가져온 뒤 review에서 직접 확인해야 합니다.")


def import_ai(paths):
    """Merge AI suggestions into ai_label. Never touches the human label column."""
    path = PRIVATE / "labels.csv"
    rows = read_csv(path)
    by_id = {row["sentence_id"]: row for row in rows}
    applied, unknown_id, bad_label = 0, 0, Counter()
    for file in paths:
        for item in read_csv(Path(file)):
            sentence_id = (item.get("sentence_id") or "").strip()
            label = normalize_label(item.get("ai_label") or item.get("label"))
            if sentence_id not in by_id:
                unknown_id += 1
                continue
            if not label:
                bad_label[item.get("ai_label") or item.get("label") or "(빈 값)"] += 1
                continue
            by_id[sentence_id]["ai_label"] = label
            applied += 1
    write_csv(path, rows, FIELDS)
    print(f"AI 제안 {applied}건 반영, 알 수 없는 sentence_id {unknown_id}건, "
          f"해석 불가 라벨 {sum(bad_label.values())}건 {dict(bad_label)}")
    missing = sum(1 for row in rows if row["label"] not in LABELS and not row.get("ai_label"))
    print(f"AI 제안이 없는 미검수 문장: {missing}건 (review에서 직접 라벨링)")


def review():
    path = PRIVATE / "labels.csv"
    rows = read_csv(path)
    options = {str(i + 1): label for i, label in enumerate(LABELS)}
    print("1 긍정 | 2 부정 | 3 중립 | 4 관계없음 | Enter AI 제안 수락 | s 건너뛰기 | q 종료")
    print("중립=제품 관련 사실/질문, 관계없음=제품 사용·평가와 무관")
    for index, row in enumerate(rows):
        if row["label"] in LABELS:
            continue
        suggestion = normalize_label(row.get("ai_label"))
        print(f"\n{index + 1}/{len(rows)} [{row['brand']}] {row['text']}")
        if suggestion:
            print(f"   AI 제안: {suggestion}  (맞으면 Enter, 틀리면 번호 입력)")
        while True:
            answer = input("라벨: ").strip().lower()
            if answer == "q":
                print("저장된 상태로 종료")
                return
            if answer == "s":
                break
            if answer == "" and suggestion:
                answer = str(LABELS.index(suggestion) + 1)
            if answer in options:
                row["label"] = options[answer]
                write_csv(path, rows, FIELDS)
                break
            print("1/2/3/4/s/q 중 하나를 입력하세요." + (" (Enter=AI 제안)" if suggestion else ""))
    audit()


def audit():
    rows = read_csv(PRIVATE / "labels.csv")
    complete = [row for row in rows if row["label"] in LABELS]
    bad = [row for row in rows if row["label"] and row["label"] not in LABELS]
    print(f"검수 완료 {len(complete)}/{len(rows)}건, 잘못된 라벨 {len(bad)}건",
          "분포:", dict(Counter((row["brand"], row["label"]) for row in complete)))
    compared = [row for row in complete if normalize_label(row.get("ai_label"))]
    if compared:
        agree = sum(row["label"] == normalize_label(row["ai_label"]) for row in compared)
        changed = Counter((row["ai_label"], row["label"]) for row in compared
                          if row["label"] != normalize_label(row["ai_label"]))
        print(f"AI 1차 라벨과 본인 확정 라벨 일치율: {agree / len(compared):.1%} "
              f"({agree}/{len(compared)}건). 수정한 유형(AI→본인): {dict(changed.most_common(6))}")
    if len(complete) < 2000:
        print(f"최소 2,000건까지 {2000 - len(complete)}건 추가 검수가 필요합니다.")

def reset_review(start):
    """Clear confirmed labels from display number ``start`` onward (AI suggestions are kept).

    Use when a run of Enter presses accepted AI suggestions without reading them.
    A backup copy of labels.csv is written first.
    """
    import shutil
    from datetime import datetime
    path = PRIVATE / "labels.csv"
    rows = read_csv(path)
    if not 1 <= start <= len(rows):
        raise ValueError(f"시작 번호는 1~{len(rows)} 사이여야 합니다.")
    backup = path.with_name(f"labels_backup_{datetime.now():%Y%m%d_%H%M%S}.csv")
    shutil.copy2(path, backup)
    cleared = 0
    for row in rows[start - 1:]:
        if row["label"]:
            row["label"] = ""
            cleared += 1
    write_csv(path, rows, FIELDS)
    print(f"{start}번부터 확정 라벨 {cleared}건을 비웠습니다 (AI 제안은 유지). 백업: {backup.name}")
    audit()
