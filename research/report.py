"""Build the train/validation/test dataset and refresh the numbers in README.md (the GitHub report).

Run ``python -m research.cli dataset`` after reviewing at least 2,000 labels, and
``python -m research.cli report`` whenever review progresses. Only the block
between the AUTO markers in README.md is rewritten; hand-written text is kept.
"""
from collections import Counter

from .common import BRANDS, LABELS, OUTPUT, PRIVATE, ROOT, read_csv, save_json, write_csv
from .labels import normalize_label

DATASET_FIELDS = ["sentence_id", "comment_id", "brand", "text", "label"]
# 수업 KoELECTRA 코드(ratings_train2.txt)와 같은 형식: 탭 구분, document / label(정수) 열
COURSE_FIELDS = ["id", "document", "label"]
START, END = "<!-- AUTO:LABELS -->", "<!-- /AUTO:LABELS -->"


def build_dataset():
    from .model import split_rows, training_rows  # needs scikit-learn
    rows = training_rows()  # enforces >= 2,000 reviewed labels and all 4 classes
    split = split_rows(rows)
    folder = PRIVATE / "dataset"
    stats = {}
    for name, subset in split.items():
        write_csv(folder / f"{name}.csv", [{k: r[k] for k in DATASET_FIELDS} for r in subset], DATASET_FIELDS)
        write_course_tsv(folder / f"{name}.txt", subset)
        counts = Counter(r["label"] for r in subset)
        stats[name] = {"sentences": len(subset),
                       "comments": len({r["comment_id"] for r in subset}),
                       "labels": {label: counts[label] for label in LABELS},
                       "brands": dict(Counter(r["brand"] for r in subset))}
    save_json(OUTPUT / "dataset_stats.json", stats)
    for name, item in stats.items():
        print(f"{name}: {item['sentences']}문장 / 댓글 {item['comments']}개 / {item['labels']}")
    print("저장 위치:", folder, "(통계:", OUTPUT / "dataset_stats.json", ")")
    print("수업 KoELECTRA 코드용 TSV: train.txt / validation.txt / test.txt (label 0=긍정 1=부정 2=중립 3=관계없음)")


def write_course_tsv(path, subset):
    """Write ratings_train2.txt-style TSV: label 0=긍정, 1=부정, 2=중립, 3=관계없음."""
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(COURSE_FIELDS)
        for row in subset:
            text = " ".join(row["text"].split())  # 탭·줄바꿈 제거 (TSV 형식 보호)
            writer.writerow([row["sentence_id"], text, LABELS.index(row["label"])])


def label_section():
    rows = read_csv(PRIVATE / "labels.csv")
    done = [r for r in rows if r["label"] in LABELS]
    ai = Counter((r["brand"], normalize_label(r.get("ai_label"))) for r in rows)
    human = Counter((r["brand"], r["label"]) for r in done)
    lines = [f"_자동 갱신: `python -m research.cli report`_", "",
             f"- 검수 표본: **{len(rows):,}문장** (제품별 {len(rows) // len(BRANDS):,}문장 무작위 추출)",
             f"- 본인 검수 완료: **{len(done):,} / {len(rows):,}문장**"
             + ("" if len(done) >= 2000 else f" (최소 요건 2,000건까지 {2000 - len(done):,}건 남음)"), ""]
    lines += ["| 라벨 | AI 1차 FOLD | AI 1차 IPHONE | 본인 확정 FOLD | 본인 확정 IPHONE | 본인 확정 합계 |",
              "|---|---:|---:|---:|---:|---:|"]
    for label in LABELS:
        total = sum(human[b, label] for b in BRANDS)
        lines.append(f"| {label} | {ai['FOLD', label]} | {ai['IPHONE', label]} | "
                     f"{human['FOLD', label]} | {human['IPHONE', label]} | {total} |")
    compared = [r for r in done if normalize_label(r.get("ai_label"))]
    if compared:
        agree = sum(r["label"] == normalize_label(r["ai_label"]) for r in compared)
        changed = Counter((normalize_label(r["ai_label"]), r["label"]) for r in compared
                          if r["label"] != normalize_label(r["ai_label"]))
        lines += ["", f"- AI 1차 라벨과 본인 확정 라벨 일치율: **{agree / len(compared):.1%}** "
                      f"({agree:,}/{len(compared):,}문장)"]
        if changed:
            lines.append("- 본인이 수정한 유형(AI → 본인) 상위: " + ", ".join(
                f"{a}→{b} {n}건" for (a, b), n in changed.most_common(6)))
    stats_path = OUTPUT / "dataset_stats.json"
    if stats_path.exists() and len(done) >= 2000:
        import json
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        lines += ["", "**학습 데이터셋 분할** (같은 댓글·같은 문장은 한 분할에만 들어가도록 그룹 분할, 70/15/15)", "",
                  "| 분할 | 문장 | 원본 댓글 | " + " | ".join(LABELS) + " |",
                  "|---|---:|---:|" + "---:|" * len(LABELS)]
        for name in ("train", "validation", "test"):
            if name in stats:
                item = stats[name]
                lines.append(f"| {name} | {item['sentences']} | {item['comments']} | "
                             + " | ".join(str(item["labels"][l]) for l in LABELS) + " |")
    elif len(done) >= 2000:
        lines += ["", "> 검수 2,000건 이상: `python -m research.cli dataset` 실행 후 다시 `report`를 실행하면 분할 표가 추가됩니다."]
    return "\n".join(lines)


def update_report(path=None):
    path = path or ROOT / "README.md"
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다.")
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{path}에 {START} / {END} 표시가 없습니다.")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(head + START + "\n" + label_section() + "\n" + END + tail, encoding="utf-8")
    print("README.md 라벨 현황 갱신 완료:", path)
