import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = ROOT / "data" / "fold-iphone" / "private"
OUTPUT = ROOT / "data" / "fold-iphone" / "output"
BRANDS = ("FOLD", "IPHONE")
LABELS = ("긍정", "부정", "중립", "관계없음")


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} 파일이 없습니다. README의 이전 단계를 먼저 실행하세요.")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def print_counts(rows, field):
    print(dict(Counter(row[field] for row in rows)))


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)