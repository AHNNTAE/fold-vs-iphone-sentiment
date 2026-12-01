"""Independent KoELECTRA fine-tuning pipeline (no course source files reused)."""
import random
import re
from collections import Counter

from .common import BRANDS, LABELS, OUTPUT, PRIVATE, read_csv, save_json, write_csv

MODEL_NAME = "monologg/koelectra-base-v3-discriminator"
MAX_LENGTH = 128
TOPICS = {
    "배터리·충전": ("배터리", "전력", "방전", "충전", "전성비"),
    "카메라": ("카메라", "사진", "셀카", "화질", "촬영", "줌"),
    "성능·발열": ("성능", "발열", "뜨거", "속도", "버벅", "렉걸", "렉이", "렉 ", "끊김", "칩셋"),
    "가격·가성비": ("가격", "가성비", "비싸", "할인", "출고가", "중고가"),
    "디자인·사용감": ("디자인", "무게", "그립감", "화면", "디스플레이", "크기"),
    "소프트웨어·업데이트": ("업데이트", "~os", "~ios", "안드로이드", "버그", "기능", "소프트웨어", "원ui"),
    "서비스·수리": ("수리", "~as", "에이에스", "센터", "보증", "고객센터", "사후지원", "애플케어"),
    "접이식 화면·내구성": ("접히", "접는", "폴딩", "주름", "힌지", "내구성", "펼치", "폴더블"),
    "휴대성·두께": ("휴대", "두께", "두껍", "얇", "주머니", "무겁"),
}
PRED_FIELDS = ["sentence_id", "comment_id", "brand", "video_id", "published_at",
               "text", "prediction", "confidence", "topic"]


def require_ml():
    try:
        import numpy
        import sklearn
        import torch
        import transformers
        return torch, transformers
    except ImportError as exc:
        raise RuntimeError("학습/추론에는 research/requirements.txt의 패키지 설치가 필요합니다.") from exc


def training_rows():
    rows = read_csv(PRIVATE / "labels.csv")
    if any(row["label"] and row["label"] not in LABELS for row in rows):
        raise ValueError("알 수 없는 라벨이 있습니다. labels.csv를 확인하세요.")
    rows = [row for row in rows if row["label"] in LABELS]
    if len(rows) < 2000:
        raise ValueError(f"직접 검수된 라벨 {len(rows)}건. 과제 최소 요건은 2,000건입니다.")
    if set(row["label"] for row in rows) != set(LABELS):
        raise ValueError("네 가지 라벨이 모두 필요합니다.")
    if len({row["comment_id"] for row in rows}) < 30:
        raise ValueError("분할을 위해 독립적인 원본 댓글 30개 이상이 필요합니다.")
    return rows


def split_rows(rows):
    from sklearn.model_selection import GroupShuffleSplit
    import re

    # A single comment may yield multiple sentences. Cross-brand copied sentences
    # are grouped as well; group by shared text if present, otherwise comment ID.
    # Union-find merges both kinds of overlap rather than choosing only one key.
    parent = list(range(len(rows)))

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[root(a)] = root(b)

    comments, texts = {}, {}
    for i, row in enumerate(rows):
        comment = row["comment_id"]
        normalized = re.sub(r"\s+", "", row["text"]).casefold()
        if comment in comments:
            union(i, comments[comment])
        if normalized in texts:
            union(i, texts[normalized])
        comments[comment], texts[normalized] = i, i
    groups = [root(i) for i in range(len(rows))]
    outer = GroupShuffleSplit(n_splits=1, test_size=.15, random_state=42)
    main_idx, test_idx = next(outer.split(rows, groups=groups))
    main = [rows[i] for i in main_idx]
    main_groups = [groups[i] for i in main_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=15 / 85, random_state=43)
    train_idx, val_idx = next(inner.split(main, groups=main_groups))
    split = {"train": [main[i] for i in train_idx],
             "validation": [main[i] for i in val_idx],
             "test": [rows[i] for i in test_idx]}
    for name, subset in split.items():
        if set(row["label"] for row in subset) != set(LABELS):
            raise ValueError(f"{name} 분할에 4종 라벨이 모두 없습니다. 더 다양하게 라벨링하세요.")
    return split


def scores(actual, predicted):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=list(LABELS), average="macro")),
        "per_class": classification_report(actual, predicted, labels=list(LABELS),
                                           output_dict=True, zero_division=0),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=list(LABELS)).tolist(),
    }


def train(epochs=3, batch_size=16):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs와 batch-size는 양수여야 합니다.")
    torch, transformers = require_ml()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from torch.utils.data import DataLoader, Dataset

    rows = training_rows()
    parts = split_rows(rows)
    output = OUTPUT / "model"
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "split_ids.json", {name: [row["sentence_id"] for row in subset]
                                          for name, subset in parts.items()})
    baseline = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=50000)
    x_train = baseline.fit_transform([r["text"] for r in parts["train"]])
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
    classifier.fit(x_train, [r["label"] for r in parts["train"]])
    baseline_result = scores([r["label"] for r in parts["test"]],
                             classifier.predict(baseline.transform(
                                 [r["text"] for r in parts["test"]])))
    save_json(output / "baseline_test_metrics.json", baseline_result)

    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=4, id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    class RowsDataset(Dataset):
        def __init__(self, subset):
            self.rows = subset

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            tokens = tokenizer(row["text"], truncation=True, max_length=MAX_LENGTH)
            tokens["labels"] = LABELS.index(row["label"])
            return tokens

    collator = transformers.DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(RowsDataset(parts["train"]), batch_size=batch_size,
                              shuffle=True, collate_fn=collator)
    def evaluate(subset):
        model.eval()
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(subset), batch_size):
                batch = tokenizer([r["text"] for r in subset[start:start + batch_size]],
                                  truncation=True, padding=True, max_length=MAX_LENGTH,
                                  return_tensors="pt")
                logits = model(**{key: val.to(device) for key, val in batch.items()}).logits
                predictions.extend(LABELS[i] for i in logits.argmax(dim=-1).tolist())
        return scores([r["label"] for r in subset], predictions)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best = -1
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            output_batch = model(**{key: value.to(device) for key, value in batch.items()})
            output_batch.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(output_batch.loss.item())
        metric = evaluate(parts["validation"])
        history.append({"epoch": epoch + 1, "training_loss": sum(losses) / len(losses),
                        "validation_macro_f1": metric["macro_f1"]})
        print(f"epoch {epoch+1}: validation Macro-F1 = {metric['macro_f1']:.4f}")
        if metric["macro_f1"] > best:
            best = metric["macro_f1"]
            model.save_pretrained(output / "best")
            tokenizer.save_pretrained(output / "best")
    # Do not evaluate test until the model checkpoint has been selected by validation.
    model = transformers.AutoModelForSequenceClassification.from_pretrained(output / "best").to(device)
    test_result = evaluate(parts["test"])
    test_result["by_brand"] = {}
    for brand in BRANDS:
        subset = [r for r in parts["test"] if r["brand"] == brand]
        if subset:
            test_result["by_brand"][brand] = evaluate(subset)
    save_json(output / "koelectra_test_metrics.json", test_result)
    save_json(output / "training.json", {"base_model": MODEL_NAME, "device": str(device),
                                         "seed": 42, "split_sizes": {k: len(v) for k, v in parts.items()},
                                         "history": history})
    print("테스트 Macro-F1: baseline", round(baseline_result["macro_f1"], 4),
          "/ KoELECTRA", round(test_result["macro_f1"], 4))


def _has_keyword(lower, keyword):
    # "~" marks short Latin keywords that must stand alone ("as" must not match "case").
    if keyword.startswith("~"):
        return re.search(rf"(?<![a-z]){re.escape(keyword[1:])}(?![a-z])", lower) is not None
    return keyword in lower


def topic(text):
    lower = text.casefold()
    found = [name for name, keywords in TOPICS.items()
             if any(_has_keyword(lower, keyword) for keyword in keywords)]
    return "|".join(found) if found else "기타"


def predict(batch_size=32):
    torch, transformers = require_ml()
    # 수업 KoELECTRA 코드(koelectra_course/)로 학습한 모델을 우선 사용한다.
    path = OUTPUT / "model" / "koelectra-fold-iphone"
    if not path.exists():
        path = OUTPUT / "model" / "best"
    if not path.exists():
        raise FileNotFoundError(f"{path} 학습 모델이 없습니다. "
                                "python koelectra_course/KOELECTRA-Finetune-FoldIphone.py 를 먼저 실행하세요.")
    print("사용 모델:", path)
    rows = read_csv(PRIVATE / "clean.csv")
    if not rows:
        raise ValueError("추론할 정제 문장이 없습니다.")
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            batch = tokenizer([r["text"] for r in chunk], truncation=True, padding=True,
                              max_length=MAX_LENGTH, return_tensors="pt")
            prob = model(**{key: value.to(device) for key, value in batch.items()}).logits.softmax(-1)
            conf, indices = prob.max(-1)
            for row, index, confidence in zip(chunk, indices.tolist(), conf.tolist()):
                predictions.append({**row, "prediction": LABELS[index],
                                    "confidence": round(confidence, 4), "topic": topic(row["text"])})
    write_csv(PRIVATE / "predictions.csv", predictions, PRED_FIELDS)
    print(f"전체 {len(predictions)}개 문장 추론 완료.")


def compare():
    rows = read_csv(PRIVATE / "predictions.csv")
    if not rows:
        raise ValueError("예측 결과가 없습니다.")
    grouped = Counter()
    overall = Counter()
    for row in rows:
        overall[(row["brand"], "전체(수집 문장)", row["prediction"])] += 1
        if row["prediction"] != "관계없음":
            overall[(row["brand"], "전체(관련 문장)", row["prediction"])] += 1
        for topic_name in row["topic"].split("|"):
            grouped[(row["brand"], topic_name, row["prediction"])] += 1
    grouped.update(overall)
    summary = []
    for (brand, topic_name, sentiment), count in sorted(grouped.items()):
        # Denominator is the total sentiment counts for this brand/topic.
        total = sum(n for (b, t, _), n in grouped.items() if b == brand and t == topic_name)
        summary.append({"brand": brand, "topic": topic_name, "sentiment": sentiment,
                        "count": count, "percent": round(count / total * 100, 2)})
    write_csv(OUTPUT / "comparison.csv", summary,
              ["brand", "topic", "sentiment", "count", "percent"])
    print("비교표:", OUTPUT / "comparison.csv")
    print("주의: 다중 주제 문장은 여러 주제에 중복 포함되며 전체 이용자 만족도를 의미하지 않습니다.")