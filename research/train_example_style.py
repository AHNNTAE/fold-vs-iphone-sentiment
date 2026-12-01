"""Step-by-step KoELECTRA training for reviewed Fold/iPhone comments.

Run from the project root: python -m research.train_example_style
This is independent code styled like a classroom training example. It does not
modify the course source file. Collection, cleaning and manual review come first.
"""
import argparse
import random
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .common import BRANDS, LABELS, OUTPUT, save_json
from .model import MAX_LENGTH, MODEL_NAME, scores, split_rows, training_rows


def make_loader(rows, tokenizer, batch_size, shuffle=False):
    """Encode only the requested split, keeping text and labels aligned."""
    encoded = tokenizer(
        [row["text"] for row in rows],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    targets = torch.tensor([LABELS.index(row["label"]) for row in rows], dtype=torch.long)
    dataset = TensorDataset(encoded["input_ids"], targets, encoded["attention_mask"])
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=sampler, batch_size=batch_size)


def evaluate(network, loader, device):
    """Evaluate on the loader passed in (never on the training loader by mistake)."""
    network.eval()
    actual, predicted = [], []
    with torch.inference_mode():
        for ids, labels, masks in loader:
            logits = network(input_ids=ids.to(device), attention_mask=masks.to(device)).logits
            actual.extend(LABELS[i] for i in labels.tolist())
            predicted.extend(LABELS[i] for i in logits.argmax(dim=-1).cpu().tolist())
    return scores(actual, predicted)


def run(epochs=3, batch_size=16):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs와 batch-size는 양수여야 합니다.")

    # 0. 장치와 시드 설정
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== 0. 사용하는 장치 ===")
    print(device)

    # 1. 본인이 검수한 4종 라벨 읽기 (최소 2,000개)
    rows = training_rows()
    frame = pd.DataFrame(rows)
    print("\n=== 1. 직접 검수한 데이터 확인 ===")
    print(frame[["brand", "text", "label"]].head(3).to_string(index=False))
    print("검수 완료 문장:", len(frame))
    print("제품별:", frame["brand"].value_counts().to_dict())
    print("라벨별:", frame["label"].value_counts().to_dict())

    # 2. 원본 댓글 및 동일 문장은 같은 분할에 두어 데이터 누출 방지
    parts = split_rows(rows)
    print("\n=== 2. 학습 / 검증 / 테스트 분할 ===")
    for name, subset in parts.items():
        print(f"{name}: {len(subset)}개, 라벨 {dict(Counter(r['label'] for r in subset))}")

    # 이미 학습한 체크포인트를 실수로 덮어쓰지 않음.
    output = OUTPUT / "model"
    best_dir = output / "best"
    if best_dir.exists():
        raise FileExistsError(f"{best_dir}가 이미 있습니다. 기존 모델을 보존한 후 다시 시도하세요.")

    # 3. KoELECTRA 토큰화 및 DataLoader
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = make_loader(parts["train"], tokenizer, batch_size, shuffle=True)
    valid_loader = make_loader(parts["validation"], tokenizer, batch_size)
    test_loader = make_loader(parts["test"], tokenizer, batch_size)
    example = tokenizer(parts["train"][0]["text"], truncation=True, max_length=MAX_LENGTH)
    print("\n=== 3. 토큰 예시 ===")
    print("문장:", parts["train"][0]["text"][:80])
    print("input_ids:", example["input_ids"][:30])
    print("attention_mask:", example["attention_mask"][:30])

    # 4. 분류 모델과 최적화 방법 (4개 라벨)
    network = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
    ).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-5)
    steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, steps // 10), num_training_steps=steps
    )
    print("\n=== 4. 모델 준비 ===")
    print(MODEL_NAME, "/ 라벨", list(LABELS))

    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "split_ids.json", {
        name: [row["sentence_id"] for row in subset] for name, subset in parts.items()
    })

    # 5. 학습하고 매 epoch마다 '검증 데이터'로 모델을 선택
    print("\n=== 5. 학습 및 검증 ===")
    best_f1 = -1.0
    history = []
    for epoch in range(epochs):
        network.train()
        losses, train_true, train_pred = [], [], []
        for ids, labels, masks in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            ids, labels, masks = ids.to(device), labels.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            result = network(input_ids=ids, attention_mask=masks, labels=labels)
            result.loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(result.loss.item())
            train_true.extend(labels.cpu().tolist())
            train_pred.extend(result.logits.detach().argmax(dim=-1).cpu().tolist())

        train_accuracy = float(np.mean(np.array(train_true) == np.array(train_pred)))
        validation = evaluate(network, valid_loader, device)
        record = {
            "epoch": epoch + 1,
            "training_loss": float(np.mean(losses)),
            "training_accuracy_during_epoch": train_accuracy,
            "validation_accuracy": validation["accuracy"],
            "validation_macro_f1": validation["macro_f1"],
        }
        history.append(record)
        print(f"Epoch {epoch + 1}: loss={record['training_loss']:.4f}, "
              f"train ACC={train_accuracy:.4f}, "
              f"valid ACC={validation['accuracy']:.4f}, "
              f"valid Macro-F1={validation['macro_f1']:.4f}")
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            network.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    # 6. 선택된 모델을 테스트 데이터로 단 한 번 최종 평가
    print("\n=== 6. 최종 테스트 ===")
    selected = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    result = evaluate(selected, test_loader, device)
    result["by_brand"] = {}
    for brand in BRANDS:
        subset = [row for row in parts["test"] if row["brand"] == brand]
        if subset:
            loader = make_loader(subset, tokenizer, batch_size)
            result["by_brand"][brand] = evaluate(selected, loader, device)
    save_json(output / "koelectra_test_metrics.json", result)
    save_json(output / "training.json", {
        "base_model": MODEL_NAME,
        "device": str(device),
        "seed": 42,
        "split_sizes": {name: len(subset) for name, subset in parts.items()},
        "history": history,
    })
    print(f"테스트 ACC: {result['accuracy']:.4f} / Macro-F1: {result['macro_f1']:.4f}")
    print("모델 저장:", best_dir)
    print("테스트 결과:", output / "koelectra_test_metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="예시 코드 형식의 폴드·아이폰 KoELECTRA 학습")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    options = parser.parse_args()
    run(options.epochs, options.batch_size)