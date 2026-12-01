# 수업 KoELECTRA 소스코드(KOELECTRA-Finetune.py)를 폴드/아이폰 4종 문장 분류에 적용한 파일
# - 원본 수업 파일은 그대로 두고, 이 사본에서 바꾼 줄에만 [변경] / [추가] 표시를 했다.
# - 실행: 프로젝트 루트에서  python koelectra_course/KOELECTRA-Finetune-FoldIphone.py
# - 먼저 python -m research.cli dataset 으로 train.txt / validation.txt / test.txt 를 만들어야 한다.
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import ElectraTokenizer, ElectraForSequenceClassification
from transformers import get_linear_schedule_with_warmup, logging
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm
import json                                     # [추가] 결과 저장
from pathlib import Path                        # [추가] 경로 처리
from sklearn.metrics import f1_score, confusion_matrix, classification_report  # [추가] 테스트 평가

# [추가] 경로 설정 (프로젝트 루트 기준)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "fold-iphone" / "private" / "dataset"
OUT_DIR = ROOT / "data" / "fold-iphone" / "output"
LABEL_NAMES = ["긍정", "부정", "중립", "관계없음"]   # [추가] 라벨 번호 0~3의 의미
# [추가] 수업 때 받은 사전학습 모델 폴더가 있으면 사용, 없으면 Hugging Face에서 내려받기
LOCAL_MODEL = Path(r"C:\Users\user\PycharmProjects\koelectra\koelectra-base-v3-discriminator")
PRETRAINED = str(LOCAL_MODEL) if LOCAL_MODEL.exists() else "monologg/koelectra-base-v3-discriminator"

#0 디바이스 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("사용하는 장치:", device)

logging.set_verbosity_error()

# [변경] 영화 리뷰 파일 1개를 무작위로 나누는 대신, 미리 나눈 train / validation 파일을 읽는다.
#        같은 댓글에서 나온 문장이 학습과 검증에 동시에 들어가지 않도록 dataset 명령에서 그룹 분할했기 때문.
train_data_path = DATA_DIR / "train.txt"
valid_data_path = DATA_DIR / "validation.txt"
dataset = pd.read_csv(train_data_path, sep='\t').dropna(axis=0)
valid_dataset = pd.read_csv(valid_data_path, sep='\t').dropna(axis=0)   # [추가]
text = list(dataset['document'].values)
label = dataset['label'].values
valid_text = list(valid_dataset['document'].values)    # [추가]
valid_label = valid_dataset['label'].values            # [추가]

num_to_print = 3
print("=== 데이터 확인 ===")
for j in range(num_to_print):
    print(f"댓글 문장 : {text[j][:20]}, \t라벨 :{label[j]} ({LABEL_NAMES[label[j]]})")   # [변경] 4종 라벨 표시
print(f"\t *학습 데이터의 수 : {len(text)} / 검증 데이터의 수 : {len(valid_text)}")    # [변경]
for k, name in enumerate(LABEL_NAMES):                                                 # [변경] 2종 → 4종
    print(f"\t *{name} 문장 수 : {list(label).count(k)}")

tokenizer = ElectraTokenizer.from_pretrained(PRETRAINED)
# [변경] max_length 256 → 128 : EDA에서 문장 길이 중앙값 21자, 대부분 100자 이하 (학습 시간 절약)
inputs = tokenizer(text, truncation=True, max_length=128, add_special_tokens=True,
                   padding="max_length")
input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]
valid_inputs_tok = tokenizer(valid_text, truncation=True, max_length=128, add_special_tokens=True,
                             padding="max_length")                                      # [추가]
print("\n=== 토큰과 결과===")
for j in range(num_to_print):
    print(f"{j+1}번째 데이터")
    print("=== 토큰 ===")
    print(input_ids[j])
    print("== 어텐션 마스크 ==")
    print(attention_mask[j])

# [변경] train_test_split 대신 미리 나눈 파일 사용
train, train_y, train_masks = input_ids, label, attention_mask
valid, valid_y, valid_masks = valid_inputs_tok["input_ids"], valid_label, valid_inputs_tok["attention_mask"]

batch_size = 32
train_inputs = torch.tensor(train)
train_labels = torch.tensor(train_y)
train_masks = torch.tensor(train_masks)
train_data = TensorDataset(train_inputs, train_labels,train_masks)
train_sampler = RandomSampler(train_data)
train_dataloader = DataLoader(train_data, sampler=train_sampler, batch_size=batch_size)

valid_inputs = torch.tensor(valid)
valid_labels = torch.tensor(valid_y)
valid_masks = torch.tensor(valid_masks)
valid_data = TensorDataset(valid_inputs, valid_labels,valid_masks)
valid_sampler = SequentialSampler(valid_data)
valid_dataloader = DataLoader(valid_data, sampler=valid_sampler, batch_size=batch_size)

# 6 . 모델 설정

model = ElectraForSequenceClassification.from_pretrained(PRETRAINED,
                                                         num_labels=4)   # [변경] 2 → 4 (긍정/부정/중립/관계없음)
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-04, eps=1e-06, betas=(0.9, 0.999))

epoch = 4
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=len(train_dataloader) * epoch)

epoch_results = []

# 7 번째 학습 진행 (중간에 학습 데이터와 검증 데이터 정확하게 계산)

for e in range(0, epoch):

    model.train()
    total_train_loss = 0

    progress_bar = tqdm(train_dataloader, desc=f"Training Epoch {e+1}", leave=False)

    for batch in progress_bar:
        batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)

        model.zero_grad()   # [추가] 이전 배치의 기울기가 누적되지 않도록 초기화
        outputs = model(batch_ids, attention_mask=batch_mask, labels=batch_label)
        loss = outputs.loss
        total_train_loss += loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        progress_bar.set_postfix({"loss": loss.item()})

    avg_train_loss = total_train_loss / len(train_dataloader)
    # === 학습종료

    # 학습 데이터에 대한 정확도 측정
    model.eval()
    progress_bar = tqdm(train_dataloader, desc=f"Evaluating Epoch {e+1}", leave=False)
    train_preds = []; train_trues = []
    for batch in progress_bar:
        batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)
        with torch.no_grad():
            outputs = model(batch_ids, attention_mask=batch_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        train_preds.extend(preds.cpu().numpy())
        train_trues.extend(batch_label.cpu().numpy())
    train_accuracy = np.sum( np.array(train_preds) == np.array(train_trues) ) / len(train_preds)
    #

    #검증 데이터에 대한 정확도측정
    # [변경] 원본은 여기서 train_dataloader를 다시 써서 '검증 정확도'가 학습 정확도와 같게 나왔다 → valid_dataloader로 수정
    progress_bar = tqdm(valid_dataloader, desc=f"Validating Epoch {e + 1}", leave=False)
    valid_preds = [];
    valid_trues = []
    total_valid_loss = 0   # [추가] 검증 loss (과적합 확인용)
    for batch in progress_bar:
        batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)
        with torch.no_grad():
            outputs = model(batch_ids, attention_mask=batch_mask, labels=batch_label)   # [변경] loss 계산용 labels 전달
        total_valid_loss += outputs.loss.item()   # [추가]
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        valid_preds.extend(preds.cpu().numpy())
        valid_trues.extend(batch_label.cpu().numpy())
    valid_accuracy = np.sum(np.array(valid_preds) == np.array(valid_trues)) / len(valid_preds)
    avg_valid_loss = total_valid_loss / len(valid_dataloader)   # [추가]
    valid_f1 = f1_score(valid_trues, valid_preds, average="macro")   # [추가] 라벨 불균형이 있어 Macro-F1도 기록
    # 검증 데이터에 대한 정확도 측정
    epoch_results.append((avg_train_loss, train_accuracy, valid_accuracy, avg_valid_loss, valid_f1))   # [변경]

print("\n ==== 학습 결과 요약 ====")
for j, (loss, t_acc, v_acc, v_loss, v_f1) in enumerate(epoch_results, start=1):   # [변경]
    print(f"Epoch: {j}, Train loss: {loss:.4f}, Train ACC: {t_acc:.4f}, "
          f"Valid loss: {v_loss:.4f}, Valid ACC: {v_acc:.4f}, Valid Macro-F1: {v_f1:.4f}")

# [추가] epoch별 결과 저장 + loss / 정확도 그래프 (보고서 필수 항목)
OUT_DIR.mkdir(parents=True, exist_ok=True)
history = pd.DataFrame(epoch_results, columns=["train_loss", "train_acc", "valid_acc", "valid_loss", "valid_macro_f1"])
history.insert(0, "epoch", range(1, len(history) + 1))
history.to_csv(OUT_DIR / "koelectra_epochs.csv", index=False, encoding="utf-8-sig")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="Train loss")
axes[0].plot(history["epoch"], history["valid_loss"], marker="o", label="Valid loss")
axes[0].set(title="Loss by epoch", xlabel="Epoch", ylabel="Loss", xticks=list(history["epoch"]))
axes[0].legend()
axes[1].plot(history["epoch"], history["train_acc"], marker="o", label="Train accuracy")
axes[1].plot(history["epoch"], history["valid_acc"], marker="o", label="Valid accuracy")
axes[1].plot(history["epoch"], history["valid_macro_f1"], marker="o", linestyle="--", label="Valid Macro-F1")
axes[1].set(title="Accuracy by epoch", xlabel="Epoch", ylabel="Score", ylim=(0, 1), xticks=list(history["epoch"]))
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "koelectra_epochs.png", dpi=160)
print("epoch 그래프 저장:", OUT_DIR / "koelectra_epochs.png")

# [추가] 학습에 쓰지 않은 테스트 데이터로 최종 성능 평가 (한 번만)
test_dataset = pd.read_csv(DATA_DIR / "test.txt", sep='\t').dropna(axis=0)
test_tok = tokenizer(list(test_dataset['document'].values), truncation=True, max_length=128,
                     add_special_tokens=True, padding="max_length")
test_data = TensorDataset(torch.tensor(test_tok["input_ids"]), torch.tensor(test_dataset['label'].values),
                          torch.tensor(test_tok["attention_mask"]))
test_dataloader = DataLoader(test_data, sampler=SequentialSampler(test_data), batch_size=batch_size)
model.eval()
test_preds = []; test_trues = []
for batch in tqdm(test_dataloader, desc="Testing", leave=False):
    batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)
    with torch.no_grad():
        logits = model(batch_ids, attention_mask=batch_mask).logits
    test_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
    test_trues.extend(batch_label.cpu().numpy())
test_result = {
    "accuracy": float(np.mean(np.array(test_preds) == np.array(test_trues))),
    "macro_f1": float(f1_score(test_trues, test_preds, average="macro")),
    "labels": LABEL_NAMES,
    "confusion_matrix": confusion_matrix(test_trues, test_preds, labels=[0, 1, 2, 3]).tolist(),
    "report": classification_report(test_trues, test_preds, labels=[0, 1, 2, 3], target_names=LABEL_NAMES,
                                    output_dict=True, zero_division=0),
}
(OUT_DIR / "koelectra_test_metrics.json").write_text(json.dumps(test_result, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
print(f"\n==== 테스트 결과: 정확도 {test_result['accuracy']:.4f}, Macro-F1 {test_result['macro_f1']:.4f} ====")
print(classification_report(test_trues, test_preds, labels=[0, 1, 2, 3], target_names=LABEL_NAMES, zero_division=0))

print("\n ===== 모델 저장 =====")
save_path = OUT_DIR / "model" / "koelectra-fold-iphone"   # [변경] 저장 폴더 이름
model.cpu()
for param in model.parameters():
    if not param.is_contiguous():
        param.data = param.data.contiguous()
model.config.id2label = {i: name for i, name in enumerate(LABEL_NAMES)}   # [추가] 예측 때 라벨 이름 사용
model.config.label2id = {name: i for i, name in enumerate(LABEL_NAMES)}   # [추가]
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)   # [추가] 전체 문장 예측(predict)에서 같은 토크나이저 사용
print("저장 위치:", save_path)
print("\n==== 종료 ======")
