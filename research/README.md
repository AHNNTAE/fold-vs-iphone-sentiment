# 갤럭시 Z 폴드 · 아이폰 한국어 이용자 반응 분석

갤럭시 Z 폴드(폴더블)와 아이폰(일반형) 리뷰 영상의 공개 YouTube 댓글을 직접 수집해 KoELECTRA로 긍정/부정/중립/관계없음 문장을 분류하는 **Python CLI 프로젝트**입니다. 이 저장소에는 수집한 댓글이나 학습 결과가 포함되어 있지 않습니다. YouTube Data API 접근 권한 및 충분한 한국어 댓글이 있어야 5만 건을 달성할 수 있습니다. 제품 형태가 다른 만큼 단순한 우열 비교가 아니라 사용 경험의 차이와 개선 요구를 살핍니다.

## 준비

- Python 3.10 이상 권장 (학습 환경은 PyTorch가 지원하는 Python 버전 사용)
- Google Cloud Console에서 YouTube Data API v3를 사용할 수 있는 API 키를 준비합니다. Google AI Plus/Pro 구독은 YouTube Data API 키/할당량을 대신하지 않습니다. **기존 키가 노출되었다면 먼저 폐기하고 새 키를 발급하세요.**
- 의존성은 `requirements.txt` 참고. 수집·정제·검수는 표준 라이브러리로 실행 가능. 그림/학습 기능에는 `matplotlib`, `scikit-learn`, `torch`, `transformers` 등이 필요합니다.
- 명령은 `research` 폴더가 들어 있는 프로젝트 루트에서 실행합니다. Windows/PyCharm에서는 프로젝트 루트에서 PowerShell 터미널을 열고 `python -m research.cli --help`를 입력합니다. (Windows의 `python3` 명령이 실제 Python을 실행하지 않을 수 있습니다.)

## Windows / PyCharm에서 처음 실행

화면 예시처럼 프로젝트에 `research` 폴더가 보이고 PowerShell 위치가 프로젝트 루트라면, 순서대로 실행합니다.

```powershell
# 1. Python이 맞는지 확인하고 명령 목록 보기
python --version
python -m research.cli --help

# 2. EDA와 KoELECTRA 학습 의존성 설치
python -m pip install -r research/requirements.txt
```

API 키를 채팅·소스코드·스크린샷·명령 프롬프트 기록에 넣지 마세요. 현재 PowerShell 세션에서만 사용할 환경변수를 아래와 같이 **마스킹 입력**으로 설정합니다. 입력한 키는 화면에 표시되지 않으며, PowerShell을 닫으면 환경변수 설정은 사라집니다.

```powershell
$secureKey = Read-Host "새 YouTube API 키 입력" -AsSecureString
$env:YOUTUBE_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
Remove-Variable secureKey
python -c "import os; print('설정됨' if os.getenv('YOUTUBE_API_KEY') else '미설정')"
```

`설정됨`이 출력되면 다음 순서로 실행합니다. 첫 수집은 반드시 소량으로 진행합니다.

```powershell
# 3. 시험 수집 (제품별 최대 500개, 영상 최대 20개, 영상당 최대 200개)
python -m research.cli collect --per-brand 500 --max-videos 20

# 4. 정제하고 수집량/특성을 확인
python -m research.cli prepare
python -m research.cli status
python -m research.cli eda
```

수집 목표에 도달하지 못하면 `data/fold-iphone/private/raw_comments.jsonl`의 실제 건수를 확인한 뒤, 허용된 한국어 영상 ID를 보충하여 수집합니다. API 키 오류·할당량 초과가 나면 반복 재시도하지 말고 Google Cloud Console 설정과 오류 메시지를 확인하세요.

## 사용 순서

```powershell
# 먼저 제품별 소규모 수집: quota와 확보 가능량을 확인
python -m research.cli collect --per-brand 500 --max-videos 20
python -m research.cli prepare
python -m research.cli status
python -m research.cli eda

# 이미 소량 수집했다면 영상당 200개로 제한해 여러 영상에서 이어서 수집
python -m research.cli collect --per-brand 2000 --max-videos 40 --per-video-limit 200
python -m research.cli prepare
python -m research.cli status

# 시험 수집의 정제 비율을 보고 원본 목표치를 조정합니다. 아래 35,000개는 예시 상한입니다.
python -m research.cli collect --per-brand 35000 --max-videos 500 --per-video-limit 200
python -m research.cli prepare
python -m research.cli status
python -m research.cli eda

# 골고루 뽑은 문장 3,000개에 직접 라벨 부여 (최소 2,000개)
python -m research.cli sample --count 3000

# (선택) Gems/GPTs 1차 라벨: 500건씩 나눈 CSV와 지침(prompt.txt) 생성
python -m research.cli export-ai --batch-size 500
#   → Gem 지침에 data/fold-iphone/private/ai_batches/prompt.txt 붙여넣기
#   → batch_001.csv 첨부 → 결과(sentence_id,ai_label)를 gem_001.csv 등으로 저장
python -m research.cli import-ai data/fold-iphone/private/ai_batches/gem_001.csv data/fold-iphone/private/ai_batches/gem_002.csv

# 본인이 한 건씩 확인해 확정 (AI 제안이 맞으면 Enter, 틀리면 번호)
python -m research.cli review
python -m research.cli audit      # 확정 건수 + AI 제안과 본인 라벨의 일치율
python -m research.cli eda        # 검수 라벨 분포 그림이 추가됨

# GPU가 있으면 학습 권장. 수업 예시처럼 단계별로 보이는 독립 학습 코드
python -m research.train_example_style --epochs 3 --batch-size 16
python -m research.cli predict
python -m research.cli compare
```

`research/train_example_style.py`는 제공한 수업 코드의 **단계별 실행 형식**을 따르는 별도 파일입니다. 수업 소스 파일을 수정하거나 그대로 복사하지 않습니다. 이전 코드의 영화 리뷰 TSV 대신 본인이 직접 검수한 `data/fold-iphone/private/labels.csv`를 읽고, 긍정/부정/중립/관계없음의 **4종 라벨**로 학습합니다. 최소 2,000건 검수 전에는 학습을 시작할 수 없습니다. 같은 댓글에서 나온 문장과 동일 문장은 학습·검증·테스트 간에 겹치지 않으며, 검증에는 학습 데이터가 아닌 검증 데이터가 쓰입니다. `research/train_example_style.py`와 기존 `python -m research.cli train`은 **대체 실행 방법**이므로 둘 중 하나만 사용하세요. 모델이 이미 `data/fold-iphone/output/model/best`에 있으면 새 파일은 덮어쓰지 않고 멈춥니다.

**AI 1차 라벨 규칙**: `import-ai`는 AI 결과를 `ai_label` 열에만 저장하고, 학습에 쓰이는 `label` 열은 `review`에서 본인이 확인한 건만 채워집니다. 따라서 AI 결과를 확인 없이 학습에 넣을 수 없습니다. `audit`가 출력하는 **AI–본인 일치율과 수정 유형**(예: AI 중립→본인 부정)은 보고서의 라벨링 품질 근거로 쓰세요. Gem은 숫자(1~4)나 영어(positive 등)로 답해도 자동으로 4종 라벨로 변환되며, 해석할 수 없는 값은 건수만 보고하고 버립니다.

`sample`은 기존 검수 파일을 덮어쓰지 않습니다. `review`에서 `1=긍정, 2=부정, 3=중립, 4=관계없음, s=건너뛰기, q=종료`를 입력합니다. 검수는 입력 직후 `data/fold-iphone/private/labels.csv`에 저장되어 재개됩니다. 외부 도구가 1차 라벨링한 경우에도 이 화면에서 **각 건을 본인이 확인**하고 확정하세요. 이 프로젝트는 AI 라벨을 자동 승인하지 않습니다.

기본 수집 키워드는 갤럭시 Z 폴드/아이폰 한국어 사용 후기입니다. 자동 검색에서는 제목에 해당 제품이 나타나며 경쟁 제품의 모델명이 없는 영상만 선택합니다. 영상 제목과 내용을 직접 검수해 실제 리뷰 영상인지 확인하세요. 새로 저장하는 댓글은 기본적으로 한 영상당 최대 200개까지입니다. **이미 수집한 영상에 200개를 초과하는 댓글이 있어도 삭제하지 않고 다음 영상으로 넘어갑니다.** `--max-videos`는 검색할 영상 개수의 상한이며 댓글 수를 보장하지 않습니다. 수집 대상 영상 ID를 직접 통제하려면 `--videos-file research/videos.json`을 쓰세요:

```json
{"FOLD": ["YouTube_video_ID"], "IPHONE": ["YouTube_video_ID"]}
```

이 경우 자동 영상 검색을 생략하므로 입력한 영상이 해당 제품의 단독 리뷰인지 직접 확인해야 합니다. `--after 2025-01-01T00:00:00Z --before 2025-12-31T23:59:59Z`로 댓글 작성 기간을 제한할 수 있습니다. 검색으로 찾은 영상은 `data/fold-iphone/private/video_manifest.json`에 저장되어 재실행에 사용됩니다. 영상 모집단을 바꿀 때는 데이터를 섞지 말고 별도 실험 폴더로 분리하세요.

## 생성 파일

| 경로 | 내용 |
|---|---|
| `data/fold-iphone/private/raw_comments.jsonl` | 원본 댓글 텍스트·댓글 ID·영상 ID·작성일·제품 |
| `data/fold-iphone/private/video_manifest.json` | 검색으로 선정된 영상 ID |
| `data/fold-iphone/private/clean.csv` | 정제된 문장(원본 댓글 ID 유지) |
| `data/fold-iphone/private/labels.csv` | 직접 검수한 감성 라벨 |
| `data/fold-iphone/private/predictions.csv` | 전체 문장 예측과 주제 분류 |
| `data/fold-iphone/private/prepare_stats.json` | 정제 단계별 제외 문장 수(짧음/비한국어, 다른 제품 언급, 중복) |
| `data/fold-iphone/private/ai_batches/` | Gem용 지침(prompt.txt)과 분할 CSV, AI 결과 CSV |
| `data/fold-iphone/output/eda_stats.json` | 제품별 원본·정제 건수, 보존율, 문장 길이 사분위수, 댓글당 문장 수, 영상별 집중도, 월별 건수, 제외 사유 |
| `data/fold-iphone/output/eda_lengths_counts.png` | 문장 길이 히스토그램·상자그림, 원본 대비 보존 댓글 |
| `data/fold-iphone/output/eda_monthly.png` | 월별 수집 문장 수 |
| `data/fold-iphone/output/eda_video_concentration.png` | 상위 영상이 데이터에서 차지하는 누적 비율(특정 영상 쏠림 확인) |
| `data/fold-iphone/output/eda_top_words.png`, `eda_words.csv` | 제품별 빈출 단어와 상대적으로 특징적인 단어(log-odds) |
| `data/fold-iphone/output/eda_labels.png` | 직접 검수한 라벨의 제품별 분포(검수 시작 후) |
| `data/fold-iphone/output/model/` | 학습한 모델, 검증·테스트 지표 |
| `data/fold-iphone/output/comparison.csv` | 제품별·주제별 예측 집계 |

`data/fold-iphone/private`와 `data/fold-iphone/output/model`은 `.gitignore`로 제외됩니다. 이전 게임 자료(`data/private`)와 갤럭시 전체 자료(`data/phone`)는 건드리지 않으며 폴드 자료와 합치지 않습니다. 이용약관 및 개인정보/저작권을 확인한 후 허용된 자료만 공개하세요. 공개 보고서에는 수집 기준·각 단계 건수·누락률·모델 성능·한계를 포함합니다.

## 주의

- **API 할당량**: 기본 일일 할당량은 10,000 units입니다. 영상 검색(`search.list`)은 호출당 100 units, 댓글 100개(`commentThreads.list`)는 1 unit입니다. 끝까지 검색한 검색어는 `video_manifest.json`의 `_exhausted_queries`에 기록되어 재실행 시 다시 검색하지 않습니다. 영상이 부족하면 `collect.py`의 `QUERIES`에 검색어를 추가하거나 `--videos-file`을 쓰세요.
- `--after`를 주면 댓글을 최신순으로 받다가 기준일보다 오래된 댓글이 나오는 즉시 해당 영상을 끝냅니다(할당량 절약).
- 빈출 단어는 공백 기준 토큰에서 조사 일부만 떼어낸 간단한 방법입니다. 형태소 분석이 필요하면 보고서에 한계로 적거나 별도로 보완하세요.
- 댓글 수집과 검색은 YouTube 공식 API만 사용합니다. 접근 제한을 우회하지 않습니다. API 오류나 일일 할당량 소진 시 작업이 중단되며 기존 파일은 보존됩니다.
- `prepare`는 문장 단위로 나누지만, 같은 댓글에서 나온 문장은 그룹으로 묶어 학습/검증/테스트에 분할합니다. 폴드 영상에서 갤럭시 S·플립이나 아이폰만 명시된 문장, 아이폰 영상에서 갤럭시만 명시된 문장, 두 제품을 함께 언급하는 문장은 단일 제품 평가에서 제외합니다. 실제 비교 문장을 사람이 표본 검수해 제외 정책을 확인하세요. 5만 건 충족 여부는 `status` 출력에서 **각 제품별 정제 후 고유 댓글 25,000건 이상인지** 확인하세요. 원본 5만 건을 수집해도 정제 후 5만 건이 남는 것은 아닙니다. 시험 수집 결과에 따라 `--per-brand` 목표치를 늘리세요.
- 한국어 판별은 한글 포함 여부를 이용한 간단한 규칙입니다. 제품별로 표본을 검수해야 합니다.
- 관계없음은 제품 사용 경험·평가와 무관한 문장입니다. 중립은 관련 사실/질문입니다. 영상 편집·촬영 장비·광고성 댓글은 연구 범위 밖으로 정의해 일관되게 검수하세요.
- `compare`의 수치는 수집한 온라인 반응과 모델 예측에 관한 것이지 전체 이용자 여론이 아닙니다. 폴더블과 일반형 제품의 차이, 가격대·영상·기간·플랫폼 구성으로 인한 편향을 보고서에 명시하세요.
- 수업 시간에 작성한 KoELECTRA 소스코드를 수정하지 않습니다. 이 프로젝트는 독립적인 학습 코드입니다.