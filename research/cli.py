"""Run with python3 -m research.cli COMMAND."""
import argparse

from . import analysis, collect, eda, labels, model, prepare, report, status


def main():
    parser = argparse.ArgumentParser(description="갤럭시 Z 폴드 / 아이폰 한국어 댓글 분석 파이프라인")
    commands = parser.add_subparsers(dest="command", required=True)
    crawl = commands.add_parser("collect", help="YouTube 공개 댓글 수집")
    crawl.add_argument("--per-brand", type=int, default=500)
    crawl.add_argument("--max-videos", type=int, default=20)
    crawl.add_argument("--per-video-limit", type=int, default=200,
                       help="한 영상에서 가져올 고유 댓글 상한 (기본 200)")
    crawl.add_argument("--videos-file", help="브랜드별 YouTube video ID JSON")
    crawl.add_argument("--after", help="댓글 기간 시작 ISO 8601 (UTC 권장)")
    crawl.add_argument("--before", help="댓글 기간 끝 ISO 8601 (UTC 권장)")
    commands.add_parser("prepare", help="댓글 정제 및 문장 분리")
    commands.add_parser("eda", help="기초통계 및 그림")
    commands.add_parser("status", help="제품별 원본·정제 후 고유 댓글 수 확인")
    sampled = commands.add_parser("sample", help="라벨링용 표본 추출")
    sampled.add_argument("--count", type=int, default=3000)
    exported = commands.add_parser("export-ai", help="Gems/GPTs 1차 라벨용 CSV 분할 저장")
    exported.add_argument("--batch-size", type=int, default=500)
    imported = commands.add_parser("import-ai", help="Gems/GPTs 1차 라벨 결과 가져오기 (ai_label에만 저장)")
    imported.add_argument("files", nargs="+", help="sentence_id,ai_label 열이 있는 CSV")
    commands.add_parser("review", help="직접 라벨 검수")
    commands.add_parser("audit", help="라벨 건수 확인")
    reset = commands.add_parser("reset-review", help="지정 번호부터 확정 라벨 비우기 (다시 검수)")
    reset.add_argument("--start", type=int, required=True, help="review 화면의 번호 (예: 1892)")
    commands.add_parser("dataset", help="검수 라벨로 train/validation/test 데이터셋 저장")
    commands.add_parser("report", help="README.md(보고서)의 라벨링 현황 표 갱신")
    trained = commands.add_parser("train", help="KoELECTRA 훈련 및 평가")
    trained.add_argument("--epochs", type=int, default=3)
    trained.add_argument("--batch-size", type=int, default=16)
    inference = commands.add_parser("predict", help="정제 문장 전체 추론")
    inference.add_argument("--batch-size", type=int, default=32)
    commands.add_parser("compare", help="제품별·주제별 집계")
    commands.add_parser("analyze", help="학습 데이터 EDA + 결과 분석 그림 (주제·월·영상·키워드 네트워크)")
    args = parser.parse_args()
    if args.command == "collect":
        if args.per_brand < 1 or args.max_videos < 1 or args.per_video_limit < 1:
            parser.error("--per-brand, --max-videos, --per-video-limit는 양수여야 합니다.")
        collect.collect(args.per_brand, args.max_videos, args.videos_file, args.after, args.before,
                        args.per_video_limit)
    elif args.command == "prepare":
        prepare.prepare()
    elif args.command == "eda":
        eda.eda()
    elif args.command == "status":
        status.show()
    elif args.command == "sample":
        labels.sample(args.count)
    elif args.command == "export-ai":
        labels.export_ai(args.batch_size)
    elif args.command == "import-ai":
        labels.import_ai(args.files)
    elif args.command == "review":
        labels.review()
    elif args.command == "audit":
        labels.audit()
    elif args.command == "reset-review":
        labels.reset_review(args.start)
    elif args.command == "dataset":
        report.build_dataset()
    elif args.command == "report":
        report.update_report()
    elif args.command == "train":
        model.train(args.epochs, args.batch_size)
    elif args.command == "predict":
        if args.batch_size < 1:
            parser.error("--batch-size는 양수여야 합니다.")
        model.predict(args.batch_size)
    elif args.command == "compare":
        model.compare()
    elif args.command == "analyze":
        analysis.analyze()


if __name__ == "__main__":
    main()