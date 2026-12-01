"""Offline checks: all example data here is synthetic, never research data."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import collect, eda, labels, model, prepare, status


class PipelineTest(unittest.TestCase):
    def test_cleaning_and_label_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)
            records = []
            for brand in ("FOLD", "IPHONE"):
                for index in range(1100):
                    records.append({"brand": brand, "comment_id": f"{brand}-{index}",
                                    "video_id": "sample-video", "published_at": "2026-01-01T00:00:00Z",
                                    "text": f"배터리 품질에 대한 한국어 의견 번호 {index}입니다."})
            records.append({**records[0], "text": "이미 있는 첫 번째 문장입니다."})
            with (private / "raw_comments.jsonl").open("w", encoding="utf-8") as out:
                for row in records:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            with patch.object(prepare, "PRIVATE", private), patch.object(labels, "PRIVATE", private):
                prepare.prepare()
                with (private / "clean.csv").open(encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 2201)
                with patch.object(status, "PRIVATE", private):
                    progress = status.summary()
                self.assertEqual(progress["FOLD"]["raw_comments"], 1100)
                self.assertEqual(progress["FOLD"]["source_videos"], 1)
                self.assertEqual(progress["FOLD"]["clean_comments"], 1100)
                self.assertEqual(progress["IPHONE"]["clean_comments"], 1100)
                self.assertEqual(progress["FOLD"]["remaining_clean_comments"], 23900)
                labels.sample(2000)
                with (private / "labels.csv").open(encoding="utf-8-sig") as handle:
                    sample = list(csv.DictReader(handle))
                self.assertEqual(len(sample), 2000)
                self.assertEqual(sum(r["brand"] == "FOLD" for r in sample), 1000)
                self.assertTrue(all(r["label"] == "" for r in sample))
                with self.assertRaises(FileExistsError):
                    labels.sample(2000)

    def test_collection_resumes_without_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)
            def fake_api(endpoint, params, key):
                return {"items": [{
                    "snippet": {"topLevelComment": {"id": f"{params['videoId']}-c",
                        "snippet": {"textDisplay": "배터리 성능이 정말 좋습니다.",
                                    "publishedAt": "2026-01-01T00:00:00Z"}}}}]}
            with patch.object(collect, "PRIVATE", private), patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake"}), \
                    patch.object(collect, "manifest", return_value={"FOLD": ["v1"], "IPHONE": ["v2"]}), \
                    patch.object(collect, "api", side_effect=fake_api):
                collect.collect(per_brand=1)
                collect.collect(per_brand=1)
            lines = (private / "raw_comments.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(collect.parse_date("2026-01-01").tzinfo.utcoffset(None).total_seconds(), 0)

    def test_collection_spreads_new_comments_across_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)

            def fake_api(endpoint, params, key):
                video_id = params["videoId"]
                return {"items": [
                    {"snippet": {"topLevelComment": {
                        "id": f"{video_id}-c{i}",
                        "snippet": {"textDisplay": "배터리가 좋습니다.",
                                    "publishedAt": "2026-01-01T00:00:00Z"},
                    }}}
                    for i in range(3)
                ]}

            videos = {"FOLD": ["f1", "f2"], "IPHONE": ["i1", "i2"]}
            with patch.object(collect, "PRIVATE", private), \
                    patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake"}), \
                    patch.object(collect, "manifest", return_value=videos), \
                    patch.object(collect, "api", side_effect=fake_api):
                collect.collect(per_brand=3, per_video_limit=2)
                collect.collect(per_brand=3, per_video_limit=2)
            lines = [json.loads(line) for line in
                     (private / "raw_comments.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 6)
            self.assertEqual({brand: sum(row["brand"] == brand for row in lines)
                              for brand in videos}, {"FOLD": 3, "IPHONE": 3})
            self.assertLessEqual(max(sum(row["video_id"] == video for row in lines)
                                     for video in ("f1", "f2", "i1", "i2")), 2)

    def test_topic_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            private, output = Path(directory) / "private", Path(directory) / "output"
            private.mkdir()
            rows = [
                {"sentence_id": "1", "comment_id": "c1", "brand": "FOLD", "video_id": "v1",
                 "published_at": "2026-01-01", "text": "배터리가 불만", "prediction": "부정",
                 "confidence": "0.9", "topic": model.topic("배터리가 불만")},
                {"sentence_id": "2", "comment_id": "c2", "brand": "IPHONE", "video_id": "v2",
                 "published_at": "2026-01-01", "text": "영상 편집", "prediction": "관계없음",
                 "confidence": "0.8", "topic": model.topic("영상 편집")},
            ]
            from .common import write_csv
            write_csv(private / "predictions.csv", rows, model.PRED_FIELDS)
            with patch.object(model, "PRIVATE", private), patch.object(model, "OUTPUT", output):
                model.compare()
            with (output / "comparison.csv").open(encoding="utf-8-sig") as handle:
                results = list(csv.DictReader(handle))
            self.assertTrue(any(r["brand"] == "FOLD" and r["topic"] == "전체(관련 문장)"
                                and r["sentiment"] == "부정" and r["percent"] == "100.0" for r in results))
            self.assertFalse(any(r["brand"] == "IPHONE" and r["topic"] == "전체(관련 문장)"
                                 for r in results))

    def test_comparison_sentences_not_attributed_to_one_brand(self):
        self.assertEqual(prepare.mentions("아이폰은 좋은데 갤럭시 Z 폴드는 별로"), {"FOLD", "IPHONE"})
        self.assertEqual(prepare.mentions("갤럭시 S25가 좋다"), {"OTHER_GALAXY"})
        self.assertEqual(prepare.mentions("갤럭시가 좋아요"), {"GENERIC_GALAXY"})
        self.assertEqual(prepare.mentions("배터리가 오래가요"), set())
        self.assertTrue(collect.relevant_title("FOLD", "갤럭시 Z 폴드7 한 달 후기"))
        self.assertFalse(collect.relevant_title("FOLD", "갤럭시 S25 한 달 후기"))
        self.assertFalse(collect.relevant_title("IPHONE", "아이폰과 갤럭시 Z 폴드 비교"))

    def test_fold_collection_filters_competing_products(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)
            records = [
                {"brand": "FOLD", "comment_id": "1", "video_id": "fold-video",
                 "published_at": "2026-01-01", "text": "갤럭시 Z 폴드 화면이 좋습니다."},
                {"brand": "FOLD", "comment_id": "2", "video_id": "fold-video",
                 "published_at": "2026-01-01", "text": "갤럭시 S25 배터리가 좋아요."},
                {"brand": "FOLD", "comment_id": "3", "video_id": "fold-video",
                 "published_at": "2026-01-01", "text": "아이폰 카메라가 더 좋네요."},
                {"brand": "FOLD", "comment_id": "4", "video_id": "fold-video",
                 "published_at": "2026-01-01", "text": "갤럭시 배터리가 마음에 들어요."},
                {"brand": "IPHONE", "comment_id": "5", "video_id": "iphone-video",
                 "published_at": "2026-01-01", "text": "갤럭시 화면이 더 좋네요."},
            ]
            with (private / "raw_comments.jsonl").open("w", encoding="utf-8") as out:
                for row in records:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            with patch.object(prepare, "PRIVATE", private):
                prepare.prepare()
            with (private / "clean.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({r["comment_id"] for r in rows}, {"1", "4"})

    def test_ai_prelabels_never_become_final_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)
            from .common import write_csv
            rows = [{"sentence_id": f"s{i}", "comment_id": f"c{i}", "brand": "FOLD", "video_id": "v",
                     "text": f"문장 {i}", "label": ""} for i in range(3)]
            write_csv(private / "labels.csv", rows, ["sentence_id", "comment_id", "brand", "video_id",
                                                     "text", "label"])
            write_csv(private / "gem.csv", [{"sentence_id": "s0", "ai_label": "부정"},
                                            {"sentence_id": "s1", "ai_label": "positive"},
                                            {"sentence_id": "s2", "ai_label": "모름"},
                                            {"sentence_id": "x", "ai_label": "긍정"}],
                      ["sentence_id", "ai_label"])
            with patch.object(labels, "PRIVATE", private):
                labels.export_ai(batch_size=2)
                self.assertTrue((private / "ai_batches" / "batch_002.csv").exists())
                labels.import_ai([private / "gem.csv"])
                with (private / "labels.csv").open(encoding="utf-8-sig") as handle:
                    merged = {r["sentence_id"]: r for r in csv.DictReader(handle)}
                self.assertEqual(merged["s0"]["ai_label"], "부정")
                self.assertEqual(merged["s1"]["ai_label"], "긍정")
                self.assertEqual(merged["s2"]["ai_label"], "")
                self.assertTrue(all(r["label"] == "" for r in merged.values()))
                # Enter accepts the suggestion, a number overrides it, s skips.
                with patch("builtins.input", side_effect=["", "4", "s"]):
                    labels.review()
                with (private / "labels.csv").open(encoding="utf-8-sig") as handle:
                    final = {r["sentence_id"]: r["label"] for r in csv.DictReader(handle)}
                self.assertEqual(final, {"s0": "부정", "s1": "관계없음", "s2": ""})

    def test_disabled_comments_are_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)

            def fake_api(endpoint, params, key):
                if params["videoId"] == "off":
                    raise RuntimeError("YouTube API commentThreads: HTTP 403 reason=commentsDisabled {...}")
                return {"items": [{"snippet": {"topLevelComment": {"id": params["videoId"] + "-c",
                        "snippet": {"textDisplay": "화면이 좋아요.", "publishedAt": "2026-01-01T00:00:00Z"}}}}]}
            with patch.object(collect, "PRIVATE", private), patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake"}), \
                    patch.object(collect, "manifest", return_value={"FOLD": ["off", "on"], "IPHONE": ["on2"]}), \
                    patch.object(collect, "api", side_effect=fake_api):
                collect.collect(per_brand=5)
            self.assertEqual(len((private / "raw_comments.jsonl").read_text(encoding="utf-8").splitlines()), 2)

    def test_keyword_boundaries_and_new_models(self):
        self.assertEqual(model.topic("케이스가 예뻐요"), "기타")
        self.assertEqual(model.topic("AS 받으러 갔어요"), "서비스·수리")
        self.assertEqual(model.topic("컬렉션 영상"), "기타")
        self.assertTrue(collect.relevant_title("FOLD", "폴드8 한 달 사용기"))

    def test_manifest_skips_exhausted_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)
            calls = []

            def fake_api(endpoint, params, key):
                calls.append(params["q"])
                return {"items": []}
            with patch.object(collect, "PRIVATE", private), patch.object(collect, "api", side_effect=fake_api):
                collect.manifest("k", 5, None)
                first = len(calls)
                collect.manifest("k", 5, None)
            self.assertEqual(first, sum(len(q) for q in collect.QUERIES.values()))
            self.assertEqual(len(calls), first)

    def test_eda_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            private, output = Path(directory) / "private", Path(directory) / "output"
            private.mkdir()
            with (private / "raw_comments.jsonl").open("w", encoding="utf-8") as out:
                for brand, word in (("FOLD", "주름이"), ("IPHONE", "카메라가")):
                    for i in range(60):
                        out.write(json.dumps({"brand": brand, "comment_id": f"{brand}{i}",
                                              "video_id": f"v{i % 3}", "published_at": "2026-0%d-01" % (1 + i % 3),
                                              "text": f"{word} 신경 쓰여요 {i}번째 의견입니다."},
                                             ensure_ascii=False) + "\n")
            with patch.object(prepare, "PRIVATE", private):
                prepare.prepare()
            with patch.object(eda, "PRIVATE", private), patch.object(eda, "OUTPUT", output):
                eda.eda()
            stats = json.loads((output / "eda_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["FOLD"]["clean_comments"], 60)
            self.assertEqual(stats["FOLD"]["videos"], 3)
            for name in ("eda_lengths_counts.png", "eda_monthly.png", "eda_video_concentration.png",
                         "eda_top_words.png", "eda_words.csv"):
                self.assertTrue((output / name).exists(), name)
            words = (output / "eda_words.csv").read_text(encoding="utf-8-sig")
            self.assertIn("FOLD,distinctive,주름", words)


if __name__ == "__main__":
    unittest.main()