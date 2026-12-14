"""Exploratory data analysis of the collected data itself (before any model)."""
import json
import math
import re
from collections import Counter, defaultdict
from statistics import mean, median, quantiles

from .common import BRANDS, LABELS, OUTPUT, PRIVATE, read_csv, save_json, write_csv

TOKEN = re.compile(r"[가-힣]+|[A-Za-z]+|\d+")
# Rough particle stripping so "배터리가"/"배터리는" count as "배터리". Heuristic only.
PARTICLE = re.compile(r"(은|는|이|가|을|를|에|의|도|로|으로|에서|에게|한테|까지|부터|보다|처럼|이랑|랑|와|과|요|네요|에요|이에요|예요)$")
STOPWORDS = set("""
그냥 진짜 정말 너무 이거 저거 그거 이건 그건 근데 그리고 하는 하고 있는 있고 있어요 있음 없는 없고 같은 같아요 같네요
이번 이제 지금 계속 하나 많이 조금 아니 그래서 그럼 그런 이런 저런 좀더 더욱 역시 되는 되고 해서 합니다 했는데 하면
ㅋㅋ ㅋㅋㅋ ㅎㅎ 영상 the and
""".split())


# Words left out of the frequent-word chart only: they carry no product meaning
# (time/filler words, YouTuber nicknames). Distinctive-word scores are unaffected.
FREQUENT_EXCLUDE = set("아직 사람 쓰고 쓰다 보고 저는 생각 리뷰 유튜브 쓰는데 사랑해 같아 두목님 만원".split())


def tokens(text):
    out = []
    for token in TOKEN.findall(text.casefold()):
        if len(token) > 2 and re.match(r"[가-힣]", token):
            token = PARTICLE.sub("", token)
        if len(token) >= 2 and token not in STOPWORDS and not token.isdigit():
            out.append(token)
    return out


def describe(values):
    if not values:
        return {}
    q1, q2, q3 = quantiles(values, n=4) if len(values) > 1 else (values[0],) * 3
    return {"mean": round(mean(values), 2), "median": median(values), "q1": q1, "q3": q3,
            "min": min(values), "max": max(values)}


def setup_font(plt):
    """Use an installed Korean font so Korean words render (Windows: Malgun Gothic)."""
    from matplotlib import font_manager
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"):
        if name in installed:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True
    print("주의: 한글 폰트를 찾지 못해 빈출 단어 그림의 한글이 깨질 수 있습니다.")
    return False


def eda(top_n=20):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("EDA 그림 생성에는 matplotlib 설치가 필요합니다.") from exc
    setup_font(plt)
    rows = read_csv(PRIVATE / "clean.csv")
    if not rows:
        raise ValueError("정제 문장이 없습니다.")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    raw_ids = defaultdict(set)
    with (PRIVATE / "raw_comments.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            raw_ids[item["brand"]].add(item["comment_id"])

    stats = {}
    word_counts = {}
    video_sizes = {}
    for brand in BRANDS:
        subset = [r for r in rows if r["brand"] == brand]
        lengths = [len(r["text"]) for r in subset]
        per_comment = Counter(r["comment_id"] for r in subset)
        per_video = Counter()
        for comment_id, video_id in {(r["comment_id"], r["video_id"]) for r in subset}:
            per_video[video_id] += 1
        sizes = sorted(per_video.values(), reverse=True)
        video_sizes[brand] = sizes
        word_counts[brand] = Counter(t for r in subset for t in tokens(r["text"]))
        raw = len(raw_ids[brand])
        stats[brand] = {
            "raw_comments": raw,
            "clean_comments": len(per_comment),
            "comment_retention_rate": round(len(per_comment) / raw, 4) if raw else 0,
            "sentences": len(subset),
            "sentences_per_comment": describe(list(per_comment.values())),
            "characters_per_sentence": describe(lengths),
            "videos": len(per_video),
            "comments_per_video": describe(sizes),
            "top_video_share": round(sizes[0] / len(per_comment), 4) if sizes else 0,
            "top10_videos_share": round(sum(sizes[:10]) / len(per_comment), 4) if sizes else 0,
            "months": dict(sorted(Counter(r["published_at"][:7] for r in subset).items())),
        }
    prepare_stats = PRIVATE / "prepare_stats.json"
    if prepare_stats.exists():
        stats["excluded_sentences"] = json.loads(prepare_stats.read_text(encoding="utf-8"))["excluded_sentences"]

    # 1. Length distribution, boxplot, retention
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    all_lengths = {b: [len(r["text"]) for r in rows if r["brand"] == b] for b in BRANDS}
    upper = min(max((max(v, default=1) for v in all_lengths.values())), 300)
    for brand in BRANDS:
        axes[0].hist(all_lengths[brand], bins=40, range=(0, upper), alpha=.55, label=brand)
    axes[0].set(title="Sentence length", xlabel="Characters", ylabel="Sentences")
    axes[0].legend()
    axes[1].boxplot([all_lengths[b] for b in BRANDS], showfliers=False)
    axes[1].set_xticks(range(1, len(BRANDS) + 1), BRANDS)
    axes[1].set(title="Sentence length (outliers hidden)", ylabel="Characters")
    x = range(len(BRANDS))
    axes[2].bar([i - .2 for i in x], [stats[b]["raw_comments"] for b in BRANDS], .4, label="Raw comments")
    axes[2].bar([i + .2 for i in x], [stats[b]["clean_comments"] for b in BRANDS], .4, label="Retained comments")
    axes[2].set_xticks(list(x), BRANDS)
    axes[2].set(title="Data retention", ylabel="Unique comments")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "eda_lengths_counts.png", dpi=160)
    plt.close(fig)

    # 2. Monthly volume
    monthly = Counter((r["brand"], r["published_at"][:7]) for r in rows)
    months = sorted({month for _, month in monthly})
    fig, ax = plt.subplots(figsize=(max(8, len(months) * .45), 4))
    for brand in BRANDS:
        ax.plot(months, [monthly[brand, m] for m in months], marker=".", label=brand)
    ax.set(title="Collected sentences by month", ylabel="Sentences")
    ax.tick_params(axis="x", rotation=70)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "eda_monthly.png", dpi=160)
    plt.close(fig)

    # 3. Video concentration: does a handful of videos dominate the data?
    fig, ax = plt.subplots(figsize=(7, 4))
    for brand in BRANDS:
        sizes = video_sizes[brand]
        total = sum(sizes) or 1
        cumulative, running = [], 0
        for size in sizes:
            running += size
            cumulative.append(running / total * 100)
        ax.plot(range(1, len(sizes) + 1), cumulative, label=brand)
    ax.set(title="Cumulative share of comments by video", xlabel="Videos (largest first)",
           ylabel="% of retained comments", ylim=(0, 101))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "eda_video_concentration.png", dpi=160)
    plt.close(fig)

    # 4. Frequent words and brand-distinctive words (smoothed log-odds ratio)
    fig, axes = plt.subplots(1, len(BRANDS), figsize=(13, 6))
    word_rows = []
    totals = {b: sum(word_counts[b].values()) or 1 for b in BRANDS}
    vocabulary = set().union(*(word_counts[b] for b in BRANDS))
    for ax, brand in zip(axes, BRANDS):
        top = [(w, c) for w, c in word_counts[brand].most_common(top_n + len(FREQUENT_EXCLUDE))
               if w not in FREQUENT_EXCLUDE][:top_n]
        ax.barh([w for w, _ in reversed(top)], [c for _, c in reversed(top)])
        ax.set(title=f"{brand} top {top_n} words", xlabel="Frequency")
        other = [b for b in BRANDS if b != brand][0]
        for word, count in top:
            word_rows.append({"brand": brand, "kind": "frequent", "word": word, "count": count, "score": ""})
        scored = []
        for word in vocabulary:
            mine, theirs = word_counts[brand][word], word_counts[other][word]
            if mine + theirs < 20:
                continue
            score = math.log((mine + 1) / (totals[brand] + len(vocabulary))) - \
                math.log((theirs + 1) / (totals[other] + len(vocabulary)))
            scored.append((score, word, mine))
        for score, word, mine in sorted(scored, reverse=True)[:top_n]:
            word_rows.append({"brand": brand, "kind": "distinctive", "word": word, "count": mine,
                              "score": round(score, 3)})
    fig.tight_layout()
    fig.savefig(OUTPUT / "eda_top_words.png", dpi=160)
    plt.close(fig)
    write_csv(OUTPUT / "eda_words.csv", word_rows, ["brand", "kind", "word", "count", "score"])

    # 5. Reviewed label distribution (only if manual review has started)
    label_path = PRIVATE / "labels.csv"
    if label_path.exists():
        done = [r for r in read_csv(label_path) if r.get("label") in LABELS]
        if done:
            counts = Counter((r["brand"], r["label"]) for r in done)
            stats["reviewed_labels"] = {b: {l: counts[b, l] for l in LABELS} for b in BRANDS}
            fig, ax = plt.subplots(figsize=(7, 4))
            for offset, brand in zip((-.2, .2), BRANDS):
                ax.bar([i + offset for i in range(len(LABELS))], [counts[brand, l] for l in LABELS],
                       .4, label=brand)
            ax.set_xticks(range(len(LABELS)), ["Positive", "Negative", "Neutral", "Irrelevant"])
            ax.set(title=f"Manually reviewed labels (n={len(done)})", ylabel="Sentences")
            ax.legend()
            fig.tight_layout()
            fig.savefig(OUTPUT / "eda_labels.png", dpi=160)
            plt.close(fig)

    save_json(OUTPUT / "eda_stats.json", stats)
    print(json.dumps({b: {k: v for k, v in stats[b].items() if k != "months"} for b in BRANDS},
                     ensure_ascii=False, indent=2))
    if "excluded_sentences" in stats:
        print("정제 단계 제외 문장:", stats["excluded_sentences"])
    print("그림/표 저장 위치:", OUTPUT)
