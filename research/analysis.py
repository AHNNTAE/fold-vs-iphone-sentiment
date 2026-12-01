"""Training-data EDA and result analysis (figures + numbers for the report).

Run:  python -m research.cli analyze
Needs: labels.csv (reviewed), predictions.csv (python -m research.cli predict).
Methods are deliberately simple so they can be explained:
  * proportions by brand / topic / month / video (counting)
  * keyword co-occurrence network: words that appear in the same sentence are linked.
"""
import json
from collections import Counter
from itertools import combinations

from .common import BRANDS, LABELS, OUTPUT, PRIVATE, read_csv, save_json
from .eda import setup_font, tokens
from .model import TOPICS, topic

SENTIMENTS = ("긍정", "부정", "중립")
COLORS = {"FOLD": "#3b6fb6", "IPHONE": "#e07b39"}
LABEL_COLORS = {"긍정": "#2e9d5b", "부정": "#d1495b", "중립": "#8d99ae", "관계없음": "#c9c9c9"}
# Words that only name the product/brand or carry no meaning on their own (network only)
NETWORK_STOP = set("""
폴드 아이폰 갤럭시 삼성 애플 프로 울트라 폴드8 폴드7 갤폴드 폰 핸드폰 휴대폰 스마트폰 이번 이거 진짜 그냥 너무 근데
정말 완전 제일 많이 하나 이번엔 이제 지금 아직 생각 사람 저는 나는 내가 제가 하는 있는 있어서 없어서 같은 같아요
보고 보니 쓰고 쓰는 쓰다가 사용 사용중 영상 리뷰 형님 미니님 두목님 보겸님 주연님 테크몽 티노님 이건 그거 저거 어떤 좋은
좋아요 좋네요 좋고 좋다 좋음 정도 부분 느낌 그래도 그리고 그래서 하지만 다만 무슨 이런 저런 그런 일반 기본
같아 같은데 거의 그래 에서 있는데 저도 쓰는데 쓰다 없음 때문 솔직히 확실히 이유 다시 바로 처음 사고 사서 살까 사야
좋아 좋은데 아니 아니라 있음 없는 없고 모르겠 해서 하고 하면 되는 되고 그게 이게 저게 뭔가 계속 조금 약간 엄청
""".split())


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_font(plt)
    return plt


def share(counter, keys):
    total = sum(counter[k] for k in keys) or 1
    return {k: round(counter[k] / total * 100, 1) for k in keys}


# ---------------------------------------------------------------- training data EDA
def training_eda(plt):
    rows = [r for r in read_csv(PRIVATE / "labels.csv") if r["label"] in LABELS]
    stats = {"reviewed": len(rows)}
    by_brand = {b: Counter(r["label"] for r in rows if r["brand"] == b) for b in BRANDS}
    stats["labels_by_brand"] = {b: dict(by_brand[b]) for b in BRANDS}
    stats["label_share_by_brand"] = {b: share(by_brand[b], LABELS) for b in BRANDS}

    # 1) label distribution + length by label
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    width = .38
    for k, brand in enumerate(BRANDS):
        xs = [i + (k - .5) * width for i in range(len(LABELS))]
        values = [by_brand[brand][l] for l in LABELS]
        axes[0].bar(xs, values, width, label=brand, color=COLORS[brand])
        for x, v in zip(xs, values):
            axes[0].text(x, v + 5, str(v), ha="center", fontsize=8)
    axes[0].set_xticks(range(len(LABELS)), LABELS)
    axes[0].set(title=f"검수 라벨 분포 (n={len(rows):,})", ylabel="문장 수")
    axes[0].legend()
    lengths = {l: [len(r["text"]) for r in rows if r["label"] == l] for l in LABELS}
    axes[1].boxplot([lengths[l] for l in LABELS], showfliers=False)
    axes[1].set_xticks(range(1, len(LABELS) + 1), LABELS)
    axes[1].set(title="라벨별 문장 길이 (이상치 제외)", ylabel="글자 수")
    fig.tight_layout()
    fig.savefig(OUTPUT / "train_eda_labels.png", dpi=160)
    plt.close(fig)
    stats["median_length_by_label"] = {l: sorted(v)[len(v) // 2] for l, v in lengths.items() if v}

    # 2) label share per topic (keyword topics), per brand
    topics = [t for t in TOPICS]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    table = {}
    for ax, brand in zip(axes, BRANDS):
        counts = {t: Counter() for t in topics}
        for r in rows:
            if r["brand"] != brand:
                continue
            for t in topic(r["text"]).split("|"):
                if t in counts:
                    counts[t][r["label"]] += 1
        left = [0] * len(topics)
        for label in LABELS:
            values = [counts[t][label] / (sum(counts[t].values()) or 1) * 100 for t in topics]
            ax.barh(topics, values, left=left, color=LABEL_COLORS[label], label=label)
            left = [a + b for a, b in zip(left, values)]
        for i, t in enumerate(topics):
            ax.text(101, i, f"n={sum(counts[t].values())}", va="center", fontsize=8)
        ax.set(title=f"{brand}: 주제별 검수 라벨 비율", xlabel="%", xlim=(0, 112))
        ax.invert_yaxis()
        table[brand] = {t: dict(counts[t]) for t in topics}
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(OUTPUT / "train_eda_topics.png", dpi=160)
    plt.close(fig)
    stats["labels_by_topic"] = table

    # 3) AI first-pass vs human final label (labeling quality)
    matrix = [[sum(1 for r in rows if r.get("ai_label") == a and r["label"] == h) for h in LABELS]
              for a in LABELS]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(matrix, cmap="Blues")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, matrix[i][j], ha="center", va="center",
                    color="white" if matrix[i][j] > 300 else "black")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set(xlabel="본인 확정 라벨", ylabel="AI(Gem) 1차 라벨", title="AI 1차 라벨 vs 본인 검수")
    fig.tight_layout()
    fig.savefig(OUTPUT / "train_eda_ai_vs_human.png", dpi=160)
    plt.close(fig)
    agree = sum(matrix[i][i] for i in range(len(LABELS)))
    stats["ai_human_agreement"] = round(agree / len(rows) * 100, 1)
    stats["ai_human_matrix"] = {"rows_ai": LABELS, "cols_human": LABELS, "matrix": matrix}
    return stats


# ---------------------------------------------------------------- result analysis
def topic_sentiment(plt, rows):
    """Positive / negative share among product-related sentences (관계없음 excluded)."""
    topics = list(TOPICS)
    counts = {(b, t): Counter() for b in BRANDS for t in topics + ["전체"]}
    for r in rows:
        if r["prediction"] == "관계없음":
            continue
        counts[r["brand"], "전체"][r["prediction"]] += 1
        for t in r["topic"].split("|"):
            if t in topics:
                counts[r["brand"], t][r["prediction"]] += 1
    table = {b: {t: {"n": sum(counts[b, t].values()), **share(counts[b, t], SENTIMENTS)}
                 for t in ["전체"] + topics} for b in BRANDS}
    order = ["전체"] + sorted(topics, key=lambda t: -(table["FOLD"][t]["n"] + table["IPHONE"][t]["n"]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    height = .38
    for ax, sentiment in zip(axes, ("부정", "긍정")):
        for k, brand in enumerate(BRANDS):
            ys = [i + (k - .5) * height for i in range(len(order))]
            values = [table[brand][t][sentiment] for t in order]
            ax.barh(ys, values, height, color=COLORS[brand], label=brand)
            for y, v in zip(ys, values):
                ax.text(v + .8, y, f"{v:.0f}", va="center", fontsize=8)
        ax.set(title=f"{sentiment} 비율 (관계없음 제외 문장 중 %)", xlim=(0, 85))
        ax.set_yticks(range(len(order)), [f"{t}\n(F {table['FOLD'][t]['n']:,} / I {table['IPHONE'][t]['n']:,})"
                                          for t in order], fontsize=8)
        ax.legend(loc="lower right")
    axes[0].invert_yaxis()  # shared y axis: invert once so 전체 is on top
    fig.tight_layout()
    fig.savefig(OUTPUT / "result_topic_sentiment.png", dpi=160)
    plt.close(fig)
    return table


def monthly(plt, rows, minimum=300):
    counts = Counter((r["brand"], r["published_at"][:7], r["prediction"]) for r in rows)
    months = sorted({r["published_at"][:7] for r in rows})
    table = {}
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))  # own x axis per brand (different months)
    for ax, brand in zip(axes, BRANDS):
        xs, neg, pos, vol = [], [], [], []
        for m in months:
            c = Counter({s: counts[brand, m, s] for s in SENTIMENTS})
            n = sum(c.values())
            if n < minimum:  # months with few sentences give unstable percentages
                continue
            sh = share(c, SENTIMENTS)
            xs.append(m); neg.append(sh["부정"]); pos.append(sh["긍정"]); vol.append(n)
            table.setdefault(brand, {})[m] = {"n": n, **sh}
        ax2 = ax.twinx()
        ax2.bar(xs, vol, color=COLORS[brand], alpha=.15)
        ax2.set_ylabel("관련 문장 수", color="gray")
        ax.plot(xs, neg, marker="o", color=LABEL_COLORS["부정"], label="부정 %")
        ax.plot(xs, pos, marker="o", color=LABEL_COLORS["긍정"], label="긍정 %")
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set(title=f"{brand}: 월별 감성 비율 (관련 문장 {minimum}개 이상인 달)", ylabel="%", ylim=(0, 80))
        ax.legend(loc="upper left")
        ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(OUTPUT / "result_monthly_sentiment.png", dpi=160)
    plt.close(fig)
    return table


def by_video(plt, rows, minimum=50):
    """Source information: does the negative share depend on which video the comment is under?"""
    counts = Counter((r["brand"], r["video_id"], r["prediction"]) for r in rows if r["prediction"] != "관계없음")
    videos = {(b, v) for b, v, _ in counts}
    ratios = {b: [] for b in BRANDS}
    for b, v in videos:
        n = sum(counts[b, v, s] for s in SENTIMENTS)
        if n >= minimum:
            ratios[b].append(counts[b, v, "부정"] / n * 100)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([ratios[b] for b in BRANDS])
    for k, b in enumerate(BRANDS, start=1):
        ax.scatter([k + (i % 7 - 3) * .03 for i in range(len(ratios[b]))], ratios[b], s=10,
                   color=COLORS[b], alpha=.6)
    ax.set_xticks([1, 2], [f"{b}\n(영상 {len(ratios[b])}개)" for b in BRANDS])
    ax.set(title=f"영상별 부정 비율 분포 (관련 문장 {minimum}개 이상 영상)", ylabel="부정 %")
    fig.tight_layout()
    fig.savefig(OUTPUT / "result_video_sentiment.png", dpi=160)
    plt.close(fig)

    def describe(v):
        v = sorted(v)
        return {"videos": len(v), "min": round(v[0], 1), "median": round(v[len(v) // 2], 1),
                "max": round(v[-1], 1)} if v else {}
    return {b: describe(ratios[b]) for b in BRANDS}


def keyword_network(plt, rows, top_words=30, top_edges=45):
    try:
        import networkx as nx
    except ImportError as exc:
        raise RuntimeError("키워드 네트워크에는 networkx가 필요합니다: python -m pip install networkx") from exc
    groups = [(b, s) for b in BRANDS for s in ("긍정", "부정")]
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    result = {}
    for ax, (brand, sentiment) in zip(axes.flat, groups):
        docs = [set(t for t in tokens(r["text"]) if t not in NETWORK_STOP)
                for r in rows if r["brand"] == brand and r["prediction"] == sentiment]
        freq = Counter(t for d in docs for t in d)
        nodes = [w for w, _ in freq.most_common(top_words)]
        keep = set(nodes)
        pairs = Counter(p for d in docs for p in combinations(sorted(d & keep), 2))
        edges = pairs.most_common(top_edges)
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        graph.add_weighted_edges_from((a, b, w) for (a, b), w in edges)
        graph.remove_nodes_from([n for n in list(graph) if graph.degree(n) == 0])
        pos = nx.spring_layout(graph, seed=42, k=.9, weight="weight")
        biggest = max((w for _, w in edges), default=1)
        nx.draw_networkx_edges(graph, pos, ax=ax, alpha=.35, edge_color="gray",
                               width=[.5 + 5 * graph[a][b]["weight"] / biggest for a, b in graph.edges])
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=LABEL_COLORS[sentiment], alpha=.75,
                               node_size=[200 + 2500 * freq[n] / freq[nodes[0]] for n in graph])
        nx.draw_networkx_labels(graph, pos, ax=ax, font_family=plt.rcParams["font.family"], font_size=10)
        ax.set_title(f"{brand} · {sentiment} 문장 키워드 동시출현 네트워크 (문장 {len(docs):,}개)", fontsize=13)
        ax.axis("off")
        centrality = nx.degree_centrality(graph)
        result[f"{brand}_{sentiment}"] = {
            "sentences": len(docs),
            "top_words": freq.most_common(15),
            "top_pairs": [[a, b, w] for (a, b), w in edges[:15]],
            "central_words": sorted(centrality, key=centrality.get, reverse=True)[:10],
        }
    fig.tight_layout()
    fig.savefig(OUTPUT / "result_keyword_network.png", dpi=150)
    plt.close(fig)
    return result


def confusion(plt):
    """Test-set confusion matrix written by koelectra_course/KOELECTRA-Finetune-FoldIphone.py."""
    path = OUTPUT / "koelectra_test_metrics.json"
    if not path.exists():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    matrix = metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(matrix, cmap="Oranges")
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha="center", va="center", color="white" if v > 50 else "black")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set(xlabel="모델 예측", ylabel="정답(본인 검수)",
           title=f"테스트 혼동행렬 (정확도 {metrics['accuracy']:.3f}, Macro-F1 {metrics['macro_f1']:.3f})")
    fig.tight_layout()
    fig.savefig(OUTPUT / "result_confusion.png", dpi=160)
    plt.close(fig)
    return {"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}


def analyze():
    plt = _plt()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stats = {"training_data": training_eda(plt), "test": confusion(plt)}
    rows = read_csv(PRIVATE / "predictions.csv")
    if not rows:
        raise ValueError("predictions.csv가 비어 있습니다. predict를 먼저 실행하세요.")
    overall = {b: Counter(r["prediction"] for r in rows if r["brand"] == b) for b in BRANDS}
    stats["prediction_share_all"] = {b: share(overall[b], LABELS) for b in BRANDS}
    confidences = sorted(float(r["confidence"]) for r in rows)
    stats["confidence"] = {"median": confidences[len(confidences) // 2],
                           "share_over_0.8": round(sum(c >= .8 for c in confidences) / len(confidences) * 100, 1)}
    stats["topic_sentiment"] = topic_sentiment(plt, rows)
    stats["monthly"] = monthly(plt, rows)
    stats["video"] = by_video(plt, rows)
    stats["keyword_network"] = keyword_network(plt, rows)
    save_json(OUTPUT / "analysis_stats.json", stats)
    print(json.dumps({"검수 라벨": stats["training_data"]["labels_by_brand"],
                      "예측 비율(%)": stats["prediction_share_all"],
                      "영상별 부정 비율": stats["video"]}, ensure_ascii=False, indent=1))
    print("그림 저장:", OUTPUT, "(train_eda_*.png, result_*.png) / 수치: analysis_stats.json")
