"""
Twitter Israel/Palestine dataset analysis
=========================================

Analyses performed on the `Tweet_Content` column:

  1. Top 5 hashtags across all rows
  2. Linguistic analysis with spaCy
       - POS tag distribution, top named entities
  3. Association between engagement level and `Polarity`
  4. VADER sentiment analysis
       - sentiment distribution for the whole dataset
       - sentiment distribution for Pro-Israel (-1), Neutral (0), Pro-Palestine (1)
       - association between VADER sentiment and engagement level
  5. Hashtags and topics by stance
       - most frequent hashtags for each stance
       - NMF topic model on all tweets, with each stance's share of each topic

engagement_level
----------------
Likes, Retweets, Reviews and Looks are parsed from strings like "1.5K" / "2.4M",
with empty/null values counted as 0. Each metric is log-transformed with
log(1 + x) so viral outliers don't dominate, then converted to a z-score
(standardized to mean 0, standard deviation 1). The four z-scores are averaged
with equal weight, and the average is min-max scaled so engagement_level spans
exactly 0 to 1.

Requirements
------------
    pip install pandas matplotlib scipy scikit-learn vaderSentiment spacy
    python -m spacy download en_core_web_trf     # most accurate English model
    # (falls back to en_core_web_lg / md / sm if trf is not installed)

Usage
-----
    python twitterAnalysis.py                       # reads CleanedTwitterData.csv
    python twitterAnalysis.py path/to/data.csv      # or any other path

All figures are written to ./figures, and a per-tweet results table is written
to ./figures/tweet_level_results.csv.
"""

import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render to files; no display needed
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
import spacy
from scipy import stats
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as senti

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("CleanedTwitterData.csv")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

TEXT_COL = "Tweet_Content"
ENGAGEMENT_COLS = [
    "Tweet_Number_of_Likes",
    "Tweet_Number_of_Retweets",
    "Tweet_Number_of_Reviews",
    "Tweet_Number_of_Looks",
]
POLARITY_LABELS = {-1: "Pro-Israel", 0: "Neutral", 1: "Pro-Palestine"}
STANCE_ORDER = ["Pro-Israel", "Neutral", "Pro-Palestine"]
STANCE_COLORS = {"Pro-Israel": "#3b6fb6", "Neutral": "#8c8c8c", "Pro-Palestine": "#2e8b57"}

SENTIMENT_ORDER = ["Negative", "Neutral", "Positive"]
SENTIMENT_COLORS = {"Negative": "#c0392b", "Neutral": "#95a5a6", "Positive": "#27ae60"}
VADER_THRESHOLD = 0.05  # standard VADER cut-off on the compound score

SPACY_MODELS = ["en_core_web_trf", "en_core_web_lg", "en_core_web_md", "en_core_web_sm"]
TOP_N_HASHTAGS = 10
TOP_N_STANCE_HASHTAGS = 10

# Topic model (NMF on TF-IDF). Collection hashtags (the `Keyword` column) are
# removed, and so are the words that appear in nearly every tweet, so topics
# reflect what tweets talk about rather than which search found them.
N_TOPICS = 5
TOPIC_TOP_WORDS = 10
TOPIC_EXTRA_STOPWORDS = {
    "amp", "just", "like", "don", "did", "does", "im", "via", "said", "says", "get",
    "got", "let", "make", "know", "going", "think", "want", "need", "new", "today",
    "time", "people", "pro", "israel", "palestine", "israeli", "palestinian", "palestinians",
}
TOP_N_ENTITIES = 20

# Engagement axes: linear, labelled 0 to 1
ENG_TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1]

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    path = OUT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path}")


def engagement_axis(ax, axis="y"):
    """Put engagement_level on a 0-1 axis with decimal tick labels."""
    if axis == "y":
        ax.set_ylim(-0.02, 1.05)
        target = ax.yaxis
    else:
        ax.set_xlim(0, 1)
        target = ax.xaxis
    target.set_major_locator(FixedLocator(ENG_TICKS))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# --------------------------------------------------------------------------- #
# Loading and preparation
# --------------------------------------------------------------------------- #
def parse_count(value):
    """'1.5K' -> 1500, '2.4M' -> 2_400_000, '1,234' -> 1234, NaN/'' -> 0."""
    if pd.isna(value):
        return 0.0
    s = str(value).strip().replace(",", "").upper()
    if not s:
        return 0.0
    multiplier = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1], 1)
    if multiplier != 1:
        s = s[:-1]
    try:
        return float(s) * multiplier
    except ValueError:
        return 0.0


def minmax(series):
    lo, hi = series.min(), series.max()
    return (series - lo) / (hi - lo) if hi > lo else series * 0.0


def clean_text(text):
    """Light cleanup so spaCy/VADER see proper word and sentence boundaries.

    The scrape glued some sentences and hashtags together, e.g.
    'sand?How many' and 'Airstrikes#Gaza'. A space is inserted in those spots;
    nothing else (case, punctuation, emoji) is changed because VADER uses them.
    """
    text = str(text)
    text = re.sub(r"([.!?])(?=[A-Z])", r"\1 ", text)   # sentence boundaries
    text = re.sub(r"(?<=\w)#(?=\w)", " #", text)       # glued hashtags
    return re.sub(r"\s+", " ", text).strip()


def load_data(path):
    df = pd.read_csv(path)
    df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)
    df["clean_text"] = df[TEXT_COL].map(clean_text)

    # Engagement: parse, null -> 0, log(1 + x), z-score, equal-weight mean, rescale to 0-1
    for col in ENGAGEMENT_COLS:
        df[col + "_num"] = df[col].map(parse_count)
        logged = np.log1p(df[col + "_num"])
        df[col + "_z"] = (logged - logged.mean()) / logged.std()
    z_cols = [c + "_z" for c in ENGAGEMENT_COLS]
    df["engagement_raw"] = df[z_cols].mean(axis=1)   # mean z-score, before rescaling
    df["engagement_level"] = minmax(df["engagement_raw"])

    df["Stance"] = df["Polarity"].map(POLARITY_LABELS)
    return df


# --------------------------------------------------------------------------- #
# 1. Hashtags
# --------------------------------------------------------------------------- #
def hashtag_analysis(df):
    section("1. TOP HASHTAGS")
    # Case-insensitive: #Israel and #israel are counted as the same tag
    tags = df["clean_text"].str.findall(r"#(\w+)").explode().dropna().str.lower()
    counts = Counter(tags)
    top = counts.most_common(TOP_N_HASHTAGS)

    print(f"{len(tags):,} hashtag uses, {len(counts):,} unique hashtags")
    for rank, (tag, n) in enumerate(top, 1):
        print(f"  {rank}. #{tag:<28} {n:>5}")

    labels = [f"#{t}" for t, _ in top][::-1]
    values = [n for _, n in top][::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(labels, values, color="#4a6fa5")
    ax.bar_label(bars, padding=3)
    ax.set_xlabel("Number of occurrences")
    ax.set_title(f"Top {TOP_N_HASHTAGS} hashtags in Tweet_Content (case-insensitive)")
    save(fig, "01_top_hashtags.png")


# --------------------------------------------------------------------------- #
# 2. spaCy linguistic analysis
# --------------------------------------------------------------------------- #
def load_spacy():
    for name in SPACY_MODELS:
        try:
            nlp = spacy.load(name)
            print(f"Loaded spaCy model: {name}")
            return nlp
        except OSError:
            continue
    raise SystemExit("No spaCy English model found. Run: python -m spacy download en_core_web_trf")


def spacy_analysis(df):
    section("2. LINGUISTIC ANALYSIS (spaCy)")
    nlp = load_spacy()

    pos_counts, ent_counts, ent_label_counts = Counter(), Counter(), Counter()
    for doc in nlp.pipe(df["clean_text"].tolist(), batch_size=64):
        for tok in doc:
            if tok.is_space:
                continue
            pos_counts[tok.pos_] += 1
        for ent in doc.ents:
            text = re.sub(r"\s+", " ", ent.text).strip()
            ent_counts[(text, ent.label_)] += 1
            ent_label_counts[ent.label_] += 1

    total_tokens = sum(pos_counts.values())
    print(f"Tokens analysed: {total_tokens:,}")

    # ---- POS tags ----
    print("\nPOS tag distribution:")
    pos_items = pos_counts.most_common()
    for tag, n in pos_items:
        print(f"  {tag:<6} {spacy.explain(tag) or '':<28} {n:>7,}  {n / total_tokens:6.1%}")

    fig, ax = plt.subplots(figsize=(10, 5))
    tags = [t for t, _ in pos_items]
    shares = [n / total_tokens * 100 for _, n in pos_items]
    bars = ax.bar(tags, shares, color="#355c7d")
    ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=7)
    ax.set_ylabel("% of all tokens")
    ax.set_title("Part-of-speech tag distribution across all tweets")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save(fig, "03_pos_distribution.png")

    # ---- Named entities ----
    print(f"\nTop {TOP_N_ENTITIES} named entities:")
    top_ents = ent_counts.most_common(TOP_N_ENTITIES)
    for (text, label), n in top_ents:
        print(f"  {text:<30} {label:<10} {n:>5}")

    labels_present = sorted({lab for (_, lab), _ in top_ents})
    cmap = plt.get_cmap("tab10")
    label_color = {lab: cmap(i % 10) for i, lab in enumerate(labels_present)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [3, 2]})
    names = [f"{t} ({lab})" for (t, lab), _ in top_ents][::-1]
    vals = [n for _, n in top_ents][::-1]
    cols = [label_color[lab] for (_, lab), _ in top_ents][::-1]
    bars = ax1.barh(names, vals, color=cols)
    ax1.bar_label(bars, padding=3, fontsize=8)
    ax1.set_xlabel("Mentions")
    ax1.set_title(f"Top {TOP_N_ENTITIES} named entities")
    handles = [plt.Rectangle((0, 0), 1, 1, color=label_color[l]) for l in labels_present]
    ax1.legend(handles, labels_present, title="Entity type", loc="lower right", fontsize=8)

    lab_items = ent_label_counts.most_common()
    ax2.barh([l for l, _ in lab_items][::-1], [n for _, n in lab_items][::-1], color="#99b898")
    ax2.set_xlabel("Mentions")
    ax2.set_title("All named entities by type")
    save(fig, "04_named_entities.png")


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #
def kruskal_by_group(df, group_col, order, value_col="engagement_level"):
    groups = [df.loc[df[group_col] == g, value_col].values for g in order]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2:
        return np.nan, np.nan
    return stats.kruskal(*groups)


def group_summary(df, group_col, order, value_col="engagement_level"):
    out = (df.groupby(group_col)[value_col]
             .agg(n="count", mean="mean", median="median",
                  zero_share=lambda s: (s == 0).mean())
             .reindex(order))
    return out


def engagement_boxplot(ax, df, group_col, order, colors, title):
    """Box plot of engagement on a 0-1 axis."""
    data = [df.loc[df[group_col] == g, "engagement_level"].values for g in order]
    bp = ax.boxplot(data, patch_artist=True, showfliers=True,
                    flierprops={"markersize": 3, "alpha": 0.4})
    ax.set_xticks(range(1, len(order) + 1), order)
    for patch, g in zip(bp["boxes"], order):
        patch.set_facecolor(colors[g])
        patch.set_alpha(0.7)
    for i, g in enumerate(order, 1):  # mean marker
        m = df.loc[df[group_col] == g, "engagement_level"].mean()
        ax.scatter(i, m, marker="D", color="black", zorder=3, s=25, label="Mean" if i == 1 else None)
    engagement_axis(ax, "y")
    ax.set_ylabel("engagement_level (0–1)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title)


# --------------------------------------------------------------------------- #
# 3. Engagement vs Polarity
# --------------------------------------------------------------------------- #
def polarity_engagement_analysis(df):
    section("3. ENGAGEMENT LEVEL vs POLARITY")
    d = df.dropna(subset=["Stance"])
    print(f"Rows with a Polarity label: {len(d):,} (dropped {len(df) - len(d)} without one)")

    summary = group_summary(d, "Stance", STANCE_ORDER)
    print(summary.to_string(float_format=lambda x: f"{x:.5f}"))

    h, p = kruskal_by_group(d, "Stance", STANCE_ORDER)
    rho, p_rho = stats.spearmanr(d["Polarity"], d["engagement_level"])
    print(f"\nKruskal-Wallis across stances: H = {h:.3f}, p = {p:.4g}")
    print(f"Spearman (Polarity -1/0/1 vs engagement): rho = {rho:.3f}, p = {p_rho:.4g}")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    engagement_boxplot(axes[0], d, "Stance", STANCE_ORDER, STANCE_COLORS,
                       f"Engagement by stance\nKruskal-Wallis H={h:.2f}, p={p:.3g}")

    # Mean and median side by side
    x = np.arange(len(STANCE_ORDER))
    axes[1].bar(x - 0.2, summary["mean"], 0.4, label="Mean",
                color=[STANCE_COLORS[s] for s in STANCE_ORDER])
    axes[1].bar(x + 0.2, summary["median"], 0.4, label="Median",
                color=[STANCE_COLORS[s] for s in STANCE_ORDER], alpha=0.45, hatch="//")
    axes[1].set_xticks(x, STANCE_ORDER)
    engagement_axis(axes[1], "y")
    axes[1].set_ylabel("engagement_level (0–1)")
    axes[1].set_title("Mean vs median engagement by stance")
    axes[1].legend()

    # Engagement components per stance (mean scaled value of each metric)
    comp = d.groupby("Stance")[[c + "_z" for c in ENGAGEMENT_COLS]].mean().reindex(STANCE_ORDER)
    comp.columns = [c.replace("Tweet_Number_of_", "") for c in ENGAGEMENT_COLS]
    comp.plot(kind="bar", ax=axes[2], rot=0, colormap="viridis")
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_ylabel("Mean z-score of log(1 + count)\n(0 = dataset average)")
    axes[2].set_title("Which engagement metrics drive each stance")
    axes[2].set_xlabel("")
    fig.suptitle(f"Engagement level vs Polarity  (Spearman rho = {rho:.3f}, p = {p_rho:.3g})", y=1.04)
    save(fig, "05_engagement_vs_polarity.png")


# --------------------------------------------------------------------------- #
# 4. VADER sentiment
# --------------------------------------------------------------------------- #
def vader_scores(df):
    analyzer = senti()
    scores = df["clean_text"].map(analyzer.polarity_scores).apply(pd.Series)
    scores.columns = ["vader_" + c for c in scores.columns]  # neg, neu, pos, compound
    df = pd.concat([df, scores], axis=1)
    df["vader_sentiment"] = np.select(
        [df["vader_compound"] >= VADER_THRESHOLD, df["vader_compound"] <= -VADER_THRESHOLD],
        ["Positive", "Negative"], default="Neutral")
    return df


def sentiment_overall(df):
    section("4a. VADER SENTIMENT – ENTIRE DATASET")
    counts = df["vader_sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
    print(counts.to_string())
    print(f"Mean compound: {df['vader_compound'].mean():.3f}   "
          f"Median compound: {df['vader_compound'].median():.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    bars = ax1.bar(SENTIMENT_ORDER, counts.values, color=[SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER])
    ax1.bar_label(bars, labels=[f"{n}\n({n / counts.sum():.0%})" for n in counts.values], padding=2)
    ax1.set_ylabel("Number of tweets")
    ax1.set_title(f"VADER sentiment classes (|compound| ≥ {VADER_THRESHOLD})")

    ax2.hist(df["vader_compound"], bins=40, color="#5d6d7e", edgecolor="white")
    for t in (-VADER_THRESHOLD, VADER_THRESHOLD):
        ax2.axvline(t, color="black", ls="--", lw=0.8)
    ax2.axvline(df["vader_compound"].mean(), color="#e67e22", lw=2, label="Mean")
    ax2.set_xlabel("VADER compound score")
    ax2.set_ylabel("Number of tweets")
    ax2.set_title("Distribution of compound scores")
    ax2.legend()
    save(fig, "06_vader_sentiment_overall.png")


def sentiment_by_stance(df):
    section("4b. VADER SENTIMENT – BY STANCE")
    d = df.dropna(subset=["Stance"])
    ct = pd.crosstab(d["Stance"], d["vader_sentiment"]).reindex(
        index=STANCE_ORDER, columns=SENTIMENT_ORDER, fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    print("Counts:\n" + ct.to_string())
    print("\nRow %:\n" + pct.round(1).to_string())
    print("\nCompound score by stance:")
    print(d.groupby("Stance")["vader_compound"].describe().reindex(STANCE_ORDER).round(3).to_string())

    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    h, p_kw = kruskal_by_group(d, "Stance", STANCE_ORDER, value_col="vader_compound")
    print(f"\nChi-square (stance x sentiment class): chi2 = {chi2:.2f}, dof = {dof}, p = {p_chi:.4g}")
    print(f"Kruskal-Wallis (compound across stances): H = {h:.2f}, p = {p_kw:.4g}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    # 100% stacked bars
    left = np.zeros(len(STANCE_ORDER))
    for s in SENTIMENT_ORDER:
        axes[0].barh(STANCE_ORDER, pct[s], left=left, color=SENTIMENT_COLORS[s], label=s)
        for i, v in enumerate(pct[s]):
            if v >= 6:
                axes[0].text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                             color="white", fontsize=9)
        left += pct[s].values
    axes[0].set_xlabel("% of tweets in stance")
    axes[0].set_title(f"Sentiment class by stance\nchi² p = {p_chi:.3g}")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    axes[0].invert_yaxis()

    # Violin of compound score
    data = [d.loc[d["Stance"] == s, "vader_compound"].values for s in STANCE_ORDER]
    vp = axes[1].violinplot(data, showmedians=True)
    for body, s in zip(vp["bodies"], STANCE_ORDER):
        body.set_facecolor(STANCE_COLORS[s])
        body.set_alpha(0.6)
    axes[1].set_xticks(range(1, 4), STANCE_ORDER)
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylabel("VADER compound score")
    axes[1].set_title(f"Compound score by stance\nKruskal-Wallis p = {p_kw:.3g}")

    # Overlaid histograms
    bins = np.linspace(-1, 1, 31)
    for s in STANCE_ORDER:
        axes[2].hist(d.loc[d["Stance"] == s, "vader_compound"], bins=bins, histtype="step",
                     lw=2, density=True, color=STANCE_COLORS[s], label=s)
    axes[2].set_xlabel("VADER compound score")
    axes[2].set_ylabel("Density")
    axes[2].set_title("Compound score distribution by stance")
    axes[2].legend()
    save(fig, "07_vader_sentiment_by_stance.png")


def sentiment_engagement(df):
    section("4c. VADER SENTIMENT vs ENGAGEMENT LEVEL")
    summary = group_summary(df, "vader_sentiment", SENTIMENT_ORDER)
    print(summary.to_string(float_format=lambda x: f"{x:.5f}"))

    h, p_kw = kruskal_by_group(df, "vader_sentiment", SENTIMENT_ORDER)
    rho, p_rho = stats.spearmanr(df["vader_compound"], df["engagement_level"])
    rho_abs, p_abs = stats.spearmanr(df["vader_compound"].abs(), df["engagement_level"])
    print(f"\nKruskal-Wallis (engagement across sentiment classes): H = {h:.3f}, p = {p_kw:.4g}")
    print(f"Spearman compound vs engagement:            rho = {rho:.3f}, p = {p_rho:.4g}")
    print(f"Spearman |compound| (intensity) vs engagement: rho = {rho_abs:.3f}, p = {p_abs:.4g}")

    # Per-stance correlations
    print("\nSpearman compound vs engagement within each stance:")
    for s in STANCE_ORDER:
        sub = df[df["Stance"] == s]
        r, p = stats.spearmanr(sub["vader_compound"], sub["engagement_level"])
        print(f"  {s:<14} n={len(sub):>4}  rho = {r:.3f}, p = {p:.4g}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    engagement_boxplot(axes[0], df, "vader_sentiment", SENTIMENT_ORDER, SENTIMENT_COLORS,
                       f"Engagement by VADER sentiment\nKruskal-Wallis p = {p_kw:.3g}")

    # Scatter, coloured by stance
    for s in STANCE_ORDER:
        sub = df[df["Stance"] == s]
        axes[1].scatter(sub["vader_compound"], sub["engagement_level"],
                        s=10, alpha=0.5, color=STANCE_COLORS[s], label=s)
    engagement_axis(axes[1], "y")
    axes[1].set_xlabel("VADER compound score")
    axes[1].set_ylabel("engagement_level (0–1)")
    axes[1].set_title(f"Compound vs engagement\nSpearman rho = {rho:.3f}, p = {p_rho:.3g}")
    axes[1].legend(fontsize=8)

    # Mean engagement by compound-score bin
    bins = np.linspace(-1, 1, 11)
    binned = df.groupby(pd.cut(df["vader_compound"], bins, include_lowest=True), observed=False)
    means, sizes = binned["engagement_level"].mean(), binned.size()
    centers = (bins[:-1] + bins[1:]) / 2
    axes[2].bar(centers, means.values, width=0.18, color="#7f8c8d")
    for c, m, n in zip(centers, means.values, sizes.values):
        if n:
            axes[2].text(c, m, f"n={n}", ha="center", va="bottom", fontsize=7)
    axes[2].set_xlabel("VADER compound score (binned)")
    axes[2].set_ylabel("Mean engagement_level")
    axes[2].set_title("Mean engagement by sentiment bin")
    save(fig, "08_vader_sentiment_vs_engagement.png")


# --------------------------------------------------------------------------- #
# 5. Hashtags and topics by stance
# --------------------------------------------------------------------------- #
def collection_keywords(df):
    """Hashtags used to collect the data, e.g. {'proisrael', 'propalestine', ...}."""
    return {k.lstrip("#").lower() for k in df["Keyword"].dropna().unique()}


try:  # optional: shape Arabic/Hebrew hashtags so they render correctly in charts
    import arabic_reshaper
    from bidi.algorithm import get_display

    def tag_label(tag):
        return "#" + get_display(arabic_reshaper.reshape(tag))
except ImportError:
    def tag_label(tag):
        return "#" + tag


COLLECTION_STYLE = {"facecolor": "#f2f2f2", "edgecolor": "#888888", "hatch": "///"}


def mark_collection_tags(bars, tags, kw):
    """Restyle bars for hashtags that were used to collect the data."""
    for bar, tag in zip(bars, tags):
        if tag in kw:
            bar.set(**COLLECTION_STYLE)


def hashtags_by_stance(df):
    section("5a. HASHTAGS BY STANCE")
    d = df.dropna(subset=["Stance"]).copy()
    kw = collection_keywords(df)
    d["tags"] = d["clean_text"].str.findall(r"#(\w+)").map(lambda ts: [t.lower() for t in ts])

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for j, stance in enumerate(STANCE_ORDER):
        sub = d[d["Stance"] == stance]
        n = len(sub)
        counts = Counter(t for tags in sub["tags"] for t in tags)
        top = counts.most_common(TOP_N_STANCE_HASHTAGS)

        print(f"\n{stance} ({n} tweets)")
        print("  Most frequent:    " + ", ".join(f"#{t} ({c})" for t, c in top))

        # Most frequent (collection keywords hatched)
        ax = axes[j]
        bars = ax.barh([tag_label(t) for t, _ in top][::-1], [c for _, c in top][::-1],
                       color=STANCE_COLORS[stance])
        mark_collection_tags(bars, [t for t, _ in top][::-1], kw)
        ax.bar_label(bars, padding=3, fontsize=8)
        ax.set_title(f"{stance}: most frequent hashtags\n({n} tweets)")
        ax.set_xlabel("Occurrences")

    handles = [plt.Rectangle((0, 0), 1, 1, color=STANCE_COLORS[s]) for s in STANCE_ORDER]
    handles.append(plt.Rectangle((0, 0), 1, 1, **COLLECTION_STYLE))
    fig.legend(handles, STANCE_ORDER + ["Collection keyword (search hashtag)"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "09_hashtags_by_stance.png")


def topic_text(text, kw):
    """Text prepared for the topic model: no URLs, no collection hashtags, '#' dropped."""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"#(\w+)", lambda m: " " if m.group(1).lower() in kw else f" {m.group(1)} ", text)
    return text.lower()


def topics_by_stance(df):
    section("5b. TOPICS BY STANCE (NMF topic model)")
    kw = collection_keywords(df)
    docs = df["clean_text"].map(lambda t: topic_text(t, kw))

    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | TOPIC_EXTRA_STOPWORDS),
                          min_df=5, max_df=0.4, ngram_range=(1, 2),
                          token_pattern=r"(?u)\b[a-z][a-z]+\b")
    X = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    nmf = NMF(n_components=N_TOPICS, init="nndsvda", random_state=0, max_iter=1000)
    W = nmf.fit_transform(X)

    # Each tweet is assigned its dominant topic; tweets with no vocabulary words get none
    df["topic"] = np.where(W.sum(axis=1) > 0, W.argmax(axis=1) + 1, 0)
    top_idx = [c.argsort()[::-1][:TOPIC_TOP_WORDS] for c in nmf.components_]
    labels = {i + 1: f"T{i + 1}: " + ", ".join(terms[idx[:3]]) for i, idx in enumerate(top_idx)}
    labels[0] = "No topic"
    df["topic_label"] = df["topic"].map(labels)

    print(f"Vocabulary: {len(terms):,} terms; {(df['topic'] == 0).sum()} tweets had no topic words")
    for i, idx in enumerate(top_idx, 1):
        print(f"  T{i} ({(df['topic'] == i).sum():>4} tweets): {', '.join(terms[idx])}")

    # ---- Figure: top words per topic ----
    ncols = min(N_TOPICS, 5)
    nrows = int(np.ceil(N_TOPICS / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for i, idx in enumerate(top_idx):
        ax = axes[i // ncols, i % ncols]
        weights = nmf.components_[i][idx]
        ax.barh(terms[idx][::-1], (weights / weights.max())[::-1], color=cmap(i % 10))
        ax.set_title(f"T{i + 1}  ({(df['topic'] == i + 1).sum()} tweets)")
        ax.set_xlabel("Relative weight")
        ax.tick_params(axis="y", labelsize=8)
    for k in range(N_TOPICS, nrows * ncols):
        axes[k // ncols, k % ncols].axis("off")
    fig.suptitle(f"Top {TOPIC_TOP_WORDS} terms for each of {N_TOPICS} NMF topics", y=1.01)
    fig.tight_layout()
    save(fig, "10_topic_terms.png")

    # ---- Figure: topics by stance ----
    d = df[(df["topic"] > 0) & df["Stance"].notna()]
    order = [labels[i] for i in range(1, N_TOPICS + 1)]
    ct = pd.crosstab(d["topic_label"], d["Stance"]).reindex(index=order, columns=STANCE_ORDER, fill_value=0)
    share_of_stance = ct.div(ct.sum(axis=0), axis=1) * 100   # columns sum to 100
    composition = ct.div(ct.sum(axis=1), axis=0) * 100       # rows sum to 100
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)

    print("\n% of each stance's tweets in each topic:")
    print(share_of_stance.round(1).to_string())
    print(f"\nChi-square (topic x stance): chi2 = {chi2:.2f}, dof = {dof}, p = {p_chi:.4g}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 0.6 * N_TOPICS + 2.5),
                                   gridspec_kw={"width_ratios": [1, 1.4]})
    im = ax1.imshow(share_of_stance.values, cmap="Blues", aspect="auto")
    ax1.set_xticks(range(len(STANCE_ORDER)), STANCE_ORDER)
    ax1.set_yticks(range(len(order)), order, fontsize=9)
    vmax = share_of_stance.values.max()
    for r in range(len(order)):
        for c in range(len(STANCE_ORDER)):
            v = share_of_stance.values[r, c]
            ax1.text(c, r, f"{v:.0f}%", ha="center", va="center",
                     color="white" if v > vmax * 0.6 else "black", fontsize=9)
    ax1.set_title(f"% of each stance's tweets in each topic\n(chi² p = {p_chi:.3g})")
    fig.colorbar(im, ax=ax1, fraction=0.04, label="% of stance's tweets")

    left = np.zeros(len(order))
    for s in STANCE_ORDER:
        ax2.barh(range(len(order)), composition[s], left=left, color=STANCE_COLORS[s], label=s)
        for r, v in enumerate(composition[s]):
            if v >= 8:
                ax2.text(left[r] + v / 2, r, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8)
        left += composition[s].values
    overall = d["Stance"].value_counts(normalize=True).reindex(STANCE_ORDER) * 100
    for x in overall.cumsum()[:-1]:
        ax2.axvline(x, color="black", ls="--", lw=0.8)
    ax2.set_yticks(range(len(order)), [f"{lab.split(':')[0]}  (n={ct.loc[lab].sum()})" for lab in order], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("% of topic's tweets  (dashed lines = overall stance mix)")
    ax2.set_title("Stance composition of each topic")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    save(fig, "11_topics_by_stance.png")
    return df


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    df = load_data(CSV_PATH)
    print(df.head())  # first 5 rows

    section("ENGAGEMENT LEVEL")
    print(f"Rows: {len(df):,}")
    for col in ENGAGEMENT_COLS:
        nulls = df[col].isna().sum()
        print(f"  {col:<26} nulls->0: {nulls:>4}   max: {df[col + '_num'].max():>12,.0f}")
    print(df["engagement_level"].describe().to_string())
    no_data = (df[[c + "_num" for c in ENGAGEMENT_COLS]] == 0).all(axis=1).sum()
    print(f"Tweets with all four metrics zero/missing: {no_data}")
    print("Correlation between the logged metrics:")
    print(df[[c + "_z" for c in ENGAGEMENT_COLS]]
          .rename(columns=lambda c: c.replace("Tweet_Number_of_", "").replace("_z", ""))
          .corr().round(2).to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["engagement_level"], bins=np.linspace(0, 1, 41), color="#34495e", edgecolor="white")
    engagement_axis(ax, "x")
    ax.set_xlabel("engagement_level (0–1)")
    ax.set_ylabel("Number of tweets")
    ax.set_title("Distribution of engagement_level")
    save(fig, "00_engagement_distribution.png")

    hashtag_analysis(df)
    spacy_analysis(df)
    polarity_engagement_analysis(df)

    df = vader_scores(df)
    sentiment_overall(df)
    sentiment_by_stance(df)
    sentiment_engagement(df)

    hashtags_by_stance(df)
    df = topics_by_stance(df)

    keep = (["Tweet_Website", "Polarity", "Stance", TEXT_COL] +
            [c + "_num" for c in ENGAGEMENT_COLS] + ["engagement_raw", "engagement_level"] +
            ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "vader_sentiment"] +
            ["topic", "topic_label"])
    df[keep].to_csv(OUT_DIR / "tweet_level_results.csv", index=False)
    print(f"\nPer-tweet results written to {OUT_DIR / 'tweet_level_results.csv'}")


if __name__ == "__main__":
    main()
