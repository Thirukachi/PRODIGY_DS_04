import os, sys, re, warnings, random
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from collections import Counter

# NLP
import nltk
for pkg in ["vader_lexicon","stopwords","punkt","punkt_tab"]:
    nltk.download(pkg, quiet=True)

from nltk.sentiment.vader    import SentimentIntensityAnalyzer
from nltk.corpus             import stopwords
from textblob                import TextBlob
from wordcloud               import WordCloud

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 ── FOLDER SETUP
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR,  exist_ok=True)

CSV_PATH = os.path.join(DATASET_DIR, "twitter_sentiment.csv")

print("=" * 70)
print("  Prodigy InfoTech — Task 04 : Sentiment Analysis")
print("=" * 70)
print(f"  Dataset : {DATASET_DIR}")
print(f"  Output  : {OUTPUT_DIR}\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 ── AUTO-GENERATE Twitter-style Social Media Dataset
# ─────────────────────────────────────────────────────────────────────────────
if not os.path.exists(CSV_PATH):
    print("  [INFO] Generating Twitter-style social media dataset ...")
    random.seed(42)
    np.random.seed(42)
    N = 3000

    BRANDS   = ["Apple","Samsung","Google","Tesla","Amazon","Microsoft","Netflix","Twitter"]
    TOPICS   = ["AI","Climate","Sports","Politics","Music","Gaming","Health","Finance"]
    HASHTAGS = {
        "Apple"    : ["#Apple","#iPhone","#MacBook","#WWDC","#iOS"],
        "Samsung"  : ["#Samsung","#Galaxy","#Android","#SamsungPhone"],
        "Google"   : ["#Google","#Pixel","#Android","#GoogleAI"],
        "Tesla"    : ["#Tesla","#ElonMusk","#EV","#Autopilot"],
        "Amazon"   : ["#Amazon","#AWS","#PrimeDay","#Alexa"],
        "Microsoft": ["#Microsoft","#Azure","#Windows","#Copilot"],
        "Netflix"  : ["#Netflix","#Streaming","#NetflixAndChill","#Series"],
        "Twitter"  : ["#Twitter","#X","#SocialMedia","#Tweet"],
        "AI"       : ["#AI","#ChatGPT","#MachineLearning","#DeepLearning"],
        "Climate"  : ["#ClimateChange","#GlobalWarming","#GreenEnergy"],
        "Sports"   : ["#FIFA","#NBA","#Olympics","#Cricket","#Football"],
        "Politics" : ["#Election","#Democracy","#Government","#Vote"],
        "Music"    : ["#Music","#Grammy","#NewSong","#Spotify"],
        "Gaming"   : ["#Gaming","#PS5","#Xbox","#Nintendo","#Steam"],
        "Health"   : ["#Health","#Fitness","#Wellness","#MentalHealth"],
        "Finance"  : ["#Bitcoin","#StockMarket","#Crypto","#Investing"],
    }

    # Sentiment-weighted tweet templates
    POS_TWEETS = [
        "Absolutely love the new {brand} product! Best purchase ever 🔥",
        "Just tried {brand} and wow, completely blown away! 😍",
        "{brand} customer service is top notch. Really impressed! ✅",
        "The quality of {brand} is unmatched. Highly recommend! 👌",
        "So happy with my {brand} experience today 😊",
        "Incredible innovation from {brand} as always! 🚀",
        "{brand} never disappoints. 10/10 would recommend 💯",
        "Just upgraded to the new {brand} model and it's a game changer!",
        "Why didn't I switch to {brand} sooner?! Life changing 🌟",
        "{brand} is setting the bar really high. Proud to be a fan!",
        "Great work by {brand} team! This feature is exactly what I needed",
        "Big fan of everything {brand} is doing lately! Keep it up 👏",
        "{brand} really listened to feedback. New update is perfect 🙌",
        "This {brand} product has exceeded all my expectations!",
        "Shoutout to {brand} for making life so much easier! ❤️",
    ]
    NEG_TWEETS = [
        "{brand} app keeps crashing. Really frustrated with this 😤",
        "Terrible experience with {brand} today. Not worth the money",
        "{brand} customer support is the worst. Never buying again 😡",
        "Huge disappointment from {brand}. Expected so much more 😞",
        "{brand} dropped the ball this time. Very poor quality",
        "Fed up with {brand} bugs and glitches. Fix your product!",
        "Worst purchase I've made was {brand}. Avoid at all costs 👎",
        "{brand} keeps getting worse every update. What happened??",
        "Overpriced and underwhelming. {brand} you need to do better",
        "Another day, another {brand} failure. So disappointing 🙄",
        "{brand} doesn't care about its users anymore. Shameful",
        "Regret buying {brand}. Total waste of money 💸",
        "{brand} privacy issues are seriously concerning. Not okay",
        "Unacceptable service from {brand}. Will never use again",
        "{brand} billing me wrongly AGAIN. Third time this month! 😤",
    ]
    NEU_TWEETS = [
        "Just heard about {brand}'s new announcement. What do you think?",
        "{brand} released a new update. Haven't tried it yet",
        "Interesting move by {brand}. Time will tell if it works",
        "Has anyone else noticed {brand}'s recent changes?",
        "Looking for reviews on {brand}. Worth the upgrade?",
        "{brand} seems to be shifting strategy. Thoughts?",
        "Considering switching to {brand}. Pros and cons?",
        "Read an article about {brand} today. Pretty informative",
        "{brand} stock is moving today. Watching closely",
        "Anyone have experience with {brand}? Need advice",
        "Comparing {brand} with competitors. Both have merits",
        "{brand} announced new features. Will test them soon",
        "Mixed feelings about {brand} new direction tbh",
        "{brand} event happening next week. Staying tuned",
        "Just learned about {brand}. Still forming my opinion",
    ]

    def gen_tweet(brand_or_topic, sentiment_label):
        pool = {"positive": POS_TWEETS,
                "negative": NEG_TWEETS,
                "neutral" : NEU_TWEETS}[sentiment_label]
        text   = random.choice(pool).format(brand=brand_or_topic)
        htags  = random.sample(HASHTAGS.get(brand_or_topic, ["#Trending"]), k=min(2, len(HASHTAGS.get(brand_or_topic,["#Trending"]))))
        return text + "  " + "  ".join(htags)

    # Generate rows
    rows = []
    entities    = BRANDS + TOPICS
    entity_prob = np.array([0.12]*len(BRANDS) + [0.025]*len(TOPICS))
    entity_prob /= entity_prob.sum()

    sent_labels = np.random.choice(
        ["positive","negative","neutral"], N, p=[0.45, 0.30, 0.25]
    )
    entities_chosen = np.random.choice(entities, N, p=entity_prob)

    for i in range(N):
        entity = entities_chosen[i]
        slabel = sent_labels[i]
        text   = gen_tweet(entity, slabel)

        # Random metadata
        date   = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(np.random.randint(0,365)))
        hour   = int(np.random.choice(range(24),
                     p=np.array([1,1,1,1,1,1,2,4,5,5,5,4,4,4,4,5,6,6,5,4,3,3,2,1],dtype=float)/
                       np.array([1,1,1,1,1,1,2,4,5,5,5,4,4,4,4,5,6,6,5,4,3,3,2,1],dtype=float).sum()))
        likes  = max(0, int(np.random.lognormal(3, 1.5)))
        rtweet = max(0, int(np.random.lognormal(2, 1.5)))
        followers= max(10, int(np.random.lognormal(6, 1.5)))
        location = random.choice(["USA","UK","India","Canada","Australia",
                                  "Germany","France","Brazil","Japan","Unknown"])
        rows.append({
            "tweet_id"   : 1000000 + i,
            "text"       : text,
            "entity"     : entity,
            "entity_type": "Brand" if entity in BRANDS else "Topic",
            "sentiment"  : slabel,
            "date"       : date.strftime("%Y-%m-%d"),
            "hour"       : hour,
            "likes"      : likes,
            "retweets"   : rtweet,
            "followers"  : followers,
            "location"   : location,
        })

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(CSV_PATH, index=False)
    print(f"  [OK] Dataset saved  → {CSV_PATH}")
    print(f"       Shape          : {df_raw.shape}")
else:
    df_raw = pd.read_csv(CSV_PATH)
    print(f"  [OK] Dataset loaded → {CSV_PATH}  {df_raw.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 ── PREPROCESSING & NLP SENTIMENT SCORING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  STEP 2 — TEXT PREPROCESSING & SENTIMENT SCORING")
print("=" * 70)

df = df_raw.copy()

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # URLs
    text = re.sub(r"@\w+", "", text)                    # mentions
    text = re.sub(r"#(\w+)", r"\1", text)               # keep hashtag words
    text = re.sub(r"[^a-z\s]", " ", text)              # remove special chars
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

# VADER Sentiment Scores
sia = SentimentIntensityAnalyzer()
def vader_scores(text):
    s = sia.polarity_scores(text)
    return pd.Series([s["pos"], s["neg"], s["neu"], s["compound"]],
                     index=["vader_pos","vader_neg","vader_neu","vader_compound"])

vader_df = df["clean_text"].apply(vader_scores)
df = pd.concat([df, vader_df], axis=1)

# VADER label
def vader_label(score):
    if score >= 0.05:  return "positive"
    elif score <= -0.05: return "negative"
    else:              return "neutral"

df["vader_label"] = df["vader_compound"].apply(vader_label)

# TextBlob Sentiment
df["tb_polarity"]    = df["clean_text"].apply(lambda t: TextBlob(t).sentiment.polarity)
df["tb_subjectivity"]= df["clean_text"].apply(lambda t: TextBlob(t).sentiment.subjectivity)

# Engagement score
df["engagement"] = df["likes"] + df["retweets"] * 2

print(f"  Tweets processed    : {len(df)}")
print(f"  Original sentiment  :\n{df['sentiment'].value_counts().to_string()}")
print(f"\n  VADER predicted     :\n{df['vader_label'].value_counts().to_string()}")
print(f"\n  VADER Compound avg  : {df['vader_compound'].mean():.4f}")
print(f"  TextBlob Polarity   : {df['tb_polarity'].mean():.4f}")
print(f"  TextBlob Subjectivity: {df['tb_subjectivity'].mean():.4f}")

# Accuracy vs ground truth
from sklearn.metrics import accuracy_score, classification_report
# Map labels
label_map = {"positive":1,"neutral":0,"negative":-1}
y_true = df["sentiment"].map(label_map)
y_pred = df["vader_label"].map(label_map)
acc    = accuracy_score(y_true, y_pred)
print(f"\n  VADER Accuracy (vs ground truth): {acc*100:.2f}%")
print(f"\n  Classification Report:\n{classification_report(df['sentiment'], df['vader_label'])}")

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STYLE
# ─────────────────────────────────────────────────────────────────────────────
BG   = "#0d0d1a"
AXBG = "#12122a"
C1,C2,C3,C4,C5,C6 = "#7c6aff","#ff6b9d","#00d9c0","#ffd166","#06d6a0","#ef476f"
SENT_COLORS = {"positive": C5, "neutral": C4, "negative": C6}
PAL = [C1,C2,C3,C4,C5,C6]

plt.rcParams.update({
    "figure.facecolor" : BG, "axes.facecolor": AXBG,
    "axes.edgecolor"   : "#333355", "axes.labelcolor": "#ccccee",
    "axes.titlesize"   : 13, "axes.titleweight": "bold",
    "axes.titlecolor"  : "#ffffff", "xtick.color": "#9999bb",
    "ytick.color"      : "#9999bb", "text.color": "#ddddff",
    "grid.color"       : "#1e1e3a", "grid.linestyle": "--",
    "grid.alpha"       : 0.7, "legend.framealpha": 0.2,
    "legend.labelcolor": "white", "font.family": "DejaVu Sans",
})

def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  [SAVED] {name}")

def no_spine(ax):
    ax.spines[["top","right"]].set_visible(False)

print("\n" + "=" * 70)
print("  STEP 3 — GENERATING CHARTS")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# CHART 1 ── Sentiment Overview Dashboard
# ─────────────────────────────────────────────────────────────────────────────
print("  Generating Chart 1 — Sentiment Overview ...")
fig = plt.figure(figsize=(22, 12))
fig.patch.set_facecolor(BG)
fig.suptitle("Social Media Sentiment Analysis — Overview Dashboard",
             fontsize=19, fontweight="bold", color="white", y=1.01)
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.40)

# Donut chart — overall sentiment
ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(AXBG)
sv = df["sentiment"].value_counts()
colors_sv = [SENT_COLORS[k] for k in sv.index]
wedges, texts, autos = ax.pie(
    sv.values, labels=sv.index, colors=colors_sv,
    autopct="%1.1f%%", startangle=90, pctdistance=0.75,
    wedgeprops={"edgecolor":"#0d0d1a","linewidth":2.5,"width":0.5},
    textprops={"color":"white","fontsize":10,"fontweight":"bold"}
)
ax.set_title("Overall Sentiment Distribution")

# VADER compound score distribution
ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor(AXBG)
for label, color in SENT_COLORS.items():
    subset = df[df["sentiment"]==label]["vader_compound"]
    subset.plot.kde(ax=ax, color=color, lw=2, label=label.capitalize())
    ax.fill_between(
        np.linspace(subset.min(), subset.max(), 200),
        __import__("scipy").stats.gaussian_kde(subset)(
            np.linspace(subset.min(), subset.max(), 200)),
        alpha=0.12, color=color
    )
ax.axvline(0, color="#ffffff44", lw=1, ls="--")
ax.set_title("VADER Compound Score Distribution")
ax.set_xlabel("Compound Score (−1 = Neg, +1 = Pos)")
ax.legend(fontsize=8); no_spine(ax); ax.grid(axis="y")

# Sentiment count bar
ax = fig.add_subplot(gs[0, 2]); ax.set_facecolor(AXBG)
sv_sorted = df["sentiment"].value_counts().reindex(["positive","neutral","negative"])
bars = ax.bar(sv_sorted.index, sv_sorted.values,
              color=[SENT_COLORS[k] for k in sv_sorted.index],
              edgecolor="#ffffff15", width=0.6)
for b, v in zip(bars, sv_sorted.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+15,
            f"{v}\n({v/len(df)*100:.1f}%)",
            ha="center", color="white", fontweight="bold", fontsize=9)
ax.set_title("Sentiment Count"); ax.set_ylabel("Number of Tweets")
no_spine(ax); ax.grid(axis="y"); ax.set_ylim(0, sv_sorted.max()*1.22)

# TextBlob polarity vs subjectivity scatter
ax = fig.add_subplot(gs[0, 3]); ax.set_facecolor(AXBG)
for label, color in SENT_COLORS.items():
    sub = df[df["sentiment"]==label]
    ax.scatter(sub["tb_polarity"], sub["tb_subjectivity"],
               alpha=0.35, s=12, color=color, label=label.capitalize())
ax.set_title("Polarity vs Subjectivity (TextBlob)")
ax.set_xlabel("Polarity"); ax.set_ylabel("Subjectivity")
ax.legend(fontsize=8); no_spine(ax); ax.grid(alpha=0.3)
ax.axvline(0, color="#ffffff33", lw=1, ls="--")

# Sentiment by entity type
ax = fig.add_subplot(gs[1, 0:2]); ax.set_facecolor(AXBG)
et_sent = df.groupby(["entity_type","sentiment"]).size().unstack(fill_value=0)
et_pct  = et_sent.div(et_sent.sum(axis=1), axis=0) * 100
x_pos   = np.arange(len(et_pct))
w = 0.28
for i, (label, color) in enumerate(SENT_COLORS.items()):
    if label in et_pct.columns:
        bars = ax.bar(x_pos + (i-1)*w, et_pct[label], w,
                      label=label.capitalize(), color=color, edgecolor="#ffffff15")
        for b, v in zip(bars, et_pct[label]):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.4,
                    f"{v:.0f}%", ha="center", color="white", fontsize=8)
ax.set_xticks(x_pos); ax.set_xticklabels(et_pct.index)
ax.set_title("Sentiment Distribution by Entity Type")
ax.set_ylabel("Percentage (%)"); ax.legend(fontsize=8)
no_spine(ax); ax.grid(axis="y"); ax.set_ylim(0, 75)

# Top engaged tweets
ax = fig.add_subplot(gs[1, 2:]); ax.set_facecolor(AXBG)
eng_sent = df.groupby("sentiment")["engagement"].agg(["mean","median","max"])
x_pos = np.arange(3)
w = 0.28
labels_e = ["positive","neutral","negative"]
for i, (metric, color) in enumerate(zip(["mean","median","max"],[C1,C3,C4])):
    vals = [eng_sent.loc[s,metric] if s in eng_sent.index else 0 for s in labels_e]
    bars = ax.bar(x_pos + (i-1)*w, vals, w, label=metric.capitalize(),
                  color=color, edgecolor="#ffffff15")
ax.set_xticks(x_pos); ax.set_xticklabels([l.capitalize() for l in labels_e])
ax.set_title("Engagement Score by Sentiment (Mean/Median/Max)")
ax.set_ylabel("Engagement Score"); ax.legend(fontsize=8)
no_spine(ax); ax.grid(axis="y")

save_fig(fig, "01_sentiment_overview.png")

# ─────────────────────────────────────────────────────────────────────────────
# CHART 2 ── Brand & Topic Sentiment Heatmap
# ─────────────────────────────────────────────────────────────────────────────
print("  Generating Chart 2 — Brand & Topic Sentiment ...")
fig, axes = plt.subplots(1, 2, figsize=(22, 9))
fig.patch.set_facecolor(BG)
fig.suptitle("Sentiment Patterns by Brand & Topic",
             fontsize=16, fontweight="bold", color="white", y=1.02)

# Brand sentiment heatmap
ax = axes[0]; ax.set_facecolor(AXBG)
brands_df = df[df["entity_type"]=="Brand"]
brand_sent = brands_df.groupby(["entity","sentiment"]).size().unstack(fill_value=0)
brand_pct  = brand_sent.div(brand_sent.sum(axis=1), axis=0) * 100
brand_pct  = brand_pct.reindex(columns=["positive","neutral","negative"], fill_value=0)
sns.heatmap(brand_pct, ax=ax, cmap="RdYlGn", annot=True, fmt=".1f",
            linewidths=0.8, linecolor="#0d0d1a",
            annot_kws={"size":10,"weight":"bold","color":"black"},
            cbar_kws={"label":"Percentage (%)"})
ax.set_title("Sentiment Heatmap — Brands (%)")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Brand")
ax.tick_params(colors="white")
ax.set_xticklabels(ax.get_xticklabels(), color="white", rotation=0)
ax.set_yticklabels(ax.get_yticklabels(), color="white", rotation=0)

# Topic sentiment heatmap
ax = axes[1]; ax.set_facecolor(AXBG)
topics_df  = df[df["entity_type"]=="Topic"]
topic_sent = topics_df.groupby(["entity","sentiment"]).size().unstack(fill_value=0)
topic_pct  = topic_sent.div(topic_sent.sum(axis=1), axis=0) * 100
topic_pct  = topic_pct.reindex(columns=["positive","neutral","negative"], fill_value=0)
sns.heatmap(topic_pct, ax=ax, cmap="RdYlGn", annot=True, fmt=".1f",
            linewidths=0.8, linecolor="#0d0d1a",
            annot_kws={"size":10,"weight":"bold","color":"black"},
            cbar_kws={"label":"Percentage (%)"})
ax.set_title("Sentiment Heatmap — Topics (%)")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Topic")
ax.tick_params(colors="white")
ax.set_xticklabels(ax.get_xticklabels(), color="white", rotation=0)
ax.set_yticklabels(ax.get_yticklabels(), color="white", rotation=0)

plt.tight_layout(pad=3)
save_fig(fig, "02_brand_topic_heatmap.png")

# ─────────────────────────────────────────────────────────────────────────────
# CHART 3 ── Word Clouds (Positive / Negative / Neutral)
# ─────────────────────────────────────────────────────────────────────────────
print("  Generating Chart 3 — Word Clouds ...")
STOP = set(stopwords.words("english"))
STOP.update(["brand","would","could","also","one","get","got",
             "even","said","like","just","still","will","im","ive"])

def make_wordcloud(texts, colormap, bg="#12122a"):
    combined = " ".join(texts)
    wc = WordCloud(
        width=800, height=400, background_color=bg,
        colormap=colormap, stopwords=STOP,
        max_words=80, prefer_horizontal=0.9,
        collocations=False
    ).generate(combined)
    return wc

fig, axes = plt.subplots(1, 3, figsize=(22, 7))
fig.patch.set_facecolor(BG)
fig.suptitle("Word Clouds — Positive / Neutral / Negative Tweets",
             fontsize=16, fontweight="bold", color="white", y=1.02)

configs = [
    ("positive", "Greens",  "✅ Positive Sentiment"),
    ("neutral",  "YlOrBr",  "⚪ Neutral Sentiment"),
    ("negative", "Reds",    "❌ Negative Sentiment"),
]
for ax, (label, cmap, title) in zip(axes, configs):
    texts = df[df["sentiment"]==label]["clean_text"].tolist()
    if texts:
        wc = make_wordcloud(texts, cmap)
        ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title, color="white", fontsize=13, fontweight="bold")
    ax.axis("off")
    ax.set_facecolor("#12122a")

plt.tight_layout(pad=2)
save_fig(fig, "03_word_clouds.png")

# ─────────────────────────────────────────────────────────────────────────────
# CHART 4 ── Time Series Sentiment Trends
# ─────────────────────────────────────────────────────────────────────────────
print("  Generating Chart 4 — Time Series Trends ...")
df["date_dt"] = pd.to_datetime(df["date"])
df["month"]   = df["date_dt"].dt.to_period("M").astype(str)
df["week"]    = df["date_dt"].dt.isocalendar().week.astype(int)

fig, axes = plt.subplots(2, 2, figsize=(22, 12))
fig.patch.set_facecolor(BG)
fig.suptitle("Temporal Sentiment Patterns — Trends Over Time",
             fontsize=16, fontweight="bold", color="white", y=1.01)

# Monthly trend
ax = axes[0,0]; ax.set_facecolor(AXBG)
monthly = df.groupby(["month","sentiment"]).size().unstack(fill_value=0)
monthly_pct = monthly.div(monthly.sum(axis=1), axis=0) * 100
for label, color in SENT_COLORS.items():
    if label in monthly_pct.columns:
        vals = monthly_pct[label].values
        ax.plot(range(len(monthly_pct)), vals, color=color,
                lw=2.5, marker="o", markersize=4, label=label.capitalize())
        ax.fill_between(range(len(monthly_pct)), vals, alpha=0.1, color=color)
ax.set_xticks(range(len(monthly_pct)))
ax.set_xticklabels(monthly_pct.index, rotation=45, ha="right", fontsize=7)
ax.set_title("Monthly Sentiment Trend")
ax.set_ylabel("Percentage (%)"); ax.legend(fontsize=8)
no_spine(ax); ax.grid(alpha=0.4)

# Hourly pattern
ax = axes[0,1]; ax.set_facecolor(AXBG)
hourly = df.groupby(["hour","sentiment"]).size().unstack(fill_value=0)
hourly_pct = hourly.div(hourly.sum(axis=1), axis=0) * 100
for label, color in SENT_COLORS.items():
    if label in hourly_pct.columns:
        ax.plot(hourly_pct.index, hourly_pct[label],
                color=color, lw=2, label=label.capitalize())
        ax.fill_between(hourly_pct.index, hourly_pct[label], alpha=0.1, color=color)
ax.set_title("Hourly Sentiment Pattern (24H)")
ax.set_xlabel("Hour of Day"); ax.set_ylabel("Percentage (%)")
ax.set_xticks(range(0,24,2)); ax.legend(fontsize=8)
no_spine(ax); ax.grid(alpha=0.4)

# VADER score over months
ax = axes[1,0]; ax.set_facecolor(AXBG)
monthly_compound = df.groupby("month")["vader_compound"].agg(["mean","std"])
x = range(len(monthly_compound))
ax.plot(x, monthly_compound["mean"], color=C1, lw=2.5, marker="o",
        markersize=5, label="Avg VADER Score")
ax.fill_between(x,
    monthly_compound["mean"] - monthly_compound["std"],
    monthly_compound["mean"] + monthly_compound["std"],
    alpha=0.2, color=C1, label="±1 Std Dev")
ax.axhline(0, color="#ffffff44", lw=1, ls="--")
ax.set_xticks(list(x)); ax.set_xticklabels(monthly_compound.index, rotation=45, ha="right", fontsize=7)
ax.set_title("Average VADER Compound Score Over Time")
ax.set_ylabel("Compound Score"); ax.legend(fontsize=8)
no_spine(ax); ax.grid(alpha=0.4)

# Tweet volume by month
ax = axes[1,1]; ax.set_facecolor(AXBG)
vol_month = df.groupby(["month","sentiment"]).size().unstack(fill_value=0)
bottom = np.zeros(len(vol_month))
for label, color in SENT_COLORS.items():
    if label in vol_month.columns:
        ax.bar(range(len(vol_month)), vol_month[label], bottom=bottom,
               color=color, label=label.capitalize(), edgecolor="#ffffff08", width=0.8)
        bottom += vol_month[label].values
ax.set_xticks(range(len(vol_month)))
ax.set_xticklabels(vol_month.index, rotation=45, ha="right", fontsize=7)
ax.set_title("Tweet Volume by Month (Stacked)")
ax.set_ylabel("Number of Tweets"); ax.legend(fontsize=8)
no_spine(ax); ax.grid(axis="y")

plt.tight_layout(pad=3)
save_fig(fig, "04_time_series_trends.png")

# ─────────────────────────────────────────────────────────────────────────────
# CHART 5 ── Top Words per Sentiment (Bar chart)
# ─────────────────────────────────────────────────────────────────────────────
print("  Generating Chart 5 — Top Words per Sentiment ...")
fig, axes = plt.subplots(1, 3, figsize=(22, 8))
fig.patch.set_facecolor(BG)
fig.suptitle("Top 15 Most Frequent Words by Sentiment Category",
             fontsize=16, fontweight="bold", color="white", y=1.02)

for ax, (label, color, title) in zip(axes, [
    ("positive", C5, "✅ Positive"),
    ("neutral",  C4, "⚪ Neutral"),
    ("negative", C6, "❌ Negative"),
]):
    ax.set_facecolor(AXBG)
    texts = df[df["sentiment"]==label]["clean_text"].str.split().explode()
    words = [w for w in texts if w not in STOP and len(w) > 2]
    top15 = Counter(words).most_common(15)
    if not top15:
        ax.text(0.5, 0.5, "No words available",
                ha="center", va="center", transform=ax.transAxes,
                color="white", fontsize=11)
        ax.set_title(title, color="white", fontsize=13, fontweight="bold")
        ax.set_xlabel("Word Frequency"); no_spine(ax); ax.grid(axis="x")
        continue
    words_list = [w for w,_ in top15]
    counts     = [c for _,c in top15]
    words_list.reverse(); counts.reverse()

    bars = ax.barh(words_list, counts, color=color,
                   alpha=0.85, edgecolor="#ffffff15", height=0.7)
    for b, v in zip(bars, counts):
        ax.text(v + max(counts)*0.01, b.get_y()+b.get_height()/2,
                str(v), va="center", color="white", fontsize=8)
    ax.set_title(title, color="white", fontsize=13, fontweight="bold")
    ax.set_xlabel("Word Frequency"); no_spine(ax); ax.grid(axis="x")

plt.tight_layout(pad=3)
save_fig(fig, "05_top_words_per_sentiment.png")

# ─────────────────────────────────────────────────────────────────────────────
# CHART 6 ── Geographic & Brand Sentiment Analysis
# ─────────────────────────────────────────────────────────────────────────────
print("  Generating Chart 6 — Geographic & Brand Analysis ...")
fig, axes = plt.subplots(2, 2, figsize=(22, 13))
fig.patch.set_facecolor(BG)
fig.suptitle("Geographic & Brand-Level Sentiment Deep Dive",
             fontsize=16, fontweight="bold", color="white", y=1.01)

# Geo sentiment
ax = axes[0,0]; ax.set_facecolor(AXBG)
geo = df.groupby(["location","sentiment"]).size().unstack(fill_value=0)
geo_pct = geo.div(geo.sum(axis=1), axis=0)*100
geo_pct = geo_pct.reindex(columns=["positive","neutral","negative"],fill_value=0)
geo_pct.sort_values("positive", ascending=True, inplace=True)
left_vals = np.zeros(len(geo_pct))
for label, color in SENT_COLORS.items():
    ax.barh(geo_pct.index, geo_pct[label], left=left_vals,
            color=color, label=label.capitalize(), edgecolor="#ffffff08")
    left_vals += geo_pct[label].values
ax.set_title("Sentiment Distribution by Location (%)"); ax.set_xlabel("%")
ax.legend(fontsize=9, loc="lower right"); no_spine(ax); ax.grid(axis="x")
ax.set_xlim(0,100)

# Brand net sentiment score (positive - negative %)
ax = axes[0,1]; ax.set_facecolor(AXBG)
brand_df = df[df["entity_type"]=="Brand"]
brand_net = brand_df.groupby("entity").apply(
    lambda x: (x["sentiment"]=="positive").mean()*100 -
              (x["sentiment"]=="negative").mean()*100
).sort_values()
colors_net = [C5 if v>=0 else C6 for v in brand_net.values]
bars = ax.barh(brand_net.index, brand_net.values, color=colors_net, edgecolor="#ffffff15")
ax.axvline(0, color="#aaaacc", lw=1)
for b, v in zip(bars, brand_net.values):
    ax.text(v+(1 if v>=0 else -1), b.get_y()+b.get_height()/2,
            f"{v:+.1f}%", va="center",
            ha="left" if v>=0 else "right",
            color="white", fontsize=9)
ax.set_title("Net Sentiment Score by Brand (Pos% − Neg%)")
ax.set_xlabel("Net Sentiment (%)"); no_spine(ax); ax.grid(axis="x")

# VADER avg per brand
ax = axes[1,0]; ax.set_facecolor(AXBG)
brand_vader = brand_df.groupby("entity")["vader_compound"].mean().sort_values()
colors_v    = [C5 if v>=0 else C6 for v in brand_vader.values]
bars = ax.barh(brand_vader.index, brand_vader.values, color=colors_v, edgecolor="#ffffff15")
ax.axvline(0, color="#aaaacc", lw=1)
for b, v in zip(bars, brand_vader.values):
    ax.text(v+(0.005 if v>=0 else -0.005), b.get_y()+b.get_height()/2,
            f"{v:+.3f}", va="center",
            ha="left" if v>=0 else "right",
            color="white", fontsize=9)
ax.set_title("Average VADER Score by Brand")
ax.set_xlabel("VADER Compound Score"); no_spine(ax); ax.grid(axis="x")

# Engagement by brand & sentiment
ax = axes[1,1]; ax.set_facecolor(AXBG)
brand_eng = brand_df.groupby(["entity","sentiment"])["engagement"].mean().unstack(fill_value=0)
brand_eng = brand_eng.reindex(columns=["positive","neutral","negative"], fill_value=0)
x_br = np.arange(len(brand_eng))
w_br = 0.28
for i,(label,color) in enumerate(SENT_COLORS.items()):
    if label in brand_eng.columns:
        ax.bar(x_br+(i-1)*w_br, brand_eng[label], w_br,
               label=label.capitalize(), color=color, edgecolor="#ffffff15")
ax.set_xticks(x_br); ax.set_xticklabels(brand_eng.index, rotation=20, ha="right")
ax.set_title("Avg Engagement per Brand by Sentiment")
ax.set_ylabel("Avg Engagement Score")
ax.legend(fontsize=8); no_spine(ax); ax.grid(axis="y")

plt.tight_layout(pad=3)
save_fig(fig, "06_geo_brand_analysis.png")

# ─────────────────────────────────────────────────────────────────────────────
# CHART 7 ── Final Summary Dashboard
# ─────────────────────────────────────────────────────────────────────────────
print("  Generating Chart 7 — Summary Dashboard ...")
fig = plt.figure(figsize=(24, 14))
fig.patch.set_facecolor(BG)
fig.suptitle(
    "Sentiment Analysis — Final Summary Dashboard  |  Prodigy InfoTech Task-04",
    fontsize=19, fontweight="bold", color="white", y=1.01
)
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.52, wspace=0.42)

# ── KPI cards
ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(AXBG); ax.axis("off")
pos_pct = (df["sentiment"]=="positive").mean()*100
neg_pct = (df["sentiment"]=="negative").mean()*100
neu_pct = (df["sentiment"]=="neutral").mean()*100
avg_vdr = df["vader_compound"].mean()
avg_pol = df["tb_polarity"].mean()
avg_sub = df["tb_subjectivity"].mean()
kpis = [
    ("Positive",     f"{pos_pct:.1f}%", C5),
    ("Negative",     f"{neg_pct:.1f}%", C6),
    ("Neutral",      f"{neu_pct:.1f}%", C4),
    ("VADER Score",  f"{avg_vdr:+.3f}", C1),
    ("Polarity",     f"{avg_pol:+.3f}", C3),
    ("Subjectivity", f"{avg_sub:.3f}",  C2),
]
for idx,(name,val,color) in enumerate(kpis):
    col = idx % 2
    row = idx // 2
    ax.text(col*0.52+0.04, 0.92-row*0.35, name,
            fontsize=10, color="#aaaacc", transform=ax.transAxes, va="top")
    ax.text(col*0.52+0.04, 0.80-row*0.35, val,
            fontsize=19, fontweight="bold", color=color,
            transform=ax.transAxes, va="top")
ax.set_title("Key Metrics", color="white")

# ── Top brand net sentiment
ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor(AXBG)
brand_net_sorted = brand_net.sort_values(ascending=True)
colors_b = [C5 if v>=0 else C6 for v in brand_net_sorted.values]
ax.barh(brand_net_sorted.index, brand_net_sorted.values,
        color=colors_b, edgecolor="#ffffff15")
ax.axvline(0, color="#aaaacc", lw=1)
ax.set_title("Brand Net Sentiment (Pos−Neg%)")
ax.set_xlabel("Net Score (%)"); no_spine(ax); ax.grid(axis="x")

# ── Sentiment donut
ax = fig.add_subplot(gs[0, 2]); ax.set_facecolor(AXBG)
sv2 = df["sentiment"].value_counts().reindex(["positive","neutral","negative"])
colors_sv2 = [SENT_COLORS[k] for k in sv2.index]
ax.pie(sv2.values, labels=[f"{l.capitalize()}\n{v}" for l,v in zip(sv2.index,sv2.values)],
       colors=colors_sv2, autopct="%1.1f%%", startangle=140,
       wedgeprops={"edgecolor":"#0d0d1a","linewidth":2,"width":0.55},
       textprops={"color":"white","fontsize":9})
ax.set_title("Sentiment Split")

# ── Hourly heatmap of sentiment
ax = fig.add_subplot(gs[0, 3]); ax.set_facecolor(AXBG)
hour_sent = df.groupby(["hour","sentiment"]).size().unstack(fill_value=0)
hour_sent = hour_sent.reindex(columns=["positive","neutral","negative"],fill_value=0)
hour_pct2 = hour_sent.div(hour_sent.sum(axis=1),axis=0)*100
sns.heatmap(hour_pct2.T, ax=ax, cmap="YlOrRd",
            annot=False, linewidths=0.2, linecolor=BG,
            cbar_kws={"shrink":0.8, "label":"%"})
ax.set_title("Sentiment % by Hour of Day")
ax.set_xlabel("Hour"); ax.set_ylabel("")
ax.tick_params(colors="white")
ax.set_xticklabels(ax.get_xticklabels(), color="white", fontsize=6, rotation=90)
ax.set_yticklabels(ax.get_yticklabels(), color="white", rotation=0)

# ── Monthly compound trend
ax = fig.add_subplot(gs[1, 0:2]); ax.set_facecolor(AXBG)
mc = monthly_compound
xr = range(len(mc))
ax.plot(xr, mc["mean"], color=C1, lw=2.5, marker="o", markersize=5, label="VADER Score")
ax.fill_between(xr, mc["mean"]-mc["std"], mc["mean"]+mc["std"],
                alpha=0.2, color=C1, label="±Std")
ax.axhline(0, color="#ffffff44", lw=1, ls="--", label="Neutral line")
ax.set_xticks(list(xr)); ax.set_xticklabels(mc.index, rotation=45, ha="right", fontsize=7)
ax.set_title("Average VADER Compound Score — Monthly")
ax.set_ylabel("Compound Score"); ax.legend(fontsize=8)
no_spine(ax); ax.grid(alpha=0.4)

# ── Engagement distribution by sentiment (violin)
ax = fig.add_subplot(gs[1, 2:]); ax.set_facecolor(AXBG)
eng_data = [df[df["sentiment"]==s]["engagement"].clip(0,500).values
            for s in ["positive","neutral","negative"]]
parts = ax.violinplot(eng_data, positions=[0,1,2], showmedians=True, showmeans=True)
for i,(pc3,color) in enumerate(zip(parts["bodies"],
                                    [C5,C4,C6])):
    pc3.set_facecolor(color); pc3.set_alpha(0.7)
parts["cmedians"].set_color("white"); parts["cmeans"].set_color(C4)
ax.set_xticks([0,1,2])
ax.set_xticklabels(["Positive","Neutral","Negative"])
ax.set_title("Engagement Distribution by Sentiment (capped 500)")
ax.set_ylabel("Engagement Score"); no_spine(ax); ax.grid(axis="y")

plt.tight_layout(pad=3)
save_fig(fig, "07_summary_dashboard.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 ── FINAL SUMMARY REPORT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  STEP 4 — FINAL INSIGHTS REPORT")
print("=" * 70)
print(f"""
  Dataset              : Twitter-style Social Media ({len(df)} tweets)
  Entities Covered     : {df['entity'].nunique()} (Brands + Topics)
  Date Range           : {df['date'].min()} → {df['date'].max()}

  ── Sentiment Distribution ─────────────────────────────────────
  Positive             : {pos_pct:.1f}%   ({(df['sentiment']=='positive').sum()} tweets)
  Neutral              : {neu_pct:.1f}%   ({(df['sentiment']=='neutral').sum()} tweets)
  Negative             : {neg_pct:.1f}%  ({(df['sentiment']=='negative').sum()} tweets)

  ── NLP Scores ─────────────────────────────────────────────────
  Avg VADER Compound   : {avg_vdr:+.4f}  (range: −1 to +1)
  Avg TextBlob Polarity: {avg_pol:+.4f}
  Avg Subjectivity     : {avg_sub:.4f}
  VADER Accuracy       : {acc*100:.2f}% (vs ground-truth labels)

  ── Top Brands ─────────────────────────────────────────────────
  Most Positive Brand  : {brand_net.idxmax()}  ({brand_net.max():+.1f}% net)
  Most Negative Brand  : {brand_net.idxmin()}  ({brand_net.min():+.1f}% net)

  ── Output Charts ──────────────────────────────────────────────
  01_sentiment_overview.png
  02_brand_topic_heatmap.png
  03_word_clouds.png
  04_time_series_trends.png
  05_top_words_per_sentiment.png
  06_geo_brand_analysis.png
  07_summary_dashboard.png

  Output folder  : {OUTPUT_DIR}
""")
print("=" * 70)
print("  ✅  Task 04 Complete!  7 charts saved to output/ folder.")
print("=" * 70)
