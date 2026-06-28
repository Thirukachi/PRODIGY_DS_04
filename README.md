# Prodigy InfoTech — Data Science Internship
## Task 04: Sentiment Analysis — Social Media Data

### 📁 Folder Structure
```
Prodigy_DS_Task04/
├── task04_sentiment_analysis.py    ← Main script (run this)
├── README.md
├── dataset/
│   └── twitter_sentiment.csv       ← Auto-generated if missing
└── output/
    ├── 01_sentiment_overview.png
    ├── 02_brand_topic_heatmap.png
    ├── 03_word_clouds.png
    ├── 04_time_series_trends.png
    ├── 05_top_words_per_sentiment.png
    ├── 06_geo_brand_analysis.png
    └── 07_summary_dashboard.png
```

### 🚀 How to Run (Windows/Mac/Linux)
```
pip install pandas matplotlib seaborn numpy textblob wordcloud nltk scikit-learn scipy
python task04_sentiment_analysis.py
```

### 📊 What the Script Does
1. Auto-generates 3000 Twitter-style tweets (8 Brands + 8 Topics)
2. Text Preprocessing (clean URLs, mentions, hashtags, stopwords)
3. VADER Sentiment Scoring (compound, pos, neg, neu)
4. TextBlob Polarity & Subjectivity Analysis
5. 73% VADER Accuracy vs ground-truth labels
6. Generates 7 professional charts → output/ folder

### 🧰 Libraries
pandas · numpy · matplotlib · seaborn · nltk · textblob · wordcloud · scikit-learn · scipy
