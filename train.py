"""
Run this file ONCE to train and save the model.
Usage:  python train.py
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from recommender import MusicRecommender

# ──────────────────────────────────────────────
# STEP 0 — Download dataset (if not present)
# ──────────────────────────────────────────────
DATA_PATH = "data/dataset.csv"

def download_sample_data():
    # ← CHANGED (replaced fake data generator with helpful message)
    print("❌ Dataset not found!")
    print("👉 Please download 'dataset.csv' from:")
    print("   https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset")
    print("   and place it inside your  data/  folder")
    sys.exit(1)


# ──────────────────────────────────────────────
# STEP 1 — Visualise the data
# ──────────────────────────────────────────────
def visualize_data(df):
    print("\n📊 Generating data visualisations...")
    os.makedirs("models", exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Music Dataset Analysis", fontsize=16, fontweight='bold')

    # Genre distribution
    if 'genre' in df.columns:
        genre_counts = df['genre'].value_counts()
        axes[0,0].bar(genre_counts.index, genre_counts.values,
                      color=plt.cm.Set3(np.linspace(0,1,len(genre_counts))))
        axes[0,0].set_title("Songs per Genre")
        axes[0,0].tick_params(axis='x', rotation=45)

    # Danceability histogram
    if 'danceability' in df.columns:
        axes[0,1].hist(df['danceability'], bins=30, color='steelblue', edgecolor='white')
        axes[0,1].set_title("Danceability Distribution")

    # Energy vs Valence scatter
    if 'energy' in df.columns and 'valence' in df.columns:
        sc = axes[0,2].scatter(df['energy'], df['valence'],
                               alpha=0.3, c=df['energy'],
                               cmap='viridis', s=5)
        axes[0,2].set_title("Energy vs Valence")
        axes[0,2].set_xlabel("Energy"); axes[0,2].set_ylabel("Valence")
        plt.colorbar(sc, ax=axes[0,2])

    # Tempo distribution
    if 'tempo' in df.columns:
        axes[1,0].hist(df['tempo'], bins=30, color='coral', edgecolor='white')
        axes[1,0].set_title("Tempo Distribution")

    # Popularity distribution
    if 'popularity' in df.columns:
        axes[1,1].hist(df['popularity'], bins=20, color='mediumseagreen', edgecolor='white')
        axes[1,1].set_title("Popularity Distribution")

    # Correlation heatmap
    num_cols = df.select_dtypes(include=[np.number]).columns[:8]
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        sns.heatmap(corr, ax=axes[1,2], cmap='coolwarm', annot=True,
                    fmt='.1f', annot_kws={'size': 7})
        axes[1,2].set_title("Feature Correlation")

    plt.tight_layout()
    plt.savefig("models/data_analysis.png", dpi=150, bbox_inches='tight')
    print("   📈 Plot saved → models/data_analysis.png")
    plt.close()


# ──────────────────────────────────────────────
# STEP 2 — Main training pipeline
# ──────────────────────────────────────────────
def train():
    print("=" * 55)
    print("   🎵  MUSIC RECOMMENDATION SYSTEM — TRAINING")
    print("=" * 55)

    # Prepare data file
    if not os.path.exists(DATA_PATH):
        download_sample_data()
    else:
        print(f"✅ Dataset found at {DATA_PATH}")

    # Initialise recommender
    rec = MusicRecommender()

    # Load & clean
    df = rec.load_data(DATA_PATH)

    # Visualise
    visualize_data(df)

    # Feature engineering
    rec.prepare_features()

    # Train both models
    rec.train_content_based()
    rec.train_collaborative(n_components=50)

    # Save
    rec.save_model()

    # Quick sanity-check
    print("\n🔍 Quick recommendation test...")
    stats = rec.get_stats()
    print(f"   Dataset stats: {stats}")

    # Pick first song name for test
    name_col = rec._find_name_column()
    sample_song = df[name_col].iloc[0]
    recs = rec.recommend_by_song(sample_song, n=5)

    if recs is not None and len(recs) > 0:
        print("\nRecommended Songs:")
        print(recs)

    else:
        print("   (no recommendations returned — check song name column)")

    print("\n" + "=" * 55)
    print("✅  TRAINING COMPLETE!  Now run:  python app.py")
    print("=" * 55)


if __name__ == "__main__":
    train()