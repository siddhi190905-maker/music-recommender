import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import joblib
import os
from sklearn.neighbors import NearestNeighbors

class MusicRecommender:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.similarity_matrix = None
        self.svd_model = None
        self.df = None
        self.feature_matrix = None
        self.model_path = "models/"
        self.feature_columns = None   # ← tracks exact columns used at train time

    # ─────────────────────────────────────────
    # 1. LOAD & CLEAN DATA
    # ─────────────────────────────────────────
    def load_data(self, filepath):
        print("📂 Loading dataset...")
        self.df = pd.read_csv(filepath,sep="\t",encoding='latin1')
        print(f"✅ Loaded {len(self.df)} songs")
        print(f"   Columns: {list(self.df.columns)}")
        self._clean_data()
        return self.df

    def _clean_data(self):
        print("\n🧹 Cleaning data...")
        before = len(self.df)
        self.df.drop_duplicates(inplace=True)
        print(f"   Removed {before - len(self.df)} duplicates")

        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        self.df[numeric_cols] = self.df[numeric_cols].fillna(self.df[numeric_cols].median())

        cat_cols = self.df.select_dtypes(include=['object']).columns
        for col in cat_cols:
            self.df[col] = self.df[col].fillna('Unknown')

        print("   ✅ Missing values handled")

    # ─────────────────────────────────────────
    # 2. FEATURE ENGINEERING
    # ─────────────────────────────────────────
    def _build_feature_df(self):
        """Single source of truth for feature construction — used by both train & load."""
        audio_features = [
            'danceability', 'energy', 'loudness', 'speechiness',
            'acousticness', 'instrumentalness', 'liveness',
            'valence', 'tempo', 'duration_ms'
        ]
        available = [f for f in audio_features if f in self.df.columns]
        feature_df = self.df[available].copy()

        # Encode categorical columns — support both 'genre' and 'track_genre'
        for col in ['track_genre', 'genre', 'key', 'mode', 'time_signature']:
            if col in self.df.columns:
                if col not in self.label_encoders:
                    le = LabelEncoder()
                    feature_df[col + '_enc'] = le.fit_transform(self.df[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    feature_df[col + '_enc'] = self.label_encoders[col].transform(
                        self.df[col].astype(str)
                    )

        return feature_df

    def prepare_features(self):
        print("\n⚙️  Preparing features...")
        feature_df = self._build_feature_df()
        self.feature_columns = list(feature_df.columns)    
        self.feature_matrix = self.scaler.fit_transform(feature_df).astype('float32')
        print(f"   Feature matrix shape: {self.feature_matrix.shape}")
        print(f"   Features used: {self.feature_columns}")
        return self.feature_matrix

    # ─────────────────────────────────────────
    # 3. TRAIN — Content-Based Filtering
    # ─────────────────────────────────────────
    

    def train_content_based(self):
        print("\nTraining content-based model (Nearest Neighbors)...")
    
    # Instead of cosine_similarity, we use NearestNeighbors
    # metric='cosine' performs the same math but much more efficiently
        self.nn_model = NearestNeighbors(metric='cosine', algorithm='brute')
        self.nn_model.fit(self.feature_matrix)
    
        print("Model trained successfully using Nearest Neighbors!")

    # ─────────────────────────────────────────
    # 4. TRAIN — Collaborative Filtering (SVD)
    # ─────────────────────────────────────────
    def train_collaborative(self, n_components=50):
        print(f"\n🤝 Training collaborative filtering (SVD, {n_components} components)...")
        sparse = csr_matrix(self.feature_matrix)
        n_components = min(n_components, min(sparse.shape) - 1)
        self.svd_model = TruncatedSVD(n_components=n_components, random_state=42)
        self.svd_model.fit(sparse)
        explained = self.svd_model.explained_variance_ratio_.sum()
        print(f"   Explained variance: {explained:.2%}")
        print("   ✅ Collaborative model trained!")

    # ─────────────────────────────────────────
    # 5. RECOMMEND
    # ─────────────────────────────────────────
    def recommend_by_song(self, song_name, n=5):
    # Fuzzy/partial match (case-insensitive)
        name_col = self._find_name_column()
        mask = self.df[name_col].str.contains(song_name, case=False, na=False)
        matches = self.df[mask]
    
        if matches.empty:
            return []  # app.py checks for falsy value

        idx = matches.index[0]
    # Convert df index to positional index for feature_matrix
        pos = self.df.index.get_loc(idx)
        song_features = self.feature_matrix[pos].reshape(1, -1)

        distances, indices = self.nn_model.kneighbors(song_features, n_neighbors=n+1)
        rec_indices = indices.flatten()[1:]  # skip the song itself

        artist_col = self._find_artist_column()
        recommendations = []
        for pos_i in rec_indices:
            df_idx = self.df.index[pos_i]
            row = self.df.loc[df_idx]
            rec = {
            'song':             str(row.get(name_col, 'Unknown')),
            'artist':           str(row.get(artist_col, 'Unknown')),
            'similarity_score': round(1 - float(distances.flatten()[list(rec_indices).index(pos_i) + 1]), 4)
            }
        if 'track_genre' in self.df.columns:
            rec['genre'] = str(row.get('track_genre', ''))
        elif 'genre' in self.df.columns:
            rec['genre'] = str(row.get('genre', ''))
        recommendations.append(rec)

        return recommendations


    def recommend_by_features(self, features_dict, n=10):
        audio_features = [
            'danceability', 'energy', 'loudness', 'speechiness',
            'acousticness', 'instrumentalness', 'liveness',
            'valence', 'tempo', 'duration_ms'
        ]
        available = [f for f in audio_features if f in self.df.columns]
        input_vec = np.array([[features_dict.get(f, 0) for f in available]])

        # Pad with zeros for any encoded categorical columns
        n_extra = len(self.feature_columns) - len(available)
        if n_extra > 0:
            input_vec = np.hstack([input_vec, np.zeros((1, n_extra))])

        input_scaled = self.scaler.transform(input_vec)
        sims = cosine_similarity(input_scaled, self.feature_matrix)[0]
        top_idx = sims.argsort()[::-1][:n]

        name_col = self._find_name_column()
        recommendations = []
        for matrix_i in top_idx:
            df_idx = self.df.index[matrix_i]
            row = self.df.loc[df_idx]
            rec = {
                'song':             row.get(name_col, 'Unknown'),
                'artist':           row.get(self._find_artist_column(), 'Unknown'),
                'similarity_score': round(float(sims[matrix_i]), 4)
            }
            if 'track_genre' in self.df.columns:
                rec['genre'] = row.get('track_genre', 'Unknown')
            elif 'genre' in self.df.columns:
                rec['genre'] = row.get('genre', 'Unknown')
            recommendations.append(rec)

        return recommendations

    # ─────────────────────────────────────────
    # 6. SAVE / LOAD
    # ─────────────────────────────────────────
    def save_model(self):
        os.makedirs(self.model_path, exist_ok=True)
        joblib.dump(self.nn_model,        f"{self.model_path}nn_model.pkl")       # ← was similarity_matrix
        joblib.dump(self.scaler,          f"{self.model_path}scaler.pkl")
        joblib.dump(self.label_encoders,  f"{self.model_path}label_encoders.pkl")
        joblib.dump(self.svd_model,       f"{self.model_path}svd_model.pkl")
        joblib.dump(self.feature_columns, f"{self.model_path}feature_columns.pkl")
        self.df.to_csv(f"{self.model_path}processed_data.csv", index=False)
        print("\n💾 Model saved to 'models/' folder")

    def load_model(self):
        print("📦 Loading saved model...")
        self.nn_model        = joblib.load(f"{self.model_path}nn_model.pkl")      # ← was similarity_matrix
        self.scaler          = joblib.load(f"{self.model_path}scaler.pkl")
        self.label_encoders  = joblib.load(f"{self.model_path}label_encoders.pkl")
        self.svd_model       = joblib.load(f"{self.model_path}svd_model.pkl")
        self.feature_columns = joblib.load(f"{self.model_path}feature_columns.pkl")
        self.df              = pd.read_csv(f"{self.model_path}processed_data.csv")

        feature_df = self._build_feature_df()
        self.feature_matrix = self.scaler.transform(feature_df)
        print("✅ Model loaded successfully!")
    # ─────────────────────────────────────────
    # 7. HELPERS
    # ─────────────────────────────────────────
    def _find_name_column(self):
        for c in ['track_name', 'name', 'title', 'song_name', 'track']:
            if c in self.df.columns:
                return c
        str_cols = self.df.select_dtypes(include='object').columns
        return str_cols[0] if len(str_cols) else None

    def _find_artist_column(self):
        for c in ['artists', 'artist', 'artist_name', 'performer']:
            if c in self.df.columns:
                return c
        return 'Unknown'

    def get_stats(self):
        stats = {
            'total_songs':   len(self.df),
            'features_used': self.feature_matrix.shape[1] if self.feature_matrix is not None else 0,
        }
        artist_col = self._find_artist_column()
        if artist_col in self.df.columns:
            stats['unique_artists'] = self.df[artist_col].nunique()
        for g in ['track_genre', 'genre']:
            if g in self.df.columns:
                stats['unique_genres'] = self.df[g].nunique()
                break
        return stats