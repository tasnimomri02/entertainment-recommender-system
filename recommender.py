import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# --- MOVIE DATA ---
movies = pd.DataFrame([
    {"title": "Inception", "Sci-Fi": 1, "Thriller": 1, "Action": 1, "Drama": 1, "Horror": 0, "Comedy": 0},
    {"title": "Interstellar", "Sci-Fi": 1, "Thriller": 0, "Action": 0, "Drama": 1, "Horror": 0, "Comedy": 0},
    {"title": "Avengers", "Sci-Fi": 1, "Thriller": 0, "Action": 1, "Drama": 0, "Horror": 0, "Comedy": 1},
    {"title": "Black Swan", "Sci-Fi": 0, "Thriller": 1, "Action": 0, "Drama": 1, "Horror": 1, "Comedy": 0},
    {"title": "Smile", "Sci-Fi": 0, "Thriller": 1, "Action": 0, "Drama": 0, "Horror": 1, "Comedy": 0},
    {"title": "The Substance", "Sci-Fi": 1, "Thriller": 1, "Action": 0, "Drama": 1, "Horror": 1, "Comedy": 0},
    {"title": "Home Alone", "Sci-Fi": 0, "Thriller": 0, "Action": 0, "Drama": 0, "Horror": 0, "Comedy": 1},
    {"title": "Spider-Man NWH", "Sci-Fi": 1, "Thriller": 0, "Action": 1, "Drama": 1, "Horror": 0, "Comedy": 1},
    {"title": "Sahbek Rajel", "Sci-Fi": 0, "Thriller": 1, "Action": 1, "Drama": 1, "Horror": 0, "Comedy": 1},
    {"title": "Super Tounsi", "Sci-Fi": 0, "Thriller": 0, "Action": 0, "Drama": 1, "Horror": 0, "Comedy": 1},
])

# --- MUSIC DATA ---
music = pd.DataFrame([
    {"title": "Blinding Lights", "artist": "The Weeknd", "file_name": "blinding_lights.mp3", "start_time": 45, "Pop": 1, "Synth": 1, "RnB": 0, "Rock": 0, "Hip-Hop": 0},
    {"title": "Fein", "artist": "Travis Scott", "file_name": "fein.mp3", "start_time": 22, "Pop": 0, "Synth": 0, "RnB": 0, "Rock": 0, "Hip-Hop": 1},
    {"title": "HUMBLE.", "artist": "Kendrick Lamar", "file_name": "humble.mp3", "start_time": 57, "Pop": 0, "Synth": 0, "RnB": 0, "Rock": 0, "Hip-Hop": 1},
    {"title": "Rap God", "artist": "Eminem", "file_name": "rap_god.mp3", "start_time": 259, "Pop": 0, "Synth": 0, "RnB": 0, "Rock": 0, "Hip-Hop": 1},
    {"title": "Tití Me Preguntó", "artist": "Bad Bunny", "file_name": "titi.mp3", "start_time": 64, "Pop": 1, "Synth": 0, "RnB": 0, "Rock": 0, "Hip-Hop": 1},
    {"title": "Sweater Weather", "artist": "The Neighbourhood", "file_name": "sweater_weather.mp3", "start_time": 107, "Pop": 1, "Synth": 1, "RnB": 0, "Rock": 1, "Hip-Hop": 0},
    {"title": "Levitating", "artist": "Dua Lipa", "file_name": "levitating.mp3", "start_time": 37, "Pop": 1, "Synth": 1, "RnB": 0, "Rock": 0, "Hip-Hop": 0},
    {"title": "Gimme More", "artist": "Britney Spears", "file_name": "gimme_more.mp3", "start_time": 54, "Pop": 1, "Synth": 1, "RnB": 0, "Rock": 0, "Hip-Hop": 0},
    {"title": "Waka Waka", "artist": "Shakira", "file_name": "waka_waka.mp3", "start_time": 63, "Pop": 1, "Synth": 0, "RnB": 0, "Rock": 0, "Hip-Hop": 0},
    {"title": "Billie Jean", "artist": "Michael Jackson", "file_name": "billie_jean.mp3", "start_time": 87, "Pop": 1, "Synth": 1, "RnB": 1, "Rock": 0, "Hip-Hop": 0},
    {"title": "Charger", "artist": "Triangle des Bermudes", "file_name": "charger.mp3", "start_time": 40, "Pop": 1, "Synth": 1, "RnB": 0, "Rock": 0, "Hip-Hop": 1},
    {"title": "On The Floor", "artist": "Jennifer Lopez ft. Pitbull", "file_name": "on_the_floor.mp3", "start_time": 100, "Pop": 1, "Synth": 1, "RnB": 0, "Rock": 0, "Hip-Hop": 1},
    {"title": "B.Y.O.B.", "artist": "System Of A Down", "file_name": "byob.mp3", "start_time": 42, "Pop": 0, "Synth": 0, "RnB": 0, "Rock": 1, "Hip-Hop": 0},
])

def get_genres_from_row(row, df):
    exclude = ["title", "artist", "file_name", "start_time"]
    found = [col for col in df.columns if col not in exclude and row[col] == 1]
    return ", ".join(found)

def get_recommendations(target, df, is_music=False):
    exclude_cols = ["title", "artist", "file_name", "start_time"]
    features = df.drop(columns=[c for c in exclude_cols if c in df.columns])
    
    if isinstance(target, list):
        user_vector = [1 if col in target else 0 for col in features.columns]
    else:
        idx = df[df["title"].str.lower() == target.lower()].index[0]
        user_vector = features.iloc[idx].values
    
    sim = cosine_similarity([user_vector], features)[0]
    scores = sorted(list(enumerate(sim)), key=lambda x: x[1], reverse=True)
    
    results = []
    for i, s in scores:
        row = df.iloc[i]
        if not isinstance(target, list) and row["title"].lower() == target.lower():
            continue
            
        item = {
            "title": row["title"],
            "score": int(round(s * 100)),
            "genres": get_genres_from_row(row, df)
        }
        if is_music:
            item.update({"artist": row["artist"], "file_name": row["file_name"], "start_time": int(row["start_time"])})
        results.append(item)
    
    return results[:5]