# Chorbify — Intelligent Content Recommender System

Chorbify is an interactive, full-stack web application designed to recommend movies and music based on content features. By leveraging item profiles and mathematical similarity metrics, the system calculates multi-dimensional track and cinema profiles to serve customized recommendation queues in real time.

## Key Features
- **Dual Engine Selection:** Seamless toggle between customized movie filtering and an active music matrix.
- **Mathematical Matrix Matching:** Uses Cosine Similarity vector matching to compute precise recommendations.
- **Dynamic Frontend UX:** High-fidelity web dashboard featuring active animations, floating sound wave elements, and media playback control interfaces.

## Tech Stack & Architecture
- **Backend Framework:** Python / Flask
- **Data Engineering:** Pandas, Vector Arrays
- **Algorithmic Core:** Scikit-Learn (Cosine Similarity metrics)
- **Frontend Presentation:** Vanilla JavaScript, Semantic HTML5, CSS3 Grid Architectures

## Core Algorithmic Logic
The backbone recommendation mechanism vectorizes media attributes across genre frameworks:

```python
# Calculates similarity between user selections and content profiles
sim = cosine_similarity([user_vector], features)[0]
scores = sorted(list(enumerate(sim)), key=lambda x: x[1], reverse=True)
