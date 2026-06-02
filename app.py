from flask import Flask, render_template, request, jsonify
from recommender import movies, music, get_recommendations

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.json
    query = data.get('query')
    mode = data.get('mode')
    
    if mode == 'movie':
        recs = get_recommendations(query, movies, is_music=False)
        return jsonify({"movies": recs, "music": []})
    else:
        recs = get_recommendations(query, music, is_music=True)
        return jsonify({"movies": [], "music": recs})

if __name__ == '__main__':
    app.run(debug=True)