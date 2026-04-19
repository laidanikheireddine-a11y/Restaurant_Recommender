from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app) 

df = pd.read_csv('swiggy.csv').head(5000) 
df['Avg ratings'] = pd.to_numeric(df['Avg ratings'], errors='coerce').fillna(0)
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['Food type'].astype(str) + " " + df['Area'].astype(str))
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

@app.route('/')         
def home():
   return send_from_directory('.', 'index.html')

@app.route('/get_restaurants', methods=['GET'])
def get_restaurants():
    names = df['Restaurant'].unique().tolist()
    return jsonify(names)

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.json
    restaurant_name = data.get('name')
    try:
        idx = df[df['Restaurant'] == restaurant_name].index[0]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        top_indices = [i[0] for i in sim_scores[1:7]]
        results = df.iloc[top_indices][['Restaurant', 'Area', 'Avg ratings', 'Food type']].to_dict(orient='records')
        return jsonify(results)
    except:
        return jsonify({"error": "Restaurant not found"}), 404

if __name__ == '__main__':
    app.run(port=5000)