import pandas as pd
import numpy as np

df = pd.read_csv('swiggy.csv') 

def clean_food_data(df):
    
    cols_to_drop = ['Address', 'City']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
    df['Avg ratings'] = pd.to_numeric(df['Avg ratings'], errors='coerce')
    
    df['Avg ratings'] = df['Avg ratings'].fillna(df['Avg ratings'].mean())

    if df['Delivery time'].dtype == 'object':
        df['Delivery time'] = df['Delivery time'].str.extract(r'(\d+)').astype(float)

    df['Food type'] = df['Food type'].str.lower().str.replace('"', '').str.strip()
    
    df.dropna(subset=['Restaurant', 'Food type'], inplace=True)

    df.drop_duplicates(subset=['Restaurant', 'Area'], keep='first', inplace=True)

    return df

df_cleaned = clean_food_data(df)


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


df_cleaned['metadata'] = df_cleaned['Food type'] + " " + df_cleaned['Area']


tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df_cleaned['metadata'])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)


def get_recommendations(restaurant_name):
    try:
        
        idx = df_cleaned[df_cleaned['Restaurant'] == restaurant_name].index[0]
        
        
        sim_scores = list(enumerate(cosine_sim[idx]))
        
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        top_indices = [i[0] for i in sim_scores[1:21]] 
        
        recommendations = df_cleaned.iloc[top_indices].copy()
        
        recommendations = recommendations.sort_values(by='Avg ratings', ascending=False)
        
        print(f"\n{restaurant_name}")
        
        return recommendations[['Restaurant', 'Food type', 'Area', 'Avg ratings']].head(5)
    
    except Exception as e:
        return f"error{e})"

print(get_recommendations('Tandoor Hut'))