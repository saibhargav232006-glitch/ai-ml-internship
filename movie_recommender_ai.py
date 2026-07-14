import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

movies_data = {
    'title': [
        'Interstellar', 'Inception', 'The Dark Knight',
        'Avengers Endgame', 'Iron Man', 'Baahubali',
        'RRR', '3 Idiots', 'Dangal', 'Titanic',
        'The Martian', 'Gravity', 'Arrival', 'Joker'
    ],
    'genre': [
        'sci-fi drama space', 'sci-fi thriller action',
        'action thriller crime', 'action superhero adventure',
        'action superhero technology', 'action drama epic historical',
        'action drama historical', 'comedy drama friendship',
        'drama sports biography', 'romance drama historical',
        'sci-fi drama space survival', 'sci-fi drama space thriller',
        'sci-fi drama mystery', 'crime drama thriller'
    ],
    'description': [
        'astronaut travels wormhole space time love family',
        'dream thief steals secrets subconscious mind heist',
        'batman fights joker chaos gotham city dark',
        'avengers time travel infinity stones thanos battle',
        'billionaire builds iron suit fights terrorists technology',
        'prince rises king epic war kingdom river',
        'freedom fighter colonial india action friendship',
        'three engineering students friendship education pressure',
        'father trains daughters wrestling national champion',
        'ship sinks love story poor rich class',
        'astronaut stranded mars survives alone rescue',
        'astronaut debris field earth orbit survival',
        'alien language time communication future linguistics',
        'failed comedian becomes violent criminal gotham'
    ]
}

df = pd.DataFrame(movies_data)
df['combined'] = df['genre'] + ' ' + df['description']

tfidf = TfidfVectorizer(stop_words='english')
matrix = tfidf.fit_transform(df['combined'])
similarity = cosine_similarity(matrix)

def get_ai_explanation(movie1, movie2, genre2):
    prompt = f"""In exactly 2 sentences, explain why someone who liked '{movie1}' would also enjoy '{movie2}' (genre: {genre2}). Be specific about shared themes or mood."""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=100
    )
    return response.choices[0].message.content

def recommend(movie_title, num=3):
    if movie_title not in df['title'].values:
        print(f"Movie not found! Available movies:")
        print(list(df['title'].values))
        return

    idx = df[df['title'] == movie_title].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    top = scores[1:num+1]

    print(f"\n🎬 Because you liked '{movie_title}':\n")
    print("-" * 50)

    for i, (index, score) in enumerate(top):
        title = df['title'][index]
        genre = df['genre'][index]
        print(f"{i+1}. {title}")
        print(f"   Genre: {genre}")
        print(f"   Similarity: {score*100:.1f}%")
        print(f"   Why you'll like it:")
        explanation = get_ai_explanation(movie_title, title, genre)
        print(f"   {explanation}")
        print()

print("=" * 50)
print("AI MOVIE RECOMMENDATION SYSTEM")
print("By Sai Bhargav")
print("=" * 50)

recommend("Interstellar", num=3)

print("=" * 50)
movie = input("Enter a movie name: ")
recommend(movie, num=3)