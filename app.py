import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Moodify",
    page_icon="🎵",
    layout="centered"
)

# ---------------- LOAD DATA ----------------

df = pd.read_csv("spotify.csv")

# ---------------- CREATE MOOD LABELS ----------------

def mood_label(valence):
    if valence > 0.7:
        return "Happy"
    elif valence > 0.4:
        return "Calm"
    else:
        return "Sad"

df['mood'] = df['valence'].apply(mood_label)

# ---------------- FEATURES ----------------

X = df[['danceability', 'energy', 'tempo', 'valence']]
y = df['mood']

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- MODEL ----------------

model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🎧 Moodify")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Mood Analyzer", "About"]
)

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.markdown("""
    # 🎵 Moodify

    ### AI-Based Music Mood Analyzer
    """)

    st.image(
        "https://images.unsplash.com/photo-1493225457124-a3eb161ffa5f",
        use_container_width=True
    )

    st.write("""
    Discover the emotional vibe of songs using Machine Learning and Spotify audio features.

    This application predicts music mood using:
    - Danceability
    - Energy
    - Tempo
    - Valence
    """)

    st.metric("Model Accuracy", f"{accuracy*100:.2f}%")

# ---------------- MOOD ANALYZER PAGE ----------------

elif page == "Mood Analyzer":

    st.title("🎶 Predict Song Mood")

    danceability = st.slider(
        "Danceability",
        0.0,
        1.0,
        0.5
    )

    energy = st.slider(
        "Energy",
        0.0,
        1.0,
        0.5
    )

    tempo = st.slider(
        "Tempo",
        50.0,
        200.0,
        120.0
    )

    valence = st.slider(
        "Valence",
        0.0,
        1.0,
        0.5
    )

    if st.button("Predict Mood"):

        prediction = model.predict(
            [[danceability, energy, tempo, valence]]
        )

        if prediction[0] == "Happy":
            st.success("😊 Predicted Mood: Happy")

        elif prediction[0] == "Calm":
            st.info("😌 Predicted Mood: Calm")

        else:
            st.error("😢 Predicted Mood: Sad")

    st.subheader("📊 Mood Distribution")

    st.bar_chart(df['mood'].value_counts())

    st.subheader("🎼 Top Genres")

    genre_count = df['track_genre'].value_counts().head(10)

    st.bar_chart(genre_count)

# ---------------- ABOUT PAGE ----------------

elif page == "About":

    st.subheader("📖 About Project")

    st.write("""
    Moodify is an AI-powered Music Mood Analyzer developed using Machine Learning.

    The application analyzes Spotify audio features and predicts emotional mood categories.

    ### Technologies Used
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Machine Learning

    ### Features
    - Mood Prediction
    - Interactive UI
    - Data Visualization
    - Spotify Dataset Analysis
    """)

# ---------------- FOOTER ----------------

st.markdown("---")

st.caption(
    "Built with ❤️ using Python, Streamlit and Machine Learning"
)