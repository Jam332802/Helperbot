
from pathlib import Path
from io import StringIO
import random

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# Page setup
# --------------------------------------------------

st.set_page_config(
    page_title="Helperbot AI",
    page_icon="🎮",
    layout="centered"
)

st.title("🎮 Helperbot AI")

st.write(
    "Welcome to Helperbot! Enter a game development request "
    "and AI will predict whether it is about generating a game "
    "idea, improving a game, or exploring game trends."
)

st.divider()


# --------------------------------------------------
# Load the CSV file
# --------------------------------------------------

csv_path = Path(__file__).parent / "tickets.csv"

if not csv_path.exists():
    st.error(
        "We couldn't find tickets.csv. Please place tickets.csv "
        "in the same folder as app.py and try again."
    )
    st.stop()

try:
    csv_contents = csv_path.read_text(encoding="utf-8")
    data = pd.read_csv(StringIO(csv_contents))

except Exception:
    st.error(
        "There was a problem reading tickets.csv. "
        "Please check that it is a valid CSV file."
    )
    st.stop()


# --------------------------------------------------
# Validate the dataset
# --------------------------------------------------

expected_categories = {
    "Game Ideas": 30,
    "Game Improvement": 30,
    "Game Trends": 30
}

required_columns = {"request", "category"}

if not required_columns.issubset(data.columns):
    st.error(
        "Your CSV file must contain these two columns: "
        "request and category."
    )
    st.stop()

if data["request"].isna().any() or data["category"].isna().any():
    st.error(
        "Some requests or categories are missing. "
        "Please fix the empty values in tickets.csv."
    )
    st.stop()

data["request"] = data["request"].astype(str).str.strip()
data["category"] = data["category"].astype(str).str.strip()

if (data["request"] == "").any() or (data["category"] == "").any():
    st.error(
        "Some requests or categories are blank. "
        "Please fill in all values in tickets.csv."
    )
    st.stop()

category_counts = data["category"].value_counts().to_dict()

if len(data) != 90 or category_counts != expected_categories:
    st.error(
        "Your dataset must contain exactly 90 requests: "
        "30 Game Ideas, 30 Game Improvement, and 30 Game Trends. "
        "Please check tickets.csv."
    )
    st.stop()


# --------------------------------------------------
# Train and evaluate the AI model
# --------------------------------------------------

@st.cache_resource
def train_and_evaluate(csv_text):

    dataset = pd.read_csv(StringIO(csv_text))

    X = dataset["request"]
    y = dataset["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_and_evaluate(csv_contents)


# --------------------------------------------------
# Game idea generator
# --------------------------------------------------

def generate_game_idea(user_request):

    request = user_request.lower()

    if "horror" in request or "scary" in request:
        genre = "Horror Survival"

        settings = [
            "an abandoned underwater research station",
            "a town where everyone disappears at midnight",
            "a haunted school that changes every night",
            "a mysterious forest that traps everyone who enters"
        ]

        features = [
            "the monster copies the abilities of players it catches",
            "the environment changes whenever the player looks away",
            "every sound the player makes attracts an enemy",
            "the enemy learns from the player's hiding strategies"
        ]

    elif "fantasy" in request or "magic" in request:
        genre = "Fantasy Adventure"

        settings = [
            "a kingdom floating above the clouds",
            "a forest where magic controls nature",
            "an ancient world ruled by mysterious creatures",
            "a kingdom where nobody remembers the past"
        ]

        features = [
            "players can combine spells to create new abilities",
            "every magical choice changes the world",
            "the player's powers depend on the creatures they meet",
            "players discover hidden powers through exploration"
        ]

    elif "space" in request or "sci-fi" in request:
        genre = "Space Exploration"

        settings = [
            "a distant planet with mysterious life forms",
            "an abandoned spaceship drifting through space",
            "a galaxy where planets mysteriously disappear",
            "a futuristic colony that has lost contact with Earth"
        ]

        features = [
            "the spaceship learns from the player's decisions",
            "every planet has a different rule of physics",
            "aliens adapt to the player's actions",
            "players can discover and combine alien technologies"
        ]

    elif "zombie" in request:
        genre = "Zombie Survival"

        settings = [
            "a city abandoned after a mysterious outbreak",
            "a remote village surrounded by infected creatures",
            "an underground shelter running out of supplies"
        ]

        features = [
            "zombies evolve based on the player's survival strategies",
            "every rescued character has a different survival skill",
            "weather changes how zombies track the player"
        ]

    elif "racing" in request:
        genre = "Adventure Racing"

        settings = [
            "a futuristic city with dangerous racing tracks",
            "an island filled with hidden racing routes",
            "a world where tracks change during every race"
        ]

        features = [
            "players can transform their vehicles during races",
            "every track has secret shortcuts",
            "the environment changes depending on race performance"
        ]

    else:
        genre = "Adventure"

        settings = [
            "a mysterious island full of hidden secrets",
            "a futuristic city with unexplored districts",
            "an ancient world waiting to be discovered",
            "a world where different dimensions overlap"
        ]

        features = [
            "the world changes based on player decisions",
            "players unlock abilities by solving challenges",
            "every character has a secret that changes the story",
            "players can discover hidden areas by experimenting"
        ]

    titles = [
        "The Unknown World",
        "Beyond the Forgotten",
        "Echoes of Tomorrow",
        "The Last Discovery",
        "Shadows of a New World",
        "Worlds Uncovered"
    ]

    goals = [
        "Explore the world, overcome challenges, and uncover its secrets.",
        "Discover what happened to the world and find a way to survive.",
        "Complete challenging missions and unlock new abilities.",
        "Meet unusual characters and make choices that change the story."
    ]

    game_title = random.choice(titles)
    setting = random.choice(settings)
    feature = random.choice(features)
    goal = random.choice(goals)

    return (
        f"Game Title: {game_title}\n\n"
        f"Genre: {genre}\n\n"
        f"Setting: The game takes place in {setting}.\n\n"
        f"Unique Feature: {feature}.\n\n"
        f"Goal: {goal}"
    )


# --------------------------------------------------
# Dataset information
# --------------------------------------------------

st.header("📊 Dataset Overview")

st.write(
    "Helperbot was trained using 90 fictional game development requests."
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Requests", len(data))
col2.metric("Test Accuracy", f"{accuracy:.1%}")
col3.metric("Test Examples", test_examples)

st.subheader("Requests by Category")

st.dataframe(
    pd.DataFrame({
        "Category": list(expected_categories.keys()),
        "Number of Requests": list(expected_categories.values())
    }),
    hide_index=True,
    use_container_width=True
)

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It does not measure how confident the model is about an "
    "individual prediction."
)

st.divider()


# --------------------------------------------------
# Request classification
# --------------------------------------------------

st.header("💬 Classify a Game Development Request")

st.write(
    "Describe your game idea, a problem with your game, "
    "or something you want to know about game trends."
)

user_request = st.text_area(
    "Enter your request:",
    height=160,
    placeholder="Example: I need a creative idea for a horror game..."
)

# Store results so they remain visible after a button click
if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "game_idea" not in st.session_state:
    st.session_state.game_idea = None

if "last_request" not in st.session_state:
    st.session_state.last_request = None


if st.button("Classify Request", use_container_width=True):

    if not user_request.strip():
        st.warning("Please enter a request before clicking the button.")

        st.session_state.prediction = None
        st.session_state.game_idea = None

    else:
        prediction = model.predict([user_request.strip()])[0]

        st.session_state.prediction = prediction
        st.session_state.last_request = user_request.strip()

        if prediction == "Game Ideas":
            st.session_state.game_idea = generate_game_idea(
                user_request
            )
        else:
            st.session_state.game_idea = None


# Display the prediction
if st.session_state.prediction is not None:

    st.success("Your request has been classified!")

    st.subheader("Predicted Category")

    st.markdown(f"## 🎯 {st.session_state.prediction}")

    # Generate an actual game idea
    if st.session_state.prediction == "Game Ideas":

        st.divider()

        st.header("✨ Your New Game Idea")

        st.markdown(st.session_state.game_idea)

        if st.button("🎲 Generate Another Idea"):
            st.session_state.game_idea = generate_game_idea(
                st.session_state.last_request
            )
            st.rerun()


# --------------------------------------------------
# Example requests
# --------------------------------------------------

st.divider()

st.header("✨ Try These Example Requests")

st.write("You can copy one of these requests into the text box above.")

st.markdown("""
**Example 1 — Game Ideas**

"I need a fresh idea for a horror survival game."

**Example 2 — Game Improvement**

"My platformer levels feel repetitive. What mechanics could make them more interesting?"

**Example 3 — Game Trends**

"What types of indie games are gaining attention from streamers?"
""")


# --------------------------------------------------
# How It Works
# --------------------------------------------------

st.divider()

st.header("⚙️ How It Works")

st.markdown("""
1. **Enter a request:** Describe what you need help with in game development.

2. **Analyze the words:** TF-IDF converts the request into numerical information the model can understand.

3. **Make a prediction:** Logistic Regression uses patterns learned from the training examples to predict a category.

4. **Generate an idea:** If the request is classified as Game Ideas, Helperbot combines different game settings and features to create a concept.

5. **Show the result:** Helperbot displays the predicted category and generated game idea.
""")

st.divider()

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)

st.caption("Helperbot | Beginner AI Classification Project")
