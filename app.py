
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
# PAGE SETUP
# --------------------------------------------------

st.set_page_config(
    page_title="Helperbot AI",
    page_icon="🎮",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM HELPERBOT UI DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #101426 0%,
        #171b35 50%,
        #211a3b 100%
    );
    color: #F4F1FF;
}

.block-container {
    max-width: 1350px;
    padding-top: 3rem;
    padding-bottom: 3rem;
}

h1 {
    color: #FFFFFF !important;
    font-size: 3rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #D9C8FF !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #E5E2F2;
}

.stTextArea textarea {
    background-color: #222943 !important;
    color: #FFFFFF !important;
    border: 1px solid #6555A5 !important;
    border-radius: 14px !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #222943;
    color: white;
    border-radius: 12px;
    border: 1px solid #6555A5;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #7657E8,
        #4B8FE8
    );
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 0.7rem 1.2rem;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #9278FF,
        #62A8FF
    );
    transform: translateY(-2px);
    box-shadow: 0 5px 18px rgba(112, 91, 230, 0.35);
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #252C4A,
        #30284F
    );
    border: 1px solid #51477D;
    padding: 18px;
    border-radius: 16px;
}

div[data-testid="stMetricValue"] {
    color: #BBA6FF;
    font-weight: 800;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.stProgress > div > div > div > div {
    background: linear-gradient(
        90deg,
        #9B70FF,
        #54B7FF
    );
}

div[data-testid="stDataFrame"] {
    border: 1px solid #51477D;
    border-radius: 12px;
    overflow: hidden;
}

hr {
    border-color: #454064;
    margin-top: 2rem;
    margin-bottom: 2rem;
}

.stCaption {
    color: #AAA6C4 !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #151A30 0%,
        #201B3D 100%
    );
    border-right: 1px solid #51477D;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(35, 40, 69, 0.55);
    border: 1px solid #51477D;
    border-radius: 18px;
    padding: 14px;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #D9C8FF !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🎮 HELPERBOT")
st.caption("YOUR AI-POWERED GAME DEVELOPMENT STUDIO")

st.write(
    "Turn your game concept into a creative starting point. "
    "Choose your platform and genre in the sidebar, describe "
    "your vision, and let Helperbot generate an idea with "
    "a matching prototype score."
)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.title("🛠️ Game Setup")
    st.caption("Customize your next game concept")

    platform = st.selectbox(
        "🎮 Target platform",
        ["Mobile", "Console", "PC"],
        key="platform_choice"
    )

    genre_choice = st.selectbox(
        "✨ Preferred genre",
        [
            "Auto-detect",
            "Horror Survival",
            "Fantasy Adventure",
            "Science Fiction",
            "Zombie Survival",
            "Racing Adventure",
            "Cozy Simulation",
            "Mystery Detective",
            "Action Platformer",
            "Strategy Builder",
            "Survival Exploration",
            "Sports Competition",
            "Comedy Party Game"
        ],
        key="genre_choice"
    )

    st.divider()

    st.markdown("### 💡 Quick Tips")

    st.write("• Describe the world of your game.")
    st.write("• Mention special gameplay mechanics.")
    st.write("• Include multiplayer or replay ideas if they fit.")

    st.caption("You can change these settings anytime.")


st.divider()


# --------------------------------------------------
# LOAD EXISTING CSV FILE
# --------------------------------------------------

csv_path = Path(__file__).parent / "tickets.csv"

if not csv_path.exists():

    st.error(
        "We couldn't find tickets.csv. Please place "
        "tickets.csv in the same folder as app.py."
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
# VALIDATE DATASET
# --------------------------------------------------

expected_categories = {
    "Game Ideas": 30,
    "Game Improvement": 30,
    "Game Trends": 30
}

required_columns = {"request", "category"}

if not required_columns.issubset(data.columns):

    st.error(
        "Your CSV file must contain the columns "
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
        "30 Game Ideas, 30 Game Improvement, and 30 Game Trends."
    )

    st.stop()


# --------------------------------------------------
# TRAIN AND EVALUATE AI MODEL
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
# GAME IDEA GENERATOR
# --------------------------------------------------

def generate_game_idea(
    user_request,
    platform,
    preferred_genre="Auto-detect"
):

    request = user_request.lower()

    titles = [
        "Neon Afterglow",
        "The Clockwork Isles",
        "Echoes of Emberfall",
        "Midnight Circuit",
        "Wildroot Valley",
        "Orbit of the Lost",
        "Paper Moon Heist",
        "Beneath Glass Skies",
        "Riftbound",
        "The Last Lantern",
        "Pixel Outlaws",
        "Kingdoms in the Clouds",
        "Static Dreams",
        "Tides of Tomorrow",
        "The Hollow Carnival",
        "Starlight Salvagers",
        "Moss & Metal",
        "Nocturne Express",
        "A Thousand Tiny Worlds",
        "The Great Time Loop",
        "Signal from Elsewhere",
        "Runaway Relics",
        "Fableforge",
        "Ashes of the Arcade",
        "Wildlight",
        "The Secret Frequency",
        "Cloudbreakers",
        "Dungeon Delivery",
        "Moonbase Mayhem",
        "The Memory Garden",
        "Rogue Robot Rally",
        "Beyond the Blue Door",
        "Crown of Comets",
        "The Unfinished Kingdom",
        "Lanterns at Dawn"
    ]

    genre_keywords = {

        "Horror Survival": [
            "horror", "scary", "creepy", "monster"
        ],

        "Fantasy Adventure": [
            "fantasy", "magic", "wizard", "dragon"
        ],

        "Science Fiction": [
            "space", "sci-fi", "sci fi", "alien", "robot"
        ],

        "Zombie Survival": [
            "zombie", "undead", "infection"
        ],

        "Racing Adventure": [
            "racing", "race", "cars", "driving"
        ],

        "Cozy Simulation": [
            "cozy", "farming", "relaxing", "decorate"
        ],

        "Mystery Detective": [
            "mystery", "detective", "investigate", "puzzle"
        ],

        "Action Platformer": [
            "platformer", "jumping", "platform game"
        ],

        "Strategy Builder": [
            "strategy", "city builder", "management"
        ],

        "Survival Exploration": [
            "survival", "explore", "crafting", "wilderness"
        ],

        "Sports Competition": [
            "sports", "soccer", "football", "basketball"
        ],

        "Comedy Party Game": [
            "funny", "comedy", "party game", "chaotic"
        ]
    }

    matches = [
        genre
        for genre, words in genre_keywords.items()
        if any(word in request for word in words)
    ]

    if preferred_genre != "Auto-detect":

        genre = preferred_genre

    else:

        genre = matches[0] if matches else random.choice(
            list(genre_keywords)
        )


    # GAME SETTINGS

    settings = {

        "Horror Survival": [
            "an abandoned underwater hotel",
            "a town trapped in endless night",
            "a theme park that rearranges after sunset",
            "a research base beneath Antarctic ice",
            "a subway with stations that should not exist"
        ],

        "Fantasy Adventure": [
            "floating islands connected by enormous tree roots",
            "a kingdom where memories are traded as currency",
            "a magical library whose books contain real worlds",
            "a desert empire built around a sleeping giant",
            "a village hidden inside a colossal forest"
        ],

        "Science Fiction": [
            "a drifting space station near a black hole",
            "a planet where time moves differently in each region",
            "a futuristic city run by glitching helper robots",
            "a fleet of ships searching for a new home",
            "an ocean moon filled with mysterious signals"
        ],

        "Zombie Survival": [
            "a flooded city connected by rooftop bridges",
            "a mountain town running low on supplies",
            "an overgrown mall turned into a shelter",
            "a moving train crossing an infected continent",
            "islands cut off after a mysterious outbreak"
        ],

        "Racing Adventure": [
            "a neon city with roads that move between races",
            "a desert rally across ancient ruins",
            "floating tracks above a stormy planet",
            "a coastal island with secret off-road routes",
            "a toy-sized world across a messy bedroom"
        ],

        "Cozy Simulation": [
            "a tiny village on the back of a wandering turtle",
            "a seaside town full of unusual visitors",
            "an overgrown greenhouse in a magical valley",
            "a little café aboard a train traveling the world",
            "a floating garden above a cloud ocean"
        ],

        "Mystery Detective": [
            "a museum where exhibits change overnight",
            "a seaside town where every resident hides a secret",
            "a hotel with a different mystery on every floor",
            "a train journey where one passenger vanishes",
            "a city where forgotten objects hold clues"
        ],

        "Action Platformer": [
            "a giant machine city full of moving platforms",
            "a colorful world inside an old arcade cabinet",
            "sky islands caught in a magical storm",
            "an underground world lit by glowing plants",
            "a shifting castle built from giant toys"
        ],

        "Strategy Builder": [
            "a chain of islands facing changing weather",
            "a colony built inside a hollow asteroid",
            "a kingdom rebuilding after a magical winter",
            "an animal city hidden beneath a forest",
            "a frontier settlement on a distant planet"
        ],

        "Survival Exploration": [
            "a wilderness where seasons change every day",
            "islands with different and unusual ecosystems",
            "an ancient world reclaimed by giant plants",
            "a canyon filled with abandoned machines",
            "a planet with floating mountains and rare resources"
        ],

        "Sports Competition": [
            "a futuristic league played across floating arenas",
            "a neighborhood tournament with unusual teams",
            "an international competition on imaginative courses",
            "a sports academy where players train special abilities",
            "a championship that changes its rules each round"
        ],

        "Comedy Party Game": [
            "a chaotic delivery company run by tiny aliens",
            "a cooking contest inside a moving castle",
            "a toy store after closing time",
            "a game show hosted by a dramatic robot",
            "a city where everyone has a hilariously unusual job"
        ]
    }


    # GAMEPLAY MECHANICS

    mechanics = {

        "Horror Survival": [
            "the creature learns which hiding places players use most",
            "lights reveal clues but also attract danger",
            "each player sees different clues and must communicate",
            "the map changes based on choices made earlier"
        ],

        "Fantasy Adventure": [
            "players combine ordinary objects to invent new spells",
            "choices change which magical creatures become allies",
            "ancient runes let players reshape parts of the world",
            "each companion changes how puzzles can be solved"
        ],

        "Science Fiction": [
            "players program helper robots to solve environmental puzzles",
            "gravity can be switched in selected areas",
            "alien technology changes depending on how it is used",
            "players decide which memories an AI companion keeps"
        ],

        "Zombie Survival": [
            "noise and weather affect how enemies track the group",
            "players build defenses from objects found nearby",
            "rescued characters bring different skills and difficult choices",
            "each safehouse can be upgraded in several ways"
        ],

        "Racing Adventure": [
            "vehicles transform to handle land, water, and air sections",
            "players create shortcuts by interacting with the track",
            "power-ups reward risky but skillful driving",
            "tracks remix their obstacles between competitions"
        ],

        "Cozy Simulation": [
            "visitors bring requests that unlock decorations and recipes",
            "players crossbreed plants to discover surprising varieties",
            "the town changes as friendships grow over time",
            "players design spaces that attract unusual friendly creatures"
        ],

        "Mystery Detective": [
            "clues connect on a board to reveal different theories",
            "characters remember questions the player has asked",
            "solving a case unlocks new areas and hidden stories",
            "players can solve mysteries in more than one order"
        ],

        "Action Platformer": [
            "the character gains abilities from each level's colors",
            "players rewind a few seconds to rethink tricky jumps",
            "levels contain optional routes for creative movement",
            "the environment reacts to the rhythm of player actions"
        ],

        "Strategy Builder": [
            "citizens have changing needs that affect the town's growth",
            "players balance resources during surprise events",
            "buildings combine to create specialized districts",
            "alliances with neighbors change available resources"
        ],

        "Survival Exploration": [
            "crafting recipes are discovered by experimenting with materials",
            "wildlife reacts to player actions and changing seasons",
            "players build portable camps and choose where to settle",
            "each expedition uncovers a different environmental challenge"
        ],

        "Sports Competition": [
            "players invent team strategies and unlock signature moves",
            "arenas introduce changing obstacles during each match",
            "custom teams develop strengths through practice",
            "short skill challenges affect the next competition"
        ],

        "Comedy Party Game": [
            "simple tasks become chaotic when the rules suddenly change",
            "players use silly gadgets to help or hinder teammates",
            "every round combines unexpected objects and objectives",
            "physics-based mishaps create funny moments to share"
        ]
    }


    # PLATFORM FEATURES

    platform_features = {

        "Mobile": [
            "one-handed touch controls and quick five-minute missions",
            "daily challenges with collectible rewards",
            "simple controls that are easy to learn but tricky to master",
            "offline progress for short sessions on the go",
            "optional asynchronous competitions with friends"
        ],

        "Console": [
            "controller-focused movement and cinematic set pieces",
            "local co-op missions for friends on the same screen",
            "large boss encounters with learnable attack patterns",
            "an immersive story with choices that affect later chapters",
            "split-screen challenges and unlockable character styles"
        ],

        "PC": [
            "customizable controls and optional community-made mods",
            "online co-op servers and competitive leaderboards",
            "deep strategy options and adjustable difficulty settings",
            "creative tools that let players build and share levels",
            "keyboard-and-mouse precision with extensive customization"
        ]
    }


    goals = [
        "uncover what is causing the strange events and decide how the world should change",
        "complete creative challenges and discover the secret ending",
        "build a thriving community while exploring the world",
        "master the central mechanic and earn a place among the best players",
        "bring together a team, overcome obstacles, and reach a hidden destination",
        "collect rare discoveries and use them to unlock new paths"
    ]


    # Avoid repeating recently used titles

    if "used_game_titles" not in st.session_state:

        st.session_state.used_game_titles = []


    available_titles = [
        title for title in titles
        if title not in st.session_state.used_game_titles
    ]


    if not available_titles:

        st.session_state.used_game_titles = []
        available_titles = titles.copy()


    selected_title = random.choice(available_titles)

    st.session_state.used_game_titles.append(selected_title)


    return {

        "title": selected_title,

        "genre": genre,

        "setting": random.choice(settings[genre]),

        "feature": random.choice(mechanics[genre]),

        "platform_feature": random.choice(
            platform_features[platform]
        ),

        "goal": random.choice(goals)
    }


# --------------------------------------------------
# VIRAL POTENTIAL SCORING
# --------------------------------------------------

def estimate_viral_potential(user_request, platform, idea=None):

    # Score the generated concept itself.
    # A new idea gets a new score.

    if idea:

        request = " ".join(
            str(value) for value in idea.values()
        ).lower()

    else:

        request = user_request.lower()


    score = 30

    reasons = []

    improvements = []


    # ORIGINALITY

    originality_words = [
        "unique",
        "original",
        "different",
        "creative",
        "unusual",
        "never seen",
        "new mechanic"
    ]

    if any(word in request for word in originality_words):

        score += 15

        reasons.append(
            "Your concept describes an original or unusual idea."
        )

    else:

        improvements.append(
            "Try adding a more original gameplay mechanic."
        )


    # MULTIPLAYER AND SOCIAL FEATURES

    social_words = [
        "multiplayer",
        "friends",
        "cooperative",
        "team",
        "online",
        "social"
    ]

    if any(word in request for word in social_words):

        score += 15

        reasons.append(
            "Your idea includes social or multiplayer features."
        )

    else:

        improvements.append(
            "Consider adding multiplayer or ways to play with friends."
        )


    # REPLAY VALUE

    replay_words = [
        "replay",
        "random",
        "levels",
        "challenges",
        "different endings",
        "procedural",
        "unlock"
    ]

    if any(word in request for word in replay_words):

        score += 15

        reasons.append(
            "Your idea includes features that could encourage replaying."
        )

    else:

        improvements.append(
            "Add replayable challenges, unlockable items, or different endings."
        )


    # SHAREABILITY

    share_words = [
        "funny",
        "competitive",
        "customize",
        "creative",
        "leaderboard",
        "clips",
        "build",
        "share"
    ]

    if any(word in request for word in share_words):

        score += 15

        reasons.append(
            "Your game could have features players might share with others."
        )

    else:

        improvements.append(
            "Add memorable moments or features players might want to share."
        )


    # PLATFORM-SPECIFIC FEATURES

    if platform == "Mobile":

        if any(word in request for word in [
            "short", "simple", "quick", "touch"
        ]):

            score += 10

            reasons.append(
                "Your idea considers quick or accessible mobile gameplay."
            )

        else:

            improvements.append(
                "Consider short play sessions and easy touch controls."
            )


    elif platform == "Console":

        if any(word in request for word in [
            "story", "controller", "cinematic", "co-op"
        ]):

            score += 10

            reasons.append(
                "Your idea considers console-focused gameplay."
            )

        else:

            improvements.append(
                "Consider immersive gameplay or cooperative experiences."
            )


    elif platform == "PC":

        if any(word in request for word in [
            "custom", "mod", "strategy", "keyboard", "competitive"
        ]):

            score += 10

            reasons.append(
                "Your idea considers PC-focused gameplay."
            )

        else:

            improvements.append(
                "Consider customization, strategy, or community features."
            )


    score = min(score, 100)

    return score, reasons, improvements


# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

st.subheader("📊 Helperbot Dashboard")

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "Dataset Requests",
    len(data)
)

metric2.metric(
    "Test Accuracy",
    f"{accuracy:.1%}"
)

metric3.metric(
    "Test Examples",
    test_examples
)


with st.expander("View dataset category breakdown"):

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
        "It does not measure confidence in an individual prediction."
    )


st.divider()


# --------------------------------------------------
# MAIN GAME IDEA WORKSPACE
# --------------------------------------------------

st.header("🕹️ Your Game Idea Workspace")

input_col, tip_col = st.columns(
    [2.2, 1],
    gap="large"
)


with input_col:

    user_request = st.text_area(
        "Describe the game you want to create",
        height=190,
        placeholder=(
            "Example: I want to create a horror survival game "
            "where the monster learns from players and each "
            "round feels different..."
        ),
        key="game_request_input"
    )

    analyze_clicked = st.button(
        "✨ Analyze & Generate Game",
        use_container_width=True
    )


with tip_col:

    st.markdown("### 🎯 Your Setup")

    st.markdown(f"**Platform:** {platform}")

    st.markdown(f"**Genre:** {genre_choice}")

    st.markdown("### 💡 What to Include")

    st.write(
        "A setting, a gameplay twist, a player goal, "
        "or the feeling you want players to experience."
    )


# --------------------------------------------------
# ANALYZE GAME
# --------------------------------------------------

if analyze_clicked:

    if not user_request.strip():

        st.warning(
            "Please describe your game idea before analyzing it."
        )

        st.session_state.pop("game_result", None)


    else:

        prediction = model.predict(
            [user_request.strip()]
        )[0]


        idea = generate_game_idea(
            user_request,
            platform,
            genre_choice
        )


        score, reasons, improvements = estimate_viral_potential(
            user_request,
            platform,
            idea
        )


        st.session_state.game_result = {

            "prediction": prediction,

            "platform": platform,

            "genre_choice": genre_choice,

            "score": score,

            "reasons": reasons,

            "improvements": improvements,

            "idea": idea,

            "user_request": user_request
        }


# --------------------------------------------------
# ORGANIZED RESULTS DASHBOARD
# --------------------------------------------------

if "game_result" in st.session_state:

    result = st.session_state.game_result

    idea = result["idea"]


    st.divider()

    st.header("✨ Your Helperbot Results")


    status_col1, status_col2 = st.columns(2)


    with status_col1:

        st.info(
            f"**Request category:** {result['prediction']}"
        )


    with status_col2:

        st.info(
            f"**Platform:** {result['platform']}  ·  "
            f"**Genre:** {idea['genre']}"
        )


    # TWO-COLUMN GAME IDEA AND SCORE LAYOUT

    idea_col, score_col = st.columns(
        [1.35, 1],
        gap="large"
    )


    # GAME IDEA CARD

    with idea_col:

        with st.container(border=True):

            st.subheader("🎮 Generated Game Concept")

            st.markdown(f"## {idea['title']}")

            st.caption(idea["genre"])


            st.markdown("**🌍 Setting**")

            st.write(
                idea["setting"].capitalize() + "."
            )


            st.markdown("**⚙️ Unique Gameplay Feature**")

            st.write(
                idea["feature"].capitalize() + "."
            )


            st.markdown("**🕹️ Platform Feature**")

            st.write(
                idea["platform_feature"].capitalize() + "."
            )


            st.markdown("**🏆 Main Goal**")

            st.write(
                idea["goal"].capitalize() + "."
            )


            # GENERATE ANOTHER IDEA

            if st.button(
                "🎲 Generate Another Idea",
                use_container_width=True
            ):

                new_idea = generate_game_idea(
                    result["user_request"],
                    result["platform"],
                    result["genre_choice"]
                )


                # CALCULATE NEW SCORE FOR NEW IDEA

                new_score, new_reasons, new_improvements = (
                    estimate_viral_potential(
                        result["user_request"],
                        result["platform"],
                        new_idea
                    )
                )


                # UPDATE ALL RESULTS TOGETHER

                st.session_state.game_result["idea"] = new_idea

                st.session_state.game_result["score"] = new_score

                st.session_state.game_result["reasons"] = new_reasons

                st.session_state.game_result["improvements"] = (
                    new_improvements
                )


                st.rerun()


    # VIRAL SCORE CARD

    with score_col:

        with st.container(border=True):

            st.subheader("📈 Viral Potential Estimate")

            score = result["score"]


            st.metric(
                "Prototype Potential Score",
                f"{score}/100"
            )


            st.progress(score / 100)


            if score >= 75:

                st.success(
                    "Very strong prototype potential 🚀"
                )

            elif score >= 50:

                st.info(
                    "Moderate prototype potential ✨"
                )

            else:

                st.warning(
                    "There are opportunities to strengthen this concept 💡"
                )


            st.caption(
                "This is a rule-based classroom estimate, "
                "not a real probability of going viral. "
                "It does not use actual sales, player counts, "
                "or market data."
            )


    # POSITIVE FEATURES AND IMPROVEMENTS

    positive_col, improve_col = st.columns(
        2,
        gap="large"
    )


    with positive_col:

        with st.container(border=True):

            st.subheader("👍 Positive Features")

            if result["reasons"]:

                for reason in result["reasons"]:

                    st.write("• " + reason)

            else:

                st.write(
                    "No extra positive features were identified "
                    "by the prototype rules."
                )


    with improve_col:

        with st.container(border=True):

            st.subheader("💡 Suggestions to Improve")

            if result["improvements"]:

                for suggestion in result["improvements"]:

                    st.write("• " + suggestion)

            else:

                st.write(
                    "Your concept includes all features checked "
                    "by this prototype."
                )


# --------------------------------------------------
# EXAMPLE REQUESTS
# --------------------------------------------------

st.divider()

with st.expander("✨ Try Example Game Requests"):

    st.markdown("""
    **Mobile Game**

    "I want to create a unique mobile horror game with
    short multiplayer challenges and replayable levels."

    **Console Game**

    "I want to make a cooperative fantasy adventure with
    a great story and cinematic gameplay."

    **PC Game**

    "I want to create a competitive multiplayer game with
    customization and replayable challenges."
    """)


# --------------------------------------------------
# HOW HELPERBOT WORKS
# --------------------------------------------------

st.divider()

with st.expander("⚙️ How Helperbot Works"):

    st.markdown("""
    1. **Choose a platform:** Select Mobile, Console, or PC.

    2. **Describe your game:** Enter your game idea or development request.

    3. **Classify the request:** Helperbot uses TF-IDF and
       Logistic Regression to predict a category.

    4. **Generate an idea:** Helperbot creates a concept
       customized for your selected platform and genre.

    5. **Estimate viral potential:** A scoring system checks
       originality, social features, replay value, shareability,
       and platform-related details.

    6. **Get suggestions:** Helperbot explains possible
       improvements to your game concept.
    """)


st.divider()


st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may "
    "still receive a category."
)


st.caption(
    "Viral potential scores are estimates, not guaranteed outcomes. "
    "Helperbot | Beginner AI Game Development Project"
)


