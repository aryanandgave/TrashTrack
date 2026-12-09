import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ============================================================
# TRASHTRACK - STREAMLIT VERSION
# ============================================================

st.set_page_config(
    page_title="TrashTrack - Smart Waste Assistant",
    page_icon="♻️",
    layout="wide",
)

MODEL_PATH = "TrashTrack_MobileNetV2 (1) (1).keras"
CLASS_PATH = "class_names (1).json"

# -------------------- LOAD TRAINED AI MODEL --------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        class_data = json.load(f)

    if isinstance(class_data, dict):
        names = list(class_data.keys())
    else:
        names = class_data

    return [str(name).lower() for name in names]


# -------------------- WASTE CATEGORY INFORMATION --------------------
waste_info = {
    "cardboard": {
        "description": "Cardboard is commonly used in boxes and packaging.",
        "action": "Recycle clean and dry cardboard.",
        "prepare": "Flatten boxes and remove tape and plastic.",
        "reuse": "Use boxes for storage, crafts and packaging.",
        "avoid": "Do not mix wet or oil-soaked cardboard with clean recyclables.",
        "bin": "Paper and cardboard collection",
    },
    "glass": {
        "description": "Glass is commonly found in bottles and jars.",
        "action": "Separate glass for suitable recycling collection.",
        "prepare": "Empty and rinse containers. Handle broken glass carefully.",
        "reuse": "Reuse suitable jars for storage.",
        "avoid": "Do not mix broken glass with ordinary recyclables.",
        "bin": "Glass collection point",
    },
    "metal": {
        "description": "Metal waste includes cans and metal packaging.",
        "action": "Recycle clean metal containers where accepted.",
        "prepare": "Empty and rinse cans before recycling.",
        "reuse": "Reuse suitable metal containers.",
        "avoid": "Keep sharp edges safely contained.",
        "bin": "Metal recycling collection",
    },
    "paper": {
        "description": "Paper waste includes newspapers, notebooks and sheets.",
        "action": "Collect clean and dry paper for recycling.",
        "prepare": "Remove plastic covers and other materials.",
        "reuse": "Use one-sided sheets for rough work.",
        "avoid": "Avoid mixing wet or heavily contaminated paper.",
        "bin": "Paper recycling collection",
    },
    "plastic": {
        "description": "Plastic waste includes bottles and packaging.",
        "action": "Sort plastic according to local recycling rules.",
        "prepare": "Empty, rinse and dry containers where appropriate.",
        "reuse": "Reuse suitable containers.",
        "avoid": "Never burn plastic.",
        "bin": "Plastic recycling collection",
    },
    "trash": {
        "description": "Trash includes mixed or non-recyclable waste.",
        "action": "Dispose of residual waste according to local guidelines.",
        "prepare": "Separate recyclable and hazardous materials first.",
        "reuse": "Check whether any part can be reused.",
        "avoid": "Do not put batteries or electronic waste in general trash.",
        "bin": "General waste collection",
    },
}

category_descriptions = {
    "Cardboard": "Boxes and packaging",
    "Glass": "Bottles and jars",
    "Metal": "Cans and metal items",
    "Paper": "Newspapers and sheets",
    "Plastic": "Bottles and containers",
    "Trash": "Mixed residual waste",
}

# -------------------- QUIZ QUESTIONS --------------------
quiz_questions = [
    {
        "q": "Which bin is suitable for clean paper?",
        "options": ["Paper recycling bin", "General waste bin", "Food waste bin"],
        "answer": "Paper recycling bin",
        "explanation": "Clean, dry paper can be collected for recycling.",
    },
    {
        "q": "What should you do before recycling a plastic bottle?",
        "options": ["Burn it", "Empty and rinse it", "Fill it with water"],
        "answer": "Empty and rinse it",
        "explanation": "Empty and rinse plastic containers where appropriate.",
    },
    {
        "q": "Which material is commonly used to make jars?",
        "options": ["Glass", "Paper", "Cardboard"],
        "answer": "Glass",
        "explanation": "Many food jars and beverage bottles are made of glass.",
    },
    {
        "q": "What should you do with cardboard boxes?",
        "options": ["Flatten them", "Burn them", "Mix with wet waste"],
        "answer": "Flatten them",
        "explanation": "Flattening boxes makes storage and collection easier.",
    },
    {
        "q": "Where should batteries generally be disposed of?",
        "options": ["General waste", "Special battery collection", "Paper bin"],
        "answer": "Special battery collection",
        "explanation": "Batteries require suitable collection because they can be hazardous.",
    },
]

# -------------------- PAGE STYLE --------------------


# -------------------- PAGE STYLE --------------------
st.markdown(
    """
    <style>
    /* Main background and default text */
    .stApp {
        background: #171323 !important;
        color: #ffffff !important;
    }

    .stApp [data-testid="stMain"] {
        background: #171323 !important;
    }

    /* All headings and normal text */
    .stApp h1, .stApp h2, .stApp h3,
    .stApp h4, .stApp h5, .stApp p,
    .stApp li, .stApp label,
    .stApp .stMarkdown,
    .stApp .stCaption {
        color: #ffffff !important;
    }

    /* Top header */
    header[data-testid="stHeader"] {
        background: #171323 !important;
    }

    /* Purple hero banner */
    .hero {
        background: linear-gradient(135deg, #30204f, #7654a8);
        padding: 30px 22px;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin-bottom: 20px;
    }

    .hero h1, .hero p {
        color: white !important;
    }

    /* Information cards */
    .info-card {
        background: #292139;
        border: 1px solid #7654a8;
        border-radius: 16px;
        padding: 18px;
        margin: 8px 0;
        color: white;
    }

    .info-card h3, .info-card p {
        color: white !important;
    }

    /* Input boxes */
    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input {
        background: #292139 !important;
        color: white !important;
        border: 1px solid #9876c5 !important;
    }

    /* Dropdowns and select boxes */
    div[data-baseweb="select"] > div {
        background: #292139 !important;
        color: white !important;
    }

    div[data-baseweb="popover"],
    div[data-baseweb="menu"],
    ul[data-testid="stSelectboxVirtualDropdown"] {
        background: #292139 !important;
        color: white !important;
    }

    /* Radio buttons and navigation */
    div[role="radiogroup"] label,
    div[role="radiogroup"] label p {
        color: white !important;
    }

    /* Buttons */
    .stButton > button {
        background: #7654a8 !important;
        color: white !important;
        border: 1px solid #a88bd0 !important;
        border-radius: 10px !important;
    }

    .stButton > button:hover {
        background: #9671c8 !important;
        color: white !important;
        border: 1px solid white !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #292139 !important;
        border: 1px solid #7654a8 !important;
        border-radius: 12px;
        padding: 12px;
    }

    [data-testid="stFileUploader"] p,
    [data-testid="stFileUploader"] span {
        color: white !important;
    }

    /* Success, error, warning and information messages */
    div[data-testid="stAlert"] {
        background: #292139 !important;
        border: 1px solid #9876c5 !important;
    }

    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {
        color: white !important;
    }

    /* Metrics and data tables */
    [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"] {
        color: white !important;
    }

    [data-testid="stDataFrame"] {
        color: white !important;
    }

    /* Footer and divider */
    hr {
        border-color: #7654a8 !important;
    }

    .stCaption {
        color: #d5c6eb !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- SESSION STATE --------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "quiz_index" not in st.session_state:
    st.session_state.quiz_index = 0

if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = 0

if "quiz_started" not in st.session_state:
    st.session_state.quiz_started = False

if "quiz_finished" not in st.session_state:
    st.session_state.quiz_finished = False

# -------------------- NAVIGATION --------------------
pages = [
    "Home",
    "Identify Waste",
    "Dashboard",
    "Recycling Guide",
    "Eco Quiz",
    "FAQ",
    "About",
]

page = st.radio(
    "Navigation",
    pages,
    horizontal=True,
    label_visibility="collapsed",
)

st.divider()

# ============================================================
# HOME PAGE
# ============================================================
if page == "Home":
    st.header("Welcome to TrashTrack")
    st.markdown(
        """
        <div class="info-card">
            <h3>Make waste sorting easier.</h3>
            <p>Upload an image of waste and let our trained MobileNetV2 model identify its category.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Explore Waste Categories")
    columns = st.columns(3)

    for i, (name, description) in enumerate(category_descriptions.items()):
        with columns[i % 3]:
            st.markdown(
                f"""
                <div class="info-card">
                    <h3>{name}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("How TrashTrack Works")
    st.write(
        "1. Upload a waste image.\n\n"
        "2. AI analyses the image.\n\n"
        "3. Get the predicted waste category.\n\n"
        "4. Read recycling and disposal recommendations."
    )

# ============================================================
# IDENTIFY WASTE PAGE
# ============================================================
elif page == "Identify Waste":
    st.header("Identify Your Waste")

    uploaded_file = st.file_uploader(
        "Upload a waste image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded waste image", use_container_width=True)

        if st.button("Identify Waste", type="primary"):
            try:
                with st.spinner("Analysing your image..."):
                    model = load_model()
                    class_names = load_class_names()

                    if len(class_names) != model.output_shape[-1]:
                        raise ValueError(
                            "The number of class names in class_names.json "
                            "does not match the model output."
                        )

                    resized_image = image.resize((224, 224))
                    image_array = np.asarray(resized_image, dtype=np.float32)
                    image_array = preprocess_input(image_array)
                    image_array = np.expand_dims(image_array, axis=0)

                    predictions = model.predict(image_array, verbose=0)[0]
                    predicted_index = int(np.argmax(predictions))
                    category = class_names[predicted_index]
                    confidence = float(predictions[predicted_index]) * 100

                info = waste_info.get(category, waste_info["trash"])

                st.success(f"Identified category: {category.capitalize()}")
                st.toast("Waste identified successfully!", icon="♻️")
                st.toast("Great job! Correct answer.", icon="🎉")
                st.metric("Confidence", f"{confidence:.2f}%")

                st.subheader("Identification Result")
                st.write(info["description"])

                st.subheader("Recycling Recommendation")
                st.write(f"**What to do:** {info['action']}")
                st.write(f"**Preparation:** {info['prepare']}")
                st.write(f"**Reuse idea:** {info['reuse']}")
                st.write(f"**What to avoid:** {info['avoid']}")
                st.write(f"**Suggested collection:** {info['bin']}")

                st.session_state.history.append(
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "category": category.capitalize(),
                        "confidence": round(confidence, 2),
                    }
                )

            except FileNotFoundError as error:
                st.error(
                    f"Required file not found: {error}. Make sure the model "
                    "and class_names.json are in the same repository as app.py."
                )
            except Exception as error:
                st.error(f"Prediction error: {error}")

    else:
        st.info("Please upload an image to begin.")

    if st.session_state.history:
        st.subheader("Prediction History")
        st.dataframe(st.session_state.history, use_container_width=True)

# ============================================================
# ANALYTICS DASHBOARD
# ============================================================
elif page == "Dashboard":
    st.header("Analytics Dashboard")
    history = st.session_state.history

    if not history:
        st.info("No predictions yet. Identify some waste to see your statistics.")
    else:
        categories = [item["category"] for item in history]
        counts = {
            name: categories.count(name)
            for name in sorted(set(categories))
        }
        average_confidence = float(
            np.mean([item["confidence"] for item in history])
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Predictions", len(history))
        col2.metric("Average Confidence", f"{average_confidence:.2f}%")
        col3.metric("Categories Identified", len(counts))

        figure, axis = plt.subplots(figsize=(8, 4))
        axis.bar(counts.keys(), counts.values())
        axis.set_title("Waste Categories Identified")
        axis.set_xlabel("Waste Category")
        axis.set_ylabel("Number of Predictions")
        plt.xticks(rotation=25)
        plt.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

        st.subheader("Prediction Records")
        st.dataframe(history, use_container_width=True)

# ============================================================
# RECYCLING GUIDE
# ============================================================
elif page == "Recycling Guide":
    st.header("Recycling Guide")

    selected_category = st.selectbox(
        "Choose a waste category",
        ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"],
    )

    info = waste_info[selected_category.lower()]
    st.subheader(f"{selected_category} Recycling Guide")
    st.write(f"**Description:** {info['description']}")
    st.write(f"**What to do:** {info['action']}")
    st.write(f"**How to prepare:** {info['prepare']}")
    st.write(f"**Reuse:** {info['reuse']}")
    st.write(f"**Avoid:** {info['avoid']}")
    st.write(f"**Suggested collection:** {info['bin']}")

# ============================================================
# ECO QUIZ
# ============================================================
elif page == "Eco Quiz":
    st.header("Eco Quiz")
    st.write("Test your recycling knowledge!")

    if not st.session_state.quiz_started:
        if st.button("Start Quiz", type="primary"):
            st.session_state.quiz_index = 0
            st.session_state.quiz_score = 0
            st.session_state.quiz_started = True
            st.session_state.quiz_finished = False
            st.rerun()

    elif st.session_state.quiz_finished:
        st.success(
            f"Quiz completed! Your score: "
            f"{st.session_state.quiz_score}/{len(quiz_questions)}"
        )
        if st.button("Restart Quiz"):
            st.session_state.quiz_index = 0
            st.session_state.quiz_score = 0
            st.session_state.quiz_started = True
            st.session_state.quiz_finished = False
            st.rerun()

    else:
        question_index = st.session_state.quiz_index
        question = quiz_questions[question_index]

        st.write(f"**Question {question_index + 1} of {len(quiz_questions)}**")
        st.subheader(question["q"])

        answer = st.radio(
            "Select your answer",
            question["options"],
            key=f"quiz_answer_{question_index}",
        )

        if st.button("Submit Answer", type="primary"):
            if answer == question["answer"]:
                st.session_state.quiz_score += 1
                st.success("Correct! " + question["explanation"])
            else:
                st.warning(
                    "Incorrect. Correct answer: "
                    + question["answer"]
                    + ". "
                    + question["explanation"]
                    
                )

            if question_index + 1 >= len(quiz_questions):
                st.session_state.quiz_finished = True
            else:
                st.session_state.quiz_index += 1

            st.rerun()

# ============================================================
# FAQ ASSISTANT
# ============================================================
elif page == "FAQ":
    st.header("Recycling FAQ Assistant")
    question = st.text_input(
        "Ask a recycling question",
        placeholder="Example: How should I dispose of batteries?",
    )

    if st.button("Ask Question", type="primary"):
        q = question.lower().strip()

        if not q:
            st.warning("Please enter a question.")
        elif "plastic" in q:
            answer = (
                "Empty and rinse plastic containers where appropriate. "
                "Follow local recycling rules."
            )
            st.info(answer)
        elif "paper" in q:
            answer = (
                "Keep paper clean and dry. Remove plastic covers and other materials."
            )
            st.info(answer)
        elif "glass" in q:
            answer = (
                "Empty and rinse glass containers. Handle broken glass carefully."
            )
            st.info(answer)
        elif "cardboard" in q:
            answer = (
                "Flatten clean cardboard boxes and remove tape or plastic packaging."
            )
            st.info(answer)
        elif "metal" in q:
            answer = (
                "Empty and rinse metal cans. Keep sharp edges safely contained."
            )
            st.info(answer)
        elif "battery" in q:
            answer = (
                "Do not put batteries in ordinary household waste. "
                "Use a designated battery collection point."
            )
            st.info(answer)
        elif "electronic" in q or "e-waste" in q:
            answer = (
                "Take electronic waste to an authorised e-waste collection "
                "or recycling centre."
            )
            st.info(answer)
        elif "recycle" in q:
            answer = (
                "Separate waste by material, keep recyclables clean and dry, "
                "and follow local collection rules."
            )
            st.info(answer)
        else:
            st.info(
                "Ask about cardboard, glass, metal, paper, plastic, "
                "batteries or electronic waste."
            )

# ============================================================
# ABOUT PAGE
# ============================================================
elif page == "About":
    st.header("About TrashTrack")
    st.write(
        "TrashTrack is an AI-based waste classification and recycling "
        "recommendation system."
    )

    st.subheader("Technology Used")
    st.write(
        "- Python\n"
        "- Streamlit\n"
        "- TensorFlow\n"
        "- MobileNetV2\n"
        "- NumPy\n"
        "- Matplotlib"
    )

    st.subheader("AI Model")
    st.write(
        "The system uses a trained MobileNetV2 deep learning model to classify "
        "images into six waste categories: cardboard, glass, metal, paper, "
        "plastic and trash."
    )

    st.subheader("Project Objective")
    st.write(
        "To make waste identification easier and encourage better waste "
        "segregation and responsible recycling."
    )

# -------------------- FOOTER --------------------
st.divider()
st.caption(
    "TrashTrack | AI-Based Waste Classification and Recycling Assistant"
)
