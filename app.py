import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(
    page_title="TrashTrack | Smart Waste Assistant",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Keep these filenames matched to the files in your GitHub repository.
MODEL_PATH = "TrashTrack_MobileNetV2 (1) (1).keras"
CLASS_PATH = "class_names (1).json"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        class_data = json.load(f)
    names = list(class_data.keys()) if isinstance(class_data, dict) else class_data
    return [str(name).lower() for name in names]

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
    "Cardboard": ("📦", "Boxes, cartons and packaging"),
    "Glass": ("🍾", "Bottles, jars and glass containers"),
    "Metal": ("🥫", "Cans and metal packaging"),
    "Paper": ("📄", "Newspapers, notebooks and sheets"),
    "Plastic": ("🧴", "Bottles and plastic containers"),
    "Trash": ("🗑️", "Mixed residual waste"),
}

quiz_questions = [
    {"q": "Which bin is suitable for clean paper?", "options": ["Paper recycling bin", "General waste bin", "Food waste bin"], "answer": "Paper recycling bin", "explanation": "Clean, dry paper can be collected for recycling."},
    {"q": "What should you do before recycling a plastic bottle?", "options": ["Burn it", "Empty and rinse it", "Fill it with water"], "answer": "Empty and rinse it", "explanation": "Empty and rinse plastic containers where appropriate."},
    {"q": "Which material is commonly used to make jars?", "options": ["Glass", "Paper", "Cardboard"], "answer": "Glass", "explanation": "Many food jars and beverage bottles are made of glass."},
    {"q": "What should you do with cardboard boxes?", "options": ["Flatten them", "Burn them", "Mix with wet waste"], "answer": "Flatten them", "explanation": "Flattening boxes makes storage and collection easier."},
    {"q": "Where should batteries generally be disposed of?", "options": ["General waste", "Special battery collection", "Paper bin"], "answer": "Special battery collection", "explanation": "Batteries require suitable collection because they can be hazardous."},
]

# -------------------- DESIGN SYSTEM --------------------
st.markdown("""
<style>
:root {
    --bg: #101a16;
    --surface: #192720;
    --surface2: #21342a;
    --green: #75d69a;
    --green2: #2e9b63;
    --text: #f4fbf6;
    --muted: #b9cfc0;
    --line: #355443;
}
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: rgba(16,26,22,.96); }
[data-testid="stToolbar"] { right: 1rem; }
.block-container { max-width: 1180px; padding-top: 1.3rem; padding-bottom: 3rem; }
h1,h2,h3,h4,p,li,label,span,div { }
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp li,
.stApp label,.stApp [data-testid="stMarkdownContainer"] { color: var(--text); }
.brandbar {
    display:flex; align-items:center; justify-content:space-between;
    padding: 12px 18px; margin-bottom: 18px;
    background:#192720; border:1px solid #355443; border-radius:16px;
}
.brand { font-size:22px; font-weight:800; color:#f4fbf6; letter-spacing:.2px; }
.brand span { color:#75d69a; }
.brandnote { color:#b9cfc0; font-size:12px; }
.hero {
    position:relative; overflow:hidden; padding:48px 42px; border-radius:24px;
    background: radial-gradient(circle at 85% 20%, #376d4d 0, transparent 32%),
                linear-gradient(120deg,#1c3327 0%,#14231b 58%,#203c2b 100%);
    border:1px solid #42674f; margin: 10px 0 22px;
}
.hero-kicker { color:#91e5ad !important; font-size:13px; font-weight:700; letter-spacing:2px; text-transform:uppercase; }
.hero h1 { color:#ffffff !important; font-size: clamp(34px,5vw,54px); line-height:1.08; margin:10px 0 12px; }
.hero p { color:#d5e8da !important; font-size:17px; max-width:680px; }
.hero-art { font-size:100px; text-align:center; filter: drop-shadow(0 12px 18px #07120b); }
.section-kicker { color:#8fe2a9 !important; font-size:12px; font-weight:800; letter-spacing:1.6px; text-transform:uppercase; }
.feature-card {
    background:linear-gradient(145deg,#21352a,#192720); border:1px solid #355443;
    border-radius:18px; padding:20px; min-height:150px;
}
.feature-card h3 { color:#ffffff !important; margin:5px 0 8px; }
.feature-card p { color:#bfd2c5 !important; font-size:14px; }
.stat-card {
    background:#1b2a22; border:1px solid #355443; border-radius:15px;
    padding:16px 18px; text-align:left;
}
.stat-value { color:#8fe2a9 !important; font-size:27px; font-weight:800; }
.stat-label { color:#bfd2c5 !important; font-size:12px; }
.category-card {
    background:#1b2a22; border:1px solid #355443; border-radius:15px;
    padding:16px; min-height:118px;
}
.category-icon { font-size:27px; }
.category-name { color:#ffffff !important; font-weight:750; margin-top:6px; }
.category-desc { color:#bfd2c5 !important; font-size:12px; }
div[data-testid="stRadio"] > label { display:none; }
div[role="radiogroup"] { gap:8px; }
div[role="radiogroup"] label {
    background:#192720; border:1px solid #355443; border-radius:999px;
    padding:7px 14px; color:#f4fbf6 !important;
}
div[role="radiogroup"] label p { color:#f4fbf6 !important; font-size:13px; }
div[role="radiogroup"] label:has(input:checked) {
    background:#28563a; border-color:#75d69a;
}
.stButton > button {
    background:#2e9b63; color:white !important; border:1px solid #75d69a;
    border-radius:10px; font-weight:700; min-height:42px;
}
.stButton > button:hover { background:#3bb777; color:#07180e !important; border-color:#a5f0bd; }
.stDownloadButton > button { background:#2e9b63; color:white !important; }
.stTextInput input,.stTextArea textarea,.stNumberInput input {
    background:#1b2a22 !important; color:white !important; border:1px solid #456a52 !important;
}
div[data-baseweb="select"] > div { background:#1b2a22 !important; color:white !important; border-color:#456a52 !important; }
div[data-baseweb="popover"],div[data-baseweb="menu"] { background:#1b2a22 !important; color:white !important; }
[data-testid="stFileUploader"] {
    background:#1b2a22; border:1px dashed #75d69a; border-radius:15px; padding:12px;
}
[data-testid="stFileUploader"] p,[data-testid="stFileUploader"] span { color:#f4fbf6 !important; }
[data-testid="stAlert"] { background:#1b2a22 !important; border:1px solid #456a52 !important; }
[data-testid="stAlert"] p,[data-testid="stAlert"] span { color:#ffffff !important; }
[data-testid="stMetricValue"],[data-testid="stMetricLabel"] { color:#f4fbf6 !important; }
[data-testid="stDataFrame"] { border:1px solid #355443; }
hr { border-color:#355443 !important; }
small,.stCaption { color:#b9cfc0 !important; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# -------------------- SESSION STATE --------------------
defaults = {
    "history": [], "quiz_index": 0, "quiz_score": 0,
    "quiz_started": False, "quiz_finished": False,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

pages = ["Home", "Identify Waste", "Dashboard", "Recycling Guide", "Eco Quiz", "FAQ", "About"]

# Compact branded header, no oversized banner on every page.
st.markdown("""
<div class="brandbar">
  <div class="brand">♻️ Trash<span>Track</span></div>
  <div class="brandnote">SMART WASTE • BETTER TOMORROW</div>
</div>
""", unsafe_allow_html=True)

page = st.radio("Navigation", pages, horizontal=True, label_visibility="collapsed", key="navigation")
st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# -------------------- HOME --------------------
if page == "Home":
    left, right = st.columns([1.65, 1], vertical_alignment="center")
    with left:
        st.markdown("""
        <div class="hero">
          <div class="hero-kicker">AI-powered waste intelligence</div>
          <h1>Make every piece<br>of waste count.</h1>
          <p>Identify waste in seconds, discover the right disposal method, and take a smarter step towards a cleaner planet.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("♻️  Identify waste now", type="primary", use_container_width=True):
            st.session_state["navigation"] = "Identify Waste"
            st.rerun()
    with right:
        st.markdown("""
        <div class="hero" style="text-align:center; min-height:250px; display:flex; flex-direction:column; justify-content:center;">
          <div style="font-size:92px;">♻️</div>
          <div class="hero-kicker">Sort smarter. Waste less.</div>
          <p style="font-size:14px;margin:8px auto 0;">Small actions create a cleaner future.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-kicker">Your smart recycling companion</div>', unsafe_allow_html=True)
    st.markdown("## Everything you need to sort waste better")
    f1, f2, f3 = st.columns(3)
    for col, icon, title, desc in [
        (f1, "📷", "AI identification", "Upload a photo and let the trained model predict its waste category."),
        (f2, "♻️", "Recycling guidance", "Get simple preparation, reuse and disposal recommendations."),
        (f3, "📊", "Your impact dashboard", "Review your prediction history and category statistics."),
    ]:
        with col:
            st.markdown(f'<div class="feature-card"><div style="font-size:28px">{icon}</div><h3>{title}</h3><p>{desc}</p></div>', unsafe_allow_html=True)

    st.markdown("## Explore the six waste categories")
    cols = st.columns(3)
    for i, (name, (icon, desc)) in enumerate(category_descriptions.items()):
        with cols[i % 3]:
            st.markdown(f'<div class="category-card"><div class="category-icon">{icon}</div><div class="category-name">{name}</div><div class="category-desc">{desc}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="feature-card" style="text-align:center;min-height:0;">
      <div class="section-kicker">A simple four-step process</div>
      <h3>Upload → Identify → Learn → Recycle</h3>
      <p>Turn everyday waste decisions into more responsible habits.</p>
    </div>
    """, unsafe_allow_html=True)

# -------------------- IDENTIFY WASTE --------------------
elif page == "Identify Waste":
    st.markdown('<div class="section-kicker">AI image recognition</div>', unsafe_allow_html=True)
    st.title("Identify your waste")
    st.write("Upload a clear photo of one waste item. TrashTrack will predict its category and show practical recycling guidance.")
    uploaded_file = st.file_uploader("Choose a waste image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Your uploaded image", use_container_width=True)
        if st.button("✨ Identify waste", type="primary"):
            try:
                with st.spinner("Our AI is analysing your image..."):
                    model = load_model()
                    class_names = load_class_names()
                    if len(class_names) != model.output_shape[-1]:
                        raise ValueError("The number of class names does not match the model output.")
                    arr = np.asarray(image.resize((224, 224)), dtype=np.float32)
                    arr = preprocess_input(arr)
                    arr = np.expand_dims(arr, axis=0)
                    predictions = model.predict(arr, verbose=0)[0]
                    idx = int(np.argmax(predictions))
                    category = class_names[idx]
                    confidence = float(predictions[idx]) * 100
                info = waste_info.get(category, waste_info["trash"])
                st.toast("Waste identified successfully!", icon="♻️")
                st.success(f"Identified category: {category.capitalize()}")
                m1, m2 = st.columns(2)
                m1.metric("AI confidence", f"{confidence:.2f}%")
                m2.metric("Predicted category", category.capitalize())
                st.progress(min(max(confidence / 100, 0), 1))
                st.markdown("### Your recycling recommendation")
                a, b = st.columns(2)
                with a:
                    st.markdown(f'<div class="feature-card"><h3>♻️ What to do</h3><p>{info["action"]}</p><p><b>Preparation:</b> {info["prepare"]}</p></div>', unsafe_allow_html=True)
                with b:
                    st.markdown(f'<div class="feature-card"><h3>🌱 Reuse and dispose</h3><p><b>Reuse:</b> {info["reuse"]}</p><p><b>Avoid:</b> {info["avoid"]}</p><p><b>Suggested collection:</b> {info["bin"]}</p></div>', unsafe_allow_html=True)
                st.session_state.history.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "category": category.capitalize(), "confidence": round(confidence, 2)})
            except FileNotFoundError as error:
                st.error(f"Required file not found: {error}. Check the model and class_names filenames in your repository.")
            except Exception as error:
                st.error(f"Prediction error: {error}")
    else:
        st.info("Start by uploading a JPG or PNG image of a waste item.")
    if st.session_state.history:
        with st.expander("View your recent prediction history"):
            st.dataframe(st.session_state.history, use_container_width=True)

# -------------------- DASHBOARD --------------------
elif page == "Dashboard":
    st.markdown('<div class="section-kicker">Your activity at a glance</div>', unsafe_allow_html=True)
    st.title("Waste insights dashboard")
    history = st.session_state.history
    if not history:
        st.info("Your dashboard will come to life after your first waste identification.")
    else:
        categories = [x["category"] for x in history]
        counts = {name: categories.count(name) for name in sorted(set(categories))}
        avg = float(np.mean([x["confidence"] for x in history]))
        c1, c2, c3 = st.columns(3)
        for col, value, label in [(c1, str(len(history)), "Total predictions"), (c2, f"{avg:.1f}%", "Average confidence"), (c3, str(len(counts)), "Categories found")]:
            with col:
                st.markdown(f'<div class="stat-card"><div class="stat-value">{value}</div><div class="stat-label">{label}</div></div>', unsafe_allow_html=True)
        st.markdown("### Your waste breakdown")
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#192720")
        ax.set_facecolor("#192720")
        ax.bar(counts.keys(), counts.values(), color="#75d69a")
        ax.set_xlabel("Waste category", color="white")
        ax.set_ylabel("Predictions", color="white")
        ax.tick_params(colors="white")
        ax.spines["bottom"].set_color("#54705d")
        ax.spines["left"].set_color("#54705d")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title("Identified waste categories", color="white")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("### Prediction records")
        st.dataframe(history, use_container_width=True)

# -------------------- RECYCLING GUIDE --------------------
elif page == "Recycling Guide":
    st.markdown('<div class="section-kicker">Practical disposal advice</div>', unsafe_allow_html=True)
    st.title("Recycling guide")
    st.write("Choose a material to learn how to prepare, reuse and dispose of it responsibly.")
    selected = st.selectbox("Select a waste category", ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"])
    info = waste_info[selected.lower()]
    icon = category_descriptions[selected][0]
    st.markdown(f'<div class="hero"><div style="font-size:52px">{icon}</div><h1 style="font-size:34px">{selected}</h1><p>{info["description"]}</p></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="feature-card"><h3>♻️ What to do</h3><p>{info["action"]}</p><h3>🧼 How to prepare</h3><p>{info["prepare"]}</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="feature-card"><h3>🌱 Reuse idea</h3><p>{info["reuse"]}</p><h3>⚠️ What to avoid</h3><p>{info["avoid"]}</p><h3>📍 Suggested collection</h3><p>{info["bin"]}</p></div>', unsafe_allow_html=True)

# -------------------- ECO QUIZ --------------------
elif page == "Eco Quiz":
    st.markdown('<div class="section-kicker">Learn through play</div>', unsafe_allow_html=True)
    st.title("Eco quiz")
    st.write("Test your recycling knowledge with five quick questions.")
    if not st.session_state.quiz_started:
        st.markdown('<div class="feature-card"><h3>🌿 Ready to test your eco knowledge?</h3><p>Answer five questions and see your score at the end.</p></div>', unsafe_allow_html=True)
        if st.button("Start quiz", type="primary"):
            st.session_state.quiz_index = 0
            st.session_state.quiz_score = 0
            st.session_state.quiz_started = True
            st.session_state.quiz_finished = False
            st.rerun()
    elif st.session_state.quiz_finished:
        st.success(f"Quiz completed! Your score: {st.session_state.quiz_score}/{len(quiz_questions)}")
        st.balloons()
        if st.button("Play again"):
            st.session_state.quiz_index = 0
            st.session_state.quiz_score = 0
            st.session_state.quiz_started = False
            st.session_state.quiz_finished = False
            st.rerun()
    else:
        qi = st.session_state.quiz_index
        q = quiz_questions[qi]
        st.progress((qi + 1) / len(quiz_questions))
        st.caption(f"QUESTION {qi + 1} OF {len(quiz_questions)}")
        st.subheader(q["q"])
        answer = st.radio("Choose your answer", q["options"], key=f"eco_answer_{qi}")
        if st.button("Submit answer", type="primary"):
            if answer == q["answer"]:
                st.session_state.quiz_score += 1
                st.toast("Correct answer! Great work.", icon="🎉")
                st.success("Correct! " + q["explanation"])
            else:
                st.toast("Keep learning. You can do it!", icon="🌱")
                st.warning("Correct answer: " + q["answer"] + ". " + q["explanation"])
            if qi + 1 >= len(quiz_questions):
                st.session_state.quiz_finished = True
            else:
                st.session_state.quiz_index += 1
            st.rerun()

# -------------------- FAQ --------------------
elif page == "FAQ":
    st.markdown('<div class="section-kicker">Quick answers</div>', unsafe_allow_html=True)
    st.title("Recycling FAQ")
    st.write("Find simple answers to common waste and recycling questions.")
    faqs = [
        ("How should I recycle plastic?", "Empty and rinse plastic containers where appropriate, then follow local recycling rules."),
        ("Can wet paper be recycled?", "Wet or heavily contaminated paper is generally unsuitable for ordinary paper recycling. Keep paper clean and dry."),
        ("What should I do with glass?", "Empty and rinse glass containers. Handle broken glass carefully and follow local collection guidance."),
        ("How do I prepare cardboard?", "Flatten clean cardboard boxes and remove tape or plastic packaging."),
        ("Where should batteries go?", "Do not put batteries in ordinary household waste. Use a designated battery collection point."),
        ("What about electronic waste?", "Take electronic waste to an authorised e-waste collection or recycling centre."),
    ]
    for question, answer in faqs:
        with st.expander(question):
            st.write(answer)
    st.markdown("### Ask a quick question")
    question = st.text_input("Type a question about paper, plastic, glass, cardboard, metal, batteries or e-waste")
    if st.button("Get answer"):
        q = question.lower().strip()
        answers = {
            "plastic": "Empty and rinse plastic containers where appropriate. Follow local recycling rules.",
            "paper": "Keep paper clean and dry. Remove plastic covers and other materials.",
            "glass": "Empty and rinse glass containers. Handle broken glass carefully.",
            "cardboard": "Flatten clean cardboard boxes and remove tape or plastic packaging.",
            "metal": "Empty and rinse metal cans. Keep sharp edges safely contained.",
            "battery": "Use a designated battery collection point. Do not put batteries in general waste.",
            "electronic": "Take electronic waste to an authorised e-waste collection or recycling centre.",
            "e-waste": "Take electronic waste to an authorised e-waste collection or recycling centre.",
        }
        match = next((v for k, v in answers.items() if k in q), None)
        if not q:
            st.warning("Please enter a question.")
        elif match:
            st.toast("Answer found!", icon="💡")
            st.info(match)
        else:
            st.info("Try asking about plastic, paper, glass, cardboard, metal, batteries or electronic waste.")

# -------------------- ABOUT --------------------
elif page == "About":
    st.markdown('<div class="section-kicker">The idea behind the platform</div>', unsafe_allow_html=True)
    st.title("About TrashTrack")
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">Smart waste classification & recycling assistant</div>
      <h1 style="font-size:36px">Technology for a cleaner tomorrow.</h1>
      <p>TrashTrack helps users identify common waste materials and understand practical recycling and disposal methods.</p>
    </div>
    """, unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="feature-card"><h3>🧠 AI model</h3><p>A trained MobileNetV2 deep learning model predicts six waste categories from uploaded images.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="feature-card"><h3>🌍 Project objective</h3><p>Make waste identification easier and encourage better waste segregation and responsible recycling.</p></div>', unsafe_allow_html=True)
    st.markdown("### Technology used")
    st.write("Python · Streamlit · TensorFlow · MobileNetV2 · NumPy · Matplotlib")

st.markdown("<hr>", unsafe_allow_html=True)
st.caption("♻️ TrashTrack  |  AI-Based Waste Classification and Recycling Assistant")
