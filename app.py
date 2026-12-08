
# ============================================================
# TRASHTRACK - AI WASTE CLASSIFICATION AND RECYCLING ASSISTANT
# ============================================================



import gradio as gr
import tensorflow as tf
import numpy as np
import json
import os
import io
import base64
import requests
import matplotlib.pyplot as plt

from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# 1. LOAD TRAINED AI MODEL
# ============================================================

MODEL_PATH = "TrashTrack_MobileNetV2.keras"
CLASS_PATH = "class_names.json"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Please upload TrashTrack_MobileNetV2.keras")

if not os.path.exists(CLASS_PATH):
    raise FileNotFoundError("Please upload class_names.json")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    class_data = json.load(f)

if isinstance(class_data, dict):
    class_names = list(class_data.keys())
else:
    class_names = class_data

class_names = [str(x).lower() for x in class_names]

print("AI model loaded successfully!")
print("Classes:", class_names)


# ============================================================
# 2. WASTE CATEGORY INFORMATION
# ============================================================

waste_info = {
    "cardboard": {
        "description": "Cardboard is commonly used in boxes and packaging.",
        "action": "Recycle clean and dry cardboard.",
        "prepare": "Flatten boxes and remove tape and plastic.",
        "reuse": "Use boxes for storage, crafts and packaging.",
        "avoid": "Do not mix wet or oil-soaked cardboard with clean recyclables.",
        "bin": "Paper and cardboard collection"
    },

    "glass": {
        "description": "Glass is commonly found in bottles and jars.",
        "action": "Separate glass for suitable recycling collection.",
        "prepare": "Empty and rinse containers. Handle broken glass carefully.",
        "reuse": "Reuse suitable jars for storage.",
        "avoid": "Do not mix broken glass with ordinary recyclables.",
        "bin": "Glass collection point"
    },

    "metal": {
        "description": "Metal waste includes cans and metal packaging.",
        "action": "Recycle clean metal containers where accepted.",
        "prepare": "Empty and rinse cans before recycling.",
        "reuse": "Reuse suitable metal containers.",
        "avoid": "Keep sharp edges safely contained.",
        "bin": "Metal recycling collection"
    },

    "paper": {
        "description": "Paper waste includes newspapers, notebooks and sheets.",
        "action": "Collect clean and dry paper for recycling.",
        "prepare": "Remove plastic covers and other materials.",
        "reuse": "Use one-sided sheets for rough work.",
        "avoid": "Avoid mixing wet or heavily contaminated paper.",
        "bin": "Paper recycling collection"
    },

    "plastic": {
        "description": "Plastic waste includes bottles and packaging.",
        "action": "Sort plastic according to local recycling rules.",
        "prepare": "Empty, rinse and dry containers where appropriate.",
        "reuse": "Reuse suitable containers.",
        "avoid": "Never burn plastic.",
        "bin": "Plastic recycling collection"
    },

    "trash": {
        "description": "Trash includes mixed or non-recyclable waste.",
        "action": "Dispose of residual waste according to local guidelines.",
        "prepare": "Separate recyclable and hazardous materials first.",
        "reuse": "Check whether any part can be reused.",
        "avoid": "Do not put batteries or electronic waste in general trash.",
        "bin": "General waste collection"
    }
}


# ============================================================
# 3. CATEGORY IMAGE CREATION
# ============================================================

# These local illustrations guarantee that category cards
# never appear empty, even if internet images fail.

image_folder = "trashtrack_images"
os.makedirs(image_folder, exist_ok=True)

category_colors = {
    "cardboard": (112, 76, 49),
    "glass": (53, 111, 119),
    "metal": (92, 101, 119),
    "paper": (116, 93, 151),
    "plastic": (74, 103, 166),
    "trash": (91, 81, 101)
}

category_symbols = {
    "cardboard": "BOX",
    "glass": "GLASS",
    "metal": "METAL",
    "paper": "PAPER",
    "plastic": "PLASTIC",
    "trash": "WASTE"
}


def create_fallback_image(category):

    path = os.path.join(image_folder, category + ".jpg")

    img = Image.new(
        "RGB",
        (700, 450),
        category_colors[category]
    )

    draw = ImageDraw.Draw(img)

    # Decorative circles
    draw.ellipse(
        (450, -80, 800, 270),
        fill=tuple(min(255, c + 30) for c in category_colors[category])
    )

    draw.ellipse(
        (-100, 270, 250, 620),
        fill=tuple(max(0, c - 20) for c in category_colors[category])
    )

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            48
        )
    except Exception:
        font = ImageFont.load_default()

    text = category_symbols[category]

    draw.text(
        (55, 180),
        text,
        fill="white",
        font=font
    )

    draw.text(
        (55, 250),
        "TRASHTRACK",
        fill=(240, 230, 255)
    )

    img.save(path, quality=90)

    return path


# Optional real photographs. If a download fails, the
# local category illustration is used automatically.

image_urls = {
    "cardboard": "https://loremflickr.com/700/450/cardboard,boxes",
    "glass": "https://loremflickr.com/700/450/glass,bottles",
    "metal": "https://loremflickr.com/700/450/metal,cans",
    "paper": "https://loremflickr.com/700/450/paper,newspaper",
    "plastic": "https://loremflickr.com/700/450/plastic,bottles",
    "trash": "https://loremflickr.com/700/450/waste,garbage"
}


def get_image(category):

    path = os.path.join(image_folder, category + ".jpg")

    try:
        response = requests.get(
            image_urls[category],
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        response.raise_for_status()

        image = Image.open(
            io.BytesIO(response.content)
        ).convert("RGB")

        image.save(path, quality=90)

        return path

    except Exception as e:
        print("Using fallback illustration for", category)
        return create_fallback_image(category)


for category in image_urls:
    get_image(category)


def image_to_base64(path):

    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    return "data:image/jpeg;base64," + encoded


# ============================================================
# 4. HOME PAGE CATEGORY CARDS
# ============================================================

category_descriptions = {
    "cardboard": "Boxes and packaging",
    "glass": "Bottles and jars",
    "metal": "Cans and metal items",
    "paper": "Newspapers and sheets",
    "plastic": "Bottles and containers",
    "trash": "Mixed residual waste"
}


def create_category_card(category):

    path = get_image(category)
    img_src = image_to_base64(path)

    return f"""
    <div class="category-card">
        <img src="{img_src}" alt="{category}">
        <div class="category-overlay">
            <h3>{category.capitalize()}</h3>
            <p>{category_descriptions[category]}</p>
        </div>
    </div>
    """


# ============================================================
# 5. CUSTOM CSS
# ============================================================

custom_css = """

.gradio-container {
    font-family: 'Segoe UI', sans-serif !important;
    background: #f8f5ff !important;
}

#hero {
    background: linear-gradient(135deg, #30204f, #7654a8);
    padding: 45px 20px;
    border-radius: 22px;
    text-align: center;
    margin-bottom: 20px;
}

#hero h1 {
    color: white !important;
    font-size: 44px;
    font-weight: 800;
}

#hero p {
    color: white !important;
    font-size: 16px;
    line-height: 1.7;
}

.section-title {
    color: #56367e !important;
    font-size: 27px;
    font-weight: 800;
    margin: 20px 0;
}

.category-card {
    position: relative;
    height: 230px;
    width: 100%;
    overflow: hidden;
    border-radius: 18px;
    background: #7654a8;
    margin-bottom: 14px;
}

.category-card img {
    position: absolute;
    width: 100%;
    height: 100%;
    object-fit: cover;
    inset: 0;
}

.category-overlay {
    position: absolute;
    bottom: 0;
    left: 0;
    right: 0;
    padding: 20px;
    background: linear-gradient(
        transparent,
        rgba(28, 15, 42, 0.95)
    );
}

.category-overlay h3,
.category-overlay p {
    color: white !important;
    text-shadow: 0 2px 5px black;
}

.category-overlay h3 {
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 5px;
}

.category-overlay p {
    font-size: 14px;
    margin: 0;
}

.info-card {
    background: white;
    border: 1px solid #e4d7f5;
    border-radius: 17px;
    padding: 22px;
    margin-bottom: 15px;
    color: #352348 !important;
}

.info-card h2,
.info-card h3,
.info-card p,
.info-card li {
    color: #352348 !important;
}

.result-card {
    background: #f0e8ff;
    border: 1px solid #d8c4f5;
    border-radius: 16px;
    padding: 22px;
    color: #392456 !important;
}

.result-card h2,
.result-card h3,
.result-card p {
    color: #392456 !important;
}

.footer {
    text-align: center;
    padding: 20px;
    color: #755c91;
}

#navigation button {
    font-weight: 700 !important;
}

button {
    border-radius: 12px !important;
}

body.dark-mode .gradio-container {
    background: #191326 !important;
    color: white !important;
}

body.dark-mode .info-card {
    background: #302440 !important;
    border-color: #56416e !important;
}

body.dark-mode .info-card h2,
body.dark-mode .info-card h3,
body.dark-mode .info-card p,
body.dark-mode .info-card li {
    color: white !important;
}

body.dark-mode .section-title {
    color: #e3cfff !important;
}

@media(max-width: 600px) {
    #hero h1 {
        font-size: 31px;
    }

    .category-card {
        height: 190px;
    }
}

"""


# ============================================================
# 6. AI WASTE PREDICTION
# ============================================================

def predict_waste(image, history):

    if image is None:
        return (
            "<div class='result-card'>Please upload an image first.</div>",
            "",
            history or [],
            history_to_table(history or [])
        )

    try:

        img = Image.fromarray(image).convert("RGB")
        img = img.resize((224, 224))

        arr = np.array(img, dtype=np.float32)
        arr = preprocess_input(arr)
        arr = np.expand_dims(arr, axis=0)

        predictions = model.predict(arr, verbose=0)[0]

        index = int(np.argmax(predictions))
        category = class_names[index]
        confidence = float(predictions[index]) * 100

        info = waste_info.get(category, waste_info["trash"])

        result_html = f"""
        <div class="result-card">
            <h2>Identification Result</h2>
            <h1 style="color:#7044a0!important;font-size:34px;">
                {category.capitalize()}
            </h1>
            <p>{info['description']}</p>
            <h3>Confidence: {confidence:.2f}%</h3>
        </div>
        """

        advice_html = f"""
        <div class="info-card">
            <h2>Recycling Recommendation</h2>
            <p><b>What to do:</b> {info['action']}</p>
            <p><b>Preparation:</b> {info['prepare']}</p>
            <p><b>Reuse idea:</b> {info['reuse']}</p>
            <p><b>What to avoid:</b> {info['avoid']}</p>
            <p><b>Suggested collection:</b> {info['bin']}</p>
        </div>
        """

        history = list(history or [])

        history.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "category": category.capitalize(),
            "confidence": round(confidence, 2)
        })

        return (
            result_html,
            advice_html,
            history,
            history_to_table(history)
        )

    except Exception as e:

        return (
            f"<div class='result-card'>Prediction error: {str(e)}</div>",
            "",
            history or [],
            history_to_table(history or [])
        )


def history_to_table(history):

    return [
        [
            item["time"],
            item["category"],
            str(item["confidence"]) + "%"
        ]
        for item in (history or [])
    ]


# ============================================================
# 7. ANALYTICS DASHBOARD
# ============================================================

def dashboard(history):

    history = history or []

    if not history:
        return (
            """
            <div class="info-card">
                <h2>Your Analytics Dashboard</h2>
                <p>No predictions yet. Identify some waste to see your statistics.</p>
            </div>
            """,
            None
        )

    categories = [x["category"] for x in history]

    counts = {
        name: categories.count(name)
        for name in sorted(set(categories))
    }

    average = np.mean([
        x["confidence"] for x in history
    ])

    summary = f"""
    <div class="info-card">
        <h2>Your Analytics Dashboard</h2>
        <h3>Total Predictions: {len(history)}</h3>
        <h3>Average Confidence: {average:.2f}%</h3>
        <h3>Categories Identified: {len(counts)}</h3>
    </div>
    """

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(counts.keys(), counts.values())

    ax.set_title("Waste Categories Identified")
    ax.set_xlabel("Waste Category")
    ax.set_ylabel("Number of Predictions")

    plt.xticks(rotation=25)
    plt.tight_layout()

    return summary, fig


# ============================================================
# 8. RECYCLING GUIDE
# ============================================================

def show_guide(category):

    info = waste_info[category.lower()]

    return f"""
    <div class="info-card">
        <h2>{category.capitalize()} Recycling Guide</h2>
        <p><b>Description:</b> {info['description']}</p>
        <p><b>What to do:</b> {info['action']}</p>
        <p><b>How to prepare:</b> {info['prepare']}</p>
        <p><b>Reuse:</b> {info['reuse']}</p>
        <p><b>Avoid:</b> {info['avoid']}</p>
        <p><b>Suggested collection:</b> {info['bin']}</p>
    </div>
    """


# ============================================================
# 9. ECO QUIZ
# ============================================================

quiz_questions = [

    {
        "q": "Which bin is suitable for clean paper?",
        "options": [
            "Paper recycling bin",
            "General waste bin",
            "Food waste bin"
        ],
        "answer": "Paper recycling bin",
        "explanation": "Clean, dry paper can be collected for recycling."
    },

    {
        "q": "What should you do before recycling a plastic bottle?",
        "options": [
            "Burn it",
            "Empty and rinse it",
            "Fill it with water"
        ],
        "answer": "Empty and rinse it",
        "explanation": "Empty and rinse plastic containers where appropriate."
    },

    {
        "q": "Which material is commonly used to make jars?",
        "options": [
            "Glass",
            "Paper",
            "Cardboard"
        ],
        "answer": "Glass",
        "explanation": "Many food jars and beverage bottles are made of glass."
    },

    {
        "q": "What should you do with cardboard boxes?",
        "options": [
            "Flatten them",
            "Burn them",
            "Mix with wet waste"
        ],
        "answer": "Flatten them",
        "explanation": "Flattening boxes makes storage and collection easier."
    },

    {
        "q": "Where should batteries generally be disposed of?",
        "options": [
            "General waste",
            "Special battery collection",
            "Paper bin"
        ],
        "answer": "Special battery collection",
        "explanation": "Batteries require suitable collection because they can be hazardous."
    }

]


def start_quiz():

    question = quiz_questions[0]

    return (
        f"<div class='info-card'><h3>Question 1 of 5</h3><h2>{question['q']}</h2></div>",
        gr.update(choices=question["options"], value=None),
        "",
        0,
        0
    )


def submit_quiz(answer, index, score):

    if answer is None:
        return (
            "Please select an answer.",
            index,
            score,
            gr.update()
        )

    if index >= len(quiz_questions):
        return (
            "Quiz completed. Press Restart Quiz to play again.",
            index,
            score,
            gr.update(visible=False)
        )

    question = quiz_questions[index]

    if answer == question["answer"]:
        score += 1
        feedback = "Correct! " + question["explanation"]
    else:
        feedback = (
            "Incorrect. Correct answer: "
            + question["answer"]
            + ". "
            + question["explanation"]
        )

    index += 1

    if index >= len(quiz_questions):

        next_question = f"""
        <div class="info-card">
            <h2>Quiz Completed!</h2>
            <h3>Your Score: {score}/5</h3>
            <p>Keep learning and recycling responsibly.</p>
        </div>
        """

        choices_update = gr.update(choices=[], value=None)
        button_update = gr.update(visible=False)

    else:

        q = quiz_questions[index]

        next_question = f"""
        <div class="info-card">
            <h3>Question {index + 1} of 5</h3>
            <h2>{q['q']}</h2>
        </div>
        """

        choices_update = gr.update(
            choices=q["options"],
            value=None
        )

        button_update = gr.update(visible=True)

    return (
        feedback,
        index,
        score,
        next_question,
        choices_update,
        button_update
    )


# ============================================================
# 10. FAQ ASSISTANT
# ============================================================

def faq_answer(question):

    q = (question or "").lower()

    if not q.strip():
        return "Please enter a question."

    if "plastic" in q:
        answer = "Empty and rinse plastic containers where appropriate. Follow local recycling rules."

    elif "paper" in q:
        answer = "Keep paper clean and dry. Remove plastic covers and other materials."

    elif "glass" in q:
        answer = "Empty and rinse glass containers. Handle broken glass carefully."

    elif "cardboard" in q:
        answer = "Flatten clean cardboard boxes and remove tape or plastic packaging."

    elif "metal" in q:
        answer = "Empty and rinse metal cans. Keep sharp edges safely contained."

    elif "battery" in q:
        answer = "Do not put batteries in ordinary household waste. Use a designated battery collection point."

    elif "electronic" in q or "e-waste" in q:
        answer = "Take electronic waste to an authorised e-waste collection or recycling centre."

    elif "recycle" in q:
        answer = "Separate waste by material, keep recyclables clean and dry, and follow local collection rules."

    else:
        answer = "Ask about cardboard, glass, metal, paper, plastic, batteries or electronic waste."

    return answer


# ============================================================
# 11. BUILD WEBSITE
# ============================================================

with gr.Blocks(
    title="TrashTrack - Smart Waste Assistant"
) as demo:

    # States

    history_state = gr.State([])
    quiz_index = gr.State(0)
    quiz_score = gr.State(0)

    # Header

    gr.HTML("""
    <div id="hero">
        <h1>TrashTrack</h1>
        <p>Smart Waste Classification and Recycling Assistant</p>
        <p>Identify waste, understand its category and discover
        responsible disposal methods.</p>
    </div>
    """)

    # Navigation

    with gr.Row(elem_id="navigation"):
        home_btn = gr.Button("Home")
        identify_btn = gr.Button("Identify Waste")
        dashboard_btn = gr.Button("Dashboard")
        guide_btn = gr.Button("Recycling Guide")
        quiz_btn = gr.Button("Eco Quiz")
        faq_btn = gr.Button("FAQ")
        about_btn = gr.Button("About")

    with gr.Row():
        dark_btn = gr.Button("Toggle Light / Dark Mode")

    # ========================================================
    # HOME PAGE
    # ========================================================

    with gr.Column(visible=True) as home_page:

        gr.HTML("""
        <h2 class="section-title">Welcome to TrashTrack</h2>

        <div class="info-card">
            <h3>Make waste sorting easier.</h3>
            <p>Upload an image of waste and let our trained
            MobileNetV2 model identify its category.</p>
        </div>

        <h2 class="section-title">Explore Waste Categories</h2>
        """)

        with gr.Row():
            with gr.Column():
                gr.HTML(create_category_card("cardboard"))

            with gr.Column():
                gr.HTML(create_category_card("glass"))

            with gr.Column():
                gr.HTML(create_category_card("metal"))

        with gr.Row():
            with gr.Column():
                gr.HTML(create_category_card("paper"))

            with gr.Column():
                gr.HTML(create_category_card("plastic"))

            with gr.Column():
                gr.HTML(create_category_card("trash"))

        gr.HTML("""
        <div class="info-card">
            <h2>How TrashTrack Works</h2>
            <ol>
                <li>Upload a waste image.</li>
                <li>AI analyses the image.</li>
                <li>Get the predicted waste category.</li>
                <li>Read recycling and disposal recommendations.</li>
            </ol>
        </div>
        """)

    # ========================================================
    # IDENTIFY PAGE
    # ========================================================

    with gr.Column(visible=False) as identify_page:

        gr.HTML('<h2 class="section-title">Identify Your Waste</h2>')

        input_image = gr.Image(
            label="Upload Waste Image",
            type="numpy"
        )

        with gr.Row():
            predict_btn = gr.Button(
                "Identify Waste",
                variant="primary"
            )

            clear_btn = gr.Button("Clear")

        result_output = gr.HTML()
        advice_output = gr.HTML()

        gr.HTML('<h2 class="section-title">Prediction History</h2>')

        history_table = gr.Dataframe(
            headers=["Time", "Category", "Confidence"],
            interactive=False
        )

        predict_btn.click(
            predict_waste,
            inputs=[input_image, history_state],
            outputs=[
                result_output,
                advice_output,
                history_state,
                history_table
            ]
        )

        clear_btn.click(
            lambda: (None, "", ""),
            outputs=[
                input_image,
                result_output,
                advice_output
            ]
        )

    # ========================================================
    # DASHBOARD PAGE
    # ========================================================

    with gr.Column(visible=False) as dashboard_page:

        gr.HTML('<h2 class="section-title">Analytics Dashboard</h2>')

        dashboard_text = gr.HTML()
        dashboard_plot = gr.Plot()

        refresh_dashboard = gr.Button(
            "Refresh Dashboard",
            variant="primary"
        )

        refresh_dashboard.click(
            dashboard,
            inputs=history_state,
            outputs=[
                dashboard_text,
                dashboard_plot
            ]
        )

    # ========================================================
    # RECYCLING GUIDE PAGE
    # ========================================================

    with gr.Column(visible=False) as guide_page:

        gr.HTML('<h2 class="section-title">Recycling Guide</h2>')

        guide_dropdown = gr.Dropdown(
            choices=[
                "Cardboard",
                "Glass",
                "Metal",
                "Paper",
                "Plastic",
                "Trash"
            ],
            value="Plastic",
            label="Choose a waste category"
        )

        guide_output = gr.HTML(
            value=show_guide("Plastic")
        )

        guide_dropdown.change(
            show_guide,
            inputs=guide_dropdown,
            outputs=guide_output
        )

    # ========================================================
    # ECO QUIZ PAGE
    # ========================================================

    with gr.Column(visible=False) as quiz_page:

        gr.HTML('<h2 class="section-title">Eco Quiz</h2>')

        quiz_question = gr.HTML(
            value="<div class='info-card'><h3>Test your recycling knowledge!</h3><p>Press Start Quiz to begin.</p></div>"
        )

        quiz_choices = gr.Radio(
            choices=[],
            label="Select your answer"
        )

        quiz_feedback = gr.HTML()

        start_quiz_btn = gr.Button(
            "Start / Restart Quiz",
            variant="secondary"
        )

        submit_quiz_btn = gr.Button(
            "Submit Answer",
            variant="primary",
            visible=False
        )

        start_quiz_btn.click(
            start_quiz,
            outputs=[
                quiz_question,
                quiz_choices,
                quiz_feedback,
                quiz_index,
                quiz_score
            ]
        ).then(
            lambda: gr.update(visible=True),
            outputs=submit_quiz_btn
        )

        submit_quiz_btn.click(
            submit_quiz,
            inputs=[
                quiz_choices,
                quiz_index,
                quiz_score
            ],
            outputs=[
                quiz_feedback,
                quiz_index,
                quiz_score,
                quiz_question,
                quiz_choices,
                submit_quiz_btn
            ]
        )

    # ========================================================
    # FAQ PAGE
    # ========================================================

    with gr.Column(visible=False) as faq_page:

        gr.HTML('<h2 class="section-title">Recycling FAQ Assistant</h2>')

        faq_input = gr.Textbox(
            label="Ask a recycling question",
            placeholder="Example: How should I dispose of batteries?"
        )

        faq_submit = gr.Button(
            "Ask Question",
            variant="primary"
        )

        faq_output = gr.HTML()

        faq_submit.click(
            lambda q: (
                "<div class='info-card'><h3>Answer</h3><p>"
                + faq_answer(q)
                + "</p></div>"
            ),
            inputs=faq_input,
            outputs=faq_output
        )

    # ========================================================
    # ABOUT PAGE
    # ========================================================

    with gr.Column(visible=False) as about_page:

        gr.HTML("""
        <div class="info-card">
            <h2>About TrashTrack</h2>

            <p>TrashTrack is an AI-based waste classification
            and recycling recommendation system.</p>

            <h3>Technology Used</h3>
            <ul>
                <li>Python</li>
                <li>TensorFlow</li>
                <li>MobileNetV2</li>
                <li>Gradio</li>
                <li>Matplotlib</li>
            </ul>

            <h3>AI Model</h3>

            <p>The system uses a trained MobileNetV2 deep learning
            model to classify images into six waste categories:
            cardboard, glass, metal, paper, plastic and trash.</p>

            <h3>Project Objective</h3>

            <p>To make waste identification easier and encourage
            better waste segregation and responsible recycling.</p>
        </div>
        """)

    # Footer

    gr.HTML("""
    <div class="footer">
        TrashTrack | AI-Based Waste Classification and Recycling Assistant
    </div>
    """)

    # ========================================================
    # PAGE NAVIGATION
    # ========================================================

    pages = [
        home_page,
        identify_page,
        dashboard_page,
        guide_page,
        quiz_page,
        faq_page,
        about_page
    ]

    def navigate(page_number):

        return [
            gr.update(visible=(i == page_number))
            for i in range(len(pages))
        ]

    home_btn.click(
        lambda: navigate(0),
        outputs=pages
    )

    identify_btn.click(
        lambda: navigate(1),
        outputs=pages
    )

    dashboard_btn.click(
        lambda: navigate(2),
        outputs=pages
    )

    guide_btn.click(
        lambda: navigate(3),
        outputs=pages
    )

    quiz_btn.click(
        lambda: navigate(4),
        outputs=pages
    )

    faq_btn.click(
        lambda: navigate(5),
        outputs=pages
    )

    about_btn.click(
        lambda: navigate(6),
        outputs=pages
    )

    # ========================================================
    # LIGHT / DARK MODE
    # ========================================================

    dark_btn.click(
        fn=None,
        js="""
        () => {
            document.body.classList.toggle('dark-mode');
        }
        """
    )


# ============================================================
# 12. LAUNCH WEBSITE
# ============================================================

demo.launch(
    share=True,
    debug=True,
    show_error=True,
    css=custom_css,
    theme=gr.themes.Soft(
        primary_hue="purple",
        secondary_hue="pink"
    )
)
