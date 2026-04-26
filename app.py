import streamlit as st
import sqlite3
import hashlib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ---------------------- CONFIG ----------------------
st.set_page_config(page_title="AI Fake News Detector", layout="centered")

# ---------------------- DATABASE ----------------------
def connect_db():
    return sqlite3.connect("users.db", check_same_thread=False)

conn = connect_db()
c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    password TEXT
)
""")
conn.commit()

# ---------------------- HELPERS ----------------------
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def signup_user(username, password):
    try:
        c.execute("INSERT INTO users VALUES (?, ?)", (username, hash_password(password)))
        conn.commit()
        return True
    except:
        return False


def login_user(username, password):
    c.execute("SELECT * FROM users WHERE username=? AND password=?",
              (username, hash_password(password)))
    return c.fetchone()


# ---------------------- MODEL LOAD ----------------------
@st.cache_resource
def load_model():
    path = "./roberta-fake-news-classification-local"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    return tokenizer, model


# ---------------------- SESSION ----------------------
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

if 'username' not in st.session_state:
    st.session_state.username = ""


# ---------------------- UI DESIGN ----------------------
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.title {
    font-size: 40px;
    font-weight: bold;
    text-align: center;
    color: #00ADB5;
}

.card {
    padding: 20px;
    border-radius: 15px;
    background-color: #1E1E1E;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.5);
}

.stButton>button {
    background-color: #00ADB5;
    color: white;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">📰 AI Fake News Detector</div>', unsafe_allow_html=True)

# ---------------------- AUTH ----------------------
menu = ["Login", "Signup"]
choice = st.sidebar.selectbox("Menu", menu)

if not st.session_state.logged_in:

    if choice == "Login":
        st.subheader("Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type='password')

        if st.button("Login"):
            if login_user(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.success("Login Successful")
                st.rerun()
            else:
                st.error("Invalid Credentials")

    elif choice == "Signup":
        st.subheader("Create Account")
        new_user = st.text_input("Username")
        new_pass = st.text_input("Password", type='password')

        if st.button("Signup"):
            if signup_user(new_user, new_pass):
                st.success("Account created! Please login.")
            else:
                st.error("Username already exists")


# ---------------------- MAIN APP ----------------------
else:
    st.sidebar.success(f"Logged in as {st.session_state.username}")

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    st.markdown("---")
    st.subheader("🔍 Predict News Authenticity")

    tokenizer, model = load_model()

    news = st.text_area("Paste news content here:", height=200)

    if st.button("Analyze News"):
        if news.strip() == "":
            st.warning("Please enter news text")
        else:
            inputs = tokenizer(news, return_tensors="pt", truncation=True, padding=True)

            with torch.no_grad():
                outputs = model(**inputs)

            logits = outputs.logits
            probs = torch.softmax(logits, dim=1).squeeze().tolist()
            pred = torch.argmax(logits).item()

            label_map = {0: "FAKE ❌", 1: "TRUE ✅"}

            st.markdown("---")
            st.subheader("📊 Result")

            st.success(f"Prediction: {label_map[pred]}")

            st.write("Confidence Scores:")
            st.progress(probs[1])
            st.write(f"TRUE: {probs[1]:.4f}")
            st.write(f"FAKE: {probs[0]:.4f}")

            if pred == 1:
                st.balloons()
