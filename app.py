import os
import tempfile
import base64
import streamlit as st
import pandas as pd
from agent import FashionAgent

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

st.set_page_config(
    page_title="TailorTalk",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #faf9f6; }
    .stChatMessage {
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .catalog-card {
        border: 1px solid #e8e5e0;
        border-radius: 10px;
        padding: 10px;
        background: #ffffff;
        text-align: center;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        margin-bottom: 12px;
    }
    .catalog-card img {
        border-radius: 6px;
        width: 100%;
        height: auto;
    }
    .score-badge {
        display: inline-block;
        background-color: #f3ece6;
        color: #614d3f;
        font-size: 11px;
        font-weight: 600;
        padding: 4px 8px;
        border-radius: 12px;
        margin-top: 10px;
    }
    .buy-btn {
        display: block;
        margin-top: 10px;
        padding: 8px;
        background-color: #d4a373;
        color: white !important;
        font-size: 13px;
        font-weight: 600;
        text-decoration: none;
        border-radius: 6px;
    }
    .buy-btn:hover { background-color: #b5895d; }
</style>
""", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Add it to .streamlit/secrets.toml.")
    st.stop()

@st.cache_resource
def load_agent():
    return FashionAgent(api_key=api_key)

@st.cache_data
def load_csv_metadata():
    try:
        return pd.read_csv("byrappa_tejas_31july.csv")
    except Exception as e:
        st.warning(f"Could not load CSV: {e}")
        return None

agent = load_agent()
df_meta = load_csv_metadata()

def get_website_link(filename: str, df: pd.DataFrame) -> str:
    if df is None:
        return "#"
    try:
        idx = int(os.path.splitext(filename)[0])
        return str(df.iloc[idx]["Website Link"])
    except:
        return "#"

def get_base64_image(image_path: str) -> str:
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except:
        return ""

def render_results(results):
    cols = st.columns(min(len(results), 5))
    for col, res in zip(cols, results):
        link = get_website_link(res['filename'], df_meta)
        img_b64 = get_base64_image(res['path'])
        
        with col:
            html_card = f"""
            <div class="catalog-card">
                <img src="data:image/jpeg;base64,{img_b64}" />
                <div class="score-badge">Similarity: {res['score']}</div>
                <a href="{link}" target="_blank" class="buy-btn">View on Website</a>
            </div>
            """
            st.markdown(html_card, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Search Input")
    st.caption("Upload an image to search the saree index.")

    uploaded_file = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )
    image_url = st.text_input("Or paste an image URL", placeholder="https://...")

    query_image_ref = None

    if uploaded_file:
        suffix = os.path.splitext(uploaded_file.name)[1]
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded_file.getvalue())
        tmp.close()
        query_image_ref = tmp.name
        st.image(uploaded_file, caption="Query Preview")
    elif image_url:
        query_image_ref = image_url
        st.image(image_url, caption="Query Preview")

st.title("TailorTalk")
st.caption("Fine-grained visual similarity search for saree catalogues.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_history" not in st.session_state:
    st.session_state.agent_history = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("results"):
            render_results(msg["results"])

user_text = st.chat_input("Ask about sarees or request a visual match...")

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.write(user_text)

    with st.chat_message("assistant"):
        with st.spinner("Processing catalogue query..."):
            try:
                reply_text, results = agent.process_message(
                    user_text=user_text,
                    history=st.session_state.agent_history,
                    image_path=query_image_ref
                )

                st.write(reply_text)

                if results:
                    render_results(results)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": reply_text,
                    "results": results
                })

            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    st.warning("The AI servers are currently processing requests. Please wait about 20 seconds and try again.")
                elif "503" in error_msg or "UNAVAILABLE" in error_msg:
                    st.warning("The model is experiencing high demand. Please wait a few seconds and try again.")
                else:
                    st.error(f"Error: {error_msg}")