import streamlit as st
from summarizer import TextSummarizer
import requests
from bs4 import BeautifulSoup

# Initialize the summarizer outside the main function to avoid reloading the model on every rerun
@st.cache_resource
def get_summarizer():
    # Model changed to BART for potentially better conciseness
    return TextSummarizer(model_name="facebook/bart-large-cnn") # Or "t5-small" if you prefer

summarizer = get_summarizer()

def fetch_text_from_url(url):
    """Fetches text content from a given URL."""
    try:
        response = requests.get(url)
        response.raise_for_status() # Raise an exception for HTTP errors
        soup = BeautifulSoup(response.text, 'html.parser')
        # Try to find common article tags or just all paragraphs
        article_body = soup.find('article')
        if article_body:
            paragraphs = article_body.find_all('p')
        else:
            paragraphs = soup.find_all('p')
        text = ' '.join([p.get_text() for p in paragraphs])
        return text
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching URL: {e}")
        return None
    except Exception as e:
        st.error(f"Error parsing content from URL: {e}")
        return None

st.set_page_config(page_title="Text Summarization App", layout="wide")

st.title("📄 Text Summarizer")

st.markdown("""

""")

st.header("1. Enter Your Text or URL")

input_method = st.radio(
    "How would you like to provide the text?",
    ('Paste Text', 'Enter URL')
)

text_to_summarize = ""

if input_method == 'Paste Text':
    text_to_summarize = st.text_area(
        "Paste your text here (minimum 50 words recommended for good summary quality):",
        height=300,
        placeholder="e.g., Natural Language Processing (NLP) is a field of artificial intelligence..."
    )
elif input_method == 'Enter URL':
    url_input = st.text_input("Enter the URL of an article or document:")
    if st.button("Fetch Text from URL"):
        if url_input:
            with st.spinner("Fetching text from URL..."):
                fetched_text = fetch_text_from_url(url_input)
                if fetched_text:
                    text_to_summarize = fetched_text
                    st.text_area("Fetched Text (Review/Edit if needed):", value=fetched_text, height=300)
                else:
                    st.warning("Could not fetch text from the provided URL. Please try another URL or paste text directly.")
        else:
            st.warning("Please enter a URL.")


st.header("2. Adjust Summary Settings")

col1, col2 = st.columns(2)
with col1:
    # More aggressive default for min_length
    min_length = st.slider("Minimum Summary Length (words)", 5, 50, 15)
with col2:
    # More aggressive default for max_length
    max_length = st.slider("Maximum Summary Length (words)", 20, 150, 50) # Reduced max range for better control

if max_length <= min_length:
    st.error("Maximum length must be greater than minimum length.")
    # Automatically adjust if user creates an invalid range
    max_length = min_length + 5 if min_length + 5 <= 150 else min_length + 1 # Ensure it stays within bounds
    st.info(f"Adjusted Max Length to {max_length} for validity.")

st.header("3. Generate Summary")

if st.button("Generate Summary", type="primary"):
    if not text_to_summarize.strip():
        st.warning("Please enter or fetch some text to summarize.")
    else:
        with st.spinner("Generating summary... This might take a moment."):
            summary_output = summarizer.summarize_text(text_to_summarize, min_length=min_length, max_length=max_length)
            st.subheader("Generated Summary:")
            st.success(summary_output)
            st.info(f"Summary length: {len(summary_output.split())} words") # Add length info

st.sidebar.header("About This App")
st.sidebar.info(
    "This application uses a pre-trained Hugging Face Transformers model "
    "(currently `facebook/bart-large-cnn` for better conciseness) "
    "for abstractive text summarization. "
    "It demonstrates how to build an NLP application with a user-friendly interface using Streamlit."
)
st.sidebar.markdown("---")
st.sidebar.markdown("[GitHub Repository (Coming Soon)](https://github.com/your-username/your-repo-name)") # Update with your repo