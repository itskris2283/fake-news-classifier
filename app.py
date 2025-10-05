import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from url_classifier import classify_article, extract_article_from_url

# Set page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide"
)

# Title and description
st.title("📰 Fake News Detector")
st.markdown("""
This application uses machine learning to classify news articles as real or fake based on their content.

Enter a URL to a news article below to check its credibility.
""")

# Sidebar with information
with st.sidebar:
    st.header("About")
    st.info("""
    This application uses a machine learning model trained on the WELFake dataset, 
    which contains over 72,000 news articles labeled as real or fake.
    
    The model analyzes the text content of the article to determine if it's likely to be fake news.
    """)
    
    st.header("Dataset Information")
    try:
        # Load a small sample of the dataset for display
        df = pd.read_csv('WELFake_Dataset.csv', nrows=1000)
        
        # Display class distribution
        st.subheader("Class Distribution")
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.countplot(x='label', data=df, ax=ax)
        ax.set_xlabel('Label (0=Fake, 1=Real)')
        ax.set_ylabel('Count')
        st.pyplot(fig)
        
        # Display some statistics
        st.subheader("Dataset Statistics")
        st.write(f"Total articles in dataset: 72,134")
        st.write(f"Fake news articles: 35,028 (48.6%)")
        st.write(f"Real news articles: 37,106 (51.4%)")
    except Exception as e:
        st.error(f"Error loading dataset: {e}")

# Main content
url_input = st.text_input("Enter the URL of a news article:", "")

if st.button("Check Credibility", type="primary"):
    if url_input:
        with st.spinner("Analyzing the article..."):
            # Call the classify_article function from url_classifier.py
            result = classify_article(url_input)
            
            if result:
                # Create columns for the results
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    # Display the prediction with appropriate styling
                    st.subheader("Prediction")
                    if result['prediction'] == 1:
                        st.success("REAL NEWS")
                    else:
                        st.error("FAKE NEWS")
                    
                    # Display confidence score
                    st.subheader("Confidence")
                    st.metric("Score", f"{result['confidence']:.2f}")
                    
                    # Display a gauge chart for confidence
                    fig, ax = plt.subplots(figsize=(4, 0.5))
                    ax.barh(0, result['confidence'], color='green' if result['prediction'] == 1 else 'red')
                    ax.barh(0, 1, color='lightgray', zorder=0)
                    ax.set_xlim(0, 1)
                    ax.set_ylim(-0.5, 0.5)
                    ax.axis('off')
                    st.pyplot(fig)
                
                with col2:
                    # Display article content
                    st.subheader("Article Content Preview")
                    st.markdown(f"**Source:** {url_input}")
                    st.markdown(f"""```
{result['content_preview']}
```""")
            else:
                st.error("Failed to analyze the article. Please check the URL and try again.")
    else:
        st.warning("Please enter a URL to analyze.")

# Additional information
st.markdown("---")
st.subheader("How it works")
st.markdown("""
1. **Text Extraction**: The system extracts the article content from the provided URL.
2. **Text Preprocessing**: The content is cleaned and normalized by removing special characters, stopwords, and applying lemmatization.
3. **Feature Extraction**: The TF-IDF technique converts text into numerical features.
4. **Classification**: A machine learning model trained on the WELFake dataset classifies the article as fake or real.
""")

# Footer
st.markdown("---")
st.caption("Fake News Detector | Created with Streamlit and Machine Learning")