import pickle
import re
import nltk
import requests
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import argparse

# Ensure NLTK resources are available
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading required NLTK resources...")
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt', quiet=True)

# Text preprocessing function (same as in training)
def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters, numbers, and punctuation
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    
    # Tokenize (using a simpler approach to avoid punkt_tab dependency)
    tokens = text.split()
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return ' '.join(tokens)

# Function to extract article content from URL
def extract_article_from_url(url):
    try:
        # Send a request to the URL with a more realistic user agent
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Cache-Control': 'max-age=0'
        }
        response = requests.get(url, headers=headers, timeout=15)  # Increased timeout
        response.raise_for_status()  # Raise an exception for HTTP errors
        
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove script, style, and other non-content elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'meta', 'link']):
            element.decompose()
        
        # Extract the title
        title = soup.title.string if soup.title else ""
        title = title.strip() if title else ""
        
        # Extract the main content using a more comprehensive approach
        article_content = ""
        
        # 1. Look for article tags
        article_tag = soup.find('article')
        if article_tag:
            paragraphs = article_tag.find_all('p')
            article_content = ' '.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
        
        # 2. Look for main content div with common content class names
        if not article_content or len(article_content.split()) < 20:  # If content is too short
            content_divs = soup.find_all(['div', 'section'], class_=re.compile(r'(content|article|story|text|body|main|post)', re.I))
            if content_divs:
                for div in content_divs:
                    paragraphs = div.find_all('p')
                    if paragraphs and len(paragraphs) >= 3:  # At least 3 paragraphs to be considered an article
                        content = ' '.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
                        if len(content.split()) > len(article_content.split()):
                            article_content = content
        
        # 3. Look for main tag
        if not article_content or len(article_content.split()) < 20:
            main_tag = soup.find('main')
            if main_tag:
                paragraphs = main_tag.find_all('p')
                if paragraphs:
                    article_content = ' '.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
        
        # 4. If still no content, get all paragraphs from the body
        if not article_content or len(article_content.split()) < 20:
            body = soup.find('body')
            if body:
                paragraphs = body.find_all('p')
                article_content = ' '.join([p.get_text().strip() for p in paragraphs if p.get_text().strip() and len(p.get_text().strip()) > 20])
        
        # 5. Last resort: get all text from the body
        if not article_content:
            body = soup.find('body')
            if body:
                article_content = body.get_text(separator=' ', strip=True)
        
        # Clean up the content (remove extra whitespace, etc.)
        article_content = re.sub(r'\s+', ' ', article_content).strip()
        
        # Combine title and content
        full_content = f"{title} {article_content}"
        
        # Ensure we have some content
        if len(full_content.strip()) < 50:
            print(f"Warning: Extracted content is too short from {url}")
            return None
        
        return full_content.strip()
    
    except Exception as e:
        print(f"Error extracting content from URL: {e}")
        return None

# Function to classify the article
def classify_article(url):
    # Load the model and vectorizer
    try:
        with open('fake_news_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
    except FileNotFoundError:
        print("Error: Model files not found. Please run train_model.py first.")
        return None
    
    # Extract article content from URL
    article_content = extract_article_from_url(url)
    
    if not article_content:
        return None
    
    # Preprocess the content
    processed_content = preprocess_text(article_content)
    
    # Vectorize the content
    content_vector = vectorizer.transform([processed_content])
    
    # Make prediction
    prediction = model.predict(content_vector)[0]
    probability = model.predict_proba(content_vector)[0]
    
    # Get the correct confidence score based on the prediction
    # For class 0 (FAKE), use probability[0]; for class 1 (REAL), use probability[1]
    confidence = round(probability[1] * 100, 2) if prediction == 1 else round(probability[0] * 100, 2)
    
    return {
        'prediction': int(prediction),
        'prediction_text': 'REAL' if prediction == 1 else 'FAKE',
        'confidence': confidence,
        'url': url,
        'content_preview': article_content[:200] + '...' if len(article_content) > 200 else article_content
    }

# Main function
def main():
    parser = argparse.ArgumentParser(description='Classify news articles as fake or real from URLs')
    parser.add_argument('url', help='URL of the news article to classify')
    args = parser.parse_args()
    
    result = classify_article(args.url)
    
    if result:
        print("\n===== FAKE NEWS DETECTION RESULT =====\n")
        print(f"URL: {result['url']}")
        print(f"PREDICTION: {result['prediction_text']}")
        print(f"CONFIDENCE: {result['confidence']:.2f}")
        print("\nCONTENT PREVIEW:")
        print(result['content_preview'])
        print("\n=======================================")
    else:
        print("Failed to classify the article. Please check the URL and try again.")

# If the script is run directly
if __name__ == "__main__":
    main()