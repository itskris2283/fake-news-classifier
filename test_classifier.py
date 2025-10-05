import sys
from url_classifier import classify_article

# Sample URLs to test
sample_urls = [
    # Add URLs of known real and fake news articles for testing
    "https://www.bbc.com/news",  # Example of a reputable news source
    "https://www.cnn.com/",      # Example of another reputable news source
    "https://www.npr.org/"       # Example of another reputable news source
]

def test_classifier():
    print("\n===== FAKE NEWS DETECTOR TEST =====\n")
    print("This script will test the classifier on sample URLs.")
    print("You can also provide your own URL as a command line argument.")
    print("Example: python test_classifier.py https://example.com/news-article\n")
    
    # Check if a URL was provided as a command line argument
    if len(sys.argv) > 1:
        url = sys.argv[1]
        print(f"Testing user-provided URL: {url}\n")
        result = classify_article(url)
        display_result(result)
    else:
        # Test the sample URLs
        for url in sample_urls:
            print(f"Testing URL: {url}\n")
            result = classify_article(url)
            display_result(result)
            print("\n" + "-"*50 + "\n")

def display_result(result):
    if result:
        print(f"PREDICTION: {result['prediction_text']}")
        print(f"CONFIDENCE: {result['confidence']:.2f}")
        print("\nCONTENT PREVIEW:")
        print(result['content_preview'])
    else:
        print("Failed to classify the article. Please check the URL and try again.")

if __name__ == "__main__":
    test_classifier()