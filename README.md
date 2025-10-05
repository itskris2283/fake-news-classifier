# Fake News Detector

This project provides a machine learning model that can classify news articles as fake or real based on their content. It includes functionality to analyze articles directly from URLs.

## Dataset

The model is trained on the WELFake dataset, which contains:
- 72,134 news articles
- 35,028 fake news articles (48.6%)
- 37,106 real news articles (51.4%)

## Features

- Analyze the dataset to understand fake vs. real news distribution
- Train a machine learning model to classify news articles
- Classify news articles from URLs as fake or real
- Provide confidence scores for classifications

## Installation

1. Clone this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Analyze the Dataset

To view statistics and information about the dataset:

```bash
python analyze_dataset.py
```

This will generate a class distribution plot saved as `class_distribution.png`.

### 2. Train the Model

To train the fake news classification model:

```bash
python train_model.py
```

This will:
- Preprocess the text data
- Train a logistic regression model
- Evaluate the model's performance
- Save the trained model as `fake_news_model.pkl`
- Save the TF-IDF vectorizer as `tfidf_vectorizer.pkl`
- Generate a confusion matrix visualization saved as `confusion_matrix.png`

### 3. Classify News from URLs

To classify a news article from a URL:

```bash
python url_classifier.py https://example.com/news-article
```

Replace `https://example.com/news-article` with the URL of the news article you want to classify.

The output will show:
- The prediction (FAKE or REAL)
- The confidence score
- A preview of the article content

### 4. Use the Streamlit Web Application

For a user-friendly interface, you can run the Streamlit app:

```bash
streamlit run app.py
```

This will launch a web application where you can:
- Enter a URL in the text input field
- Click "Check Credibility" to analyze the article
- View the prediction results with confidence scores
- See a preview of the article content

## How It Works

1. **Text Preprocessing**: The system cleans and normalizes text by removing special characters, stopwords, and applying lemmatization.

2. **Feature Extraction**: The TF-IDF (Term Frequency-Inverse Document Frequency) technique is used to convert text into numerical features.

3. **Classification Model**: A logistic regression model is trained on the preprocessed data to distinguish between fake and real news.

4. **URL Processing**: For URL classification, the system:
   - Scrapes the article content from the provided URL
   - Applies the same preprocessing steps used during training
   - Uses the trained model to classify the article
   - Returns the prediction with a confidence score

## Limitations

- The URL content extraction is a simplified approach and may not work perfectly for all news websites
- The model's accuracy depends on the quality and diversity of the training data
- The system may not perform well on articles that are significantly different from the training data

## Future Improvements

- Implement more sophisticated web scraping for better content extraction
- Try different machine learning models (e.g., BERT, RoBERTa) for potentially better accuracy
- Add support for non-English news articles
- Enhance the Streamlit web interface with additional features:
  - User history tracking
  - Batch URL processing
  - Explanation of why an article was classified as fake or real
  - Integration with social media platforms