import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
import warnings
warnings.filterwarnings('ignore')

class AdvancedPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Download required NLTK data
        self._download_nltk_data()
    
    def _download_nltk_data(self):
        """Download required NLTK data"""
        nltk_downloads = ['stopwords', 'wordnet', 'omw-1.4']
        
        for item in nltk_downloads:
            try:
                print(f"Downloading {item}...")
                nltk.download(item, quiet=True)
            except Exception as e:
                print(f"Warning: Could not download {item}: {e}")
                continue
    
    def extract_basic_features(self, text):
        """Extract basic features from text"""
        if pd.isna(text) or not text.strip():
            return {}
        
        features = {}
        
        # Basic text statistics
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(text.split('.'))
        features['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
        
        # Punctuation and formatting features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['caps_ratio'] = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        
        return features
    
    def simple_text_cleaning(self, text):
        """Simple and fast text cleaning with overfitting prevention"""
        if pd.isna(text):
            return ""
        
        # Convert to string
        text = str(text)
        
        # Remove potentially overfitting patterns BEFORE lowercase conversion
        text = re.sub(r'WASHINGTON\s*\([^)]*\)\s*-\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\([^)]*Reuters[^)]*\)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\([^)]*AP[^)]*\)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\([^)]*CNN[^)]*\)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\([^)]*BBC[^)]*\)', '', text, flags=re.IGNORECASE)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def create_basic_features(self, df):
        """Create basic feature set for the dataset"""
        print("Extracting basic linguistic features...")
        
        # Extract basic features
        basic_features = df['text'].apply(self.extract_basic_features)
        feature_df = pd.DataFrame(basic_features.tolist())
        
        # Combine with original data
        result_df = pd.concat([df.reset_index(drop=True), 
                              feature_df.reset_index(drop=True)], axis=1)
        
        # Fill NaN values for numeric columns
        for col in result_df.select_dtypes(include=['float64', 'int64', 'float32', 'int32']).columns:
            result_df[col] = result_df[col].fillna(0)
        
        return result_df
    
    def preprocess_text_simple(self, text):
        """Simple text preprocessing pipeline"""
        # Clean the text
        cleaned_text = self.simple_text_cleaning(text)
        
        if not cleaned_text.strip():
            return ""
        
        # Simple tokenization without NLTK
        tokens = cleaned_text.split()
        tokens = [token for token in tokens if len(token) > 2 and token.lower() not in self.stop_words]
        
        return ' '.join(tokens)
    
    def create_simple_vectorizers(self, texts):
        """Create simple text vectorizations"""
        vectorizers = {}
        
        # Simple TF-IDF
        vectorizers['tfidf_simple'] = TfidfVectorizer(
            max_features=3000, stop_words='english', lowercase=True,
            ngram_range=(1, 2), min_df=2, max_df=0.95
        )
        
        # Fit and transform texts
        vectorized_features = {}
        for name, vectorizer in vectorizers.items():
            print(f"Creating {name} features...")
            try:
                vectorized_features[name] = vectorizer.fit_transform(texts)
                vectorizers[name + '_fitted'] = vectorizer
            except Exception as e:
                print(f"Error with {name}: {e}")
        
        return vectorized_features, vectorizers
    
    def process_dataset(self, df):
        """Simple and fast preprocessing pipeline"""
        print("Starting simple preprocessing...")
        
        # Create basic features only
        enhanced_df = self.create_basic_features(df)
        
        # Simple text preprocessing
        print("Applying simple text cleaning...")
        enhanced_df['processed_text'] = enhanced_df['text'].apply(self.preprocess_text_simple)
        
        # Remove samples with empty processed text
        enhanced_df = enhanced_df[enhanced_df['processed_text'].str.len() > 10]
        
        print(f"Preprocessing complete. Dataset shape: {enhanced_df.shape}")
        return enhanced_df