import pandas as pd
import numpy as np
import nltk
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from scipy import sparse
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from data_preprocessing import AdvancedPreprocessor
from data_analysis import DataAnalyzer
from advanced_model_trainer import AdvancedModelTrainer
warnings.filterwarnings('ignore')

class FakeNewsDetector:
    def __init__(self):
        self.preprocessor = AdvancedPreprocessor()
        self.analyzer = DataAnalyzer()
        self.trainer = AdvancedModelTrainer()
        self.vectorizer = None
        self.best_model = None
        self.best_model_name = None
        self.model_accuracies = {}
        self.X_test_vec = None
        
    def download_nltk_data(self):
        """Download required NLTK data"""
        self.preprocessor._download_nltk_data()
    
    def load_and_prepare_data(self):
        """Load and combine all datasets"""
        print("Loading datasets...")
        datasets = []
        
        # Load LIAR dataset
        liar_file = 'dataset/liar_dataset/train.tsv'
        if os.path.exists(liar_file):
            try:
                liar_df = pd.read_csv(liar_file, sep='\t', header=None, 
                                     names=['label', 'statement', 'subject', 'speaker', 'speaker_job', 'state', 'party', 
                                           'barely_true_counts', 'false_counts', 'half_true_counts', 'mostly_true_counts', 
                                           'pants_fire_counts', 'context'])
                
                # Map LIAR labels to binary
                real_labels = ['true', 'mostly-true', 'half-true']
                fake_labels = ['false', 'barely-true', 'pants-fire']
                
                liar_df = liar_df[liar_df['label'].isin(real_labels + fake_labels)].copy()
                liar_df['binary_label'] = liar_df['label'].apply(lambda x: 1 if x in real_labels else 0)
                liar_df = liar_df[['statement', 'binary_label']].rename(columns={'statement': 'text', 'binary_label': 'label'})
                
                datasets.append(liar_df)
                print(f"LIAR dataset loaded: {len(liar_df)} samples")
            except Exception as e:
                print(f"Error loading LIAR dataset: {e}")
        
        # Load other datasets
        dataset_files = [
            ('dataset/archive/fake.csv', 0),
            ('dataset/archive/true.csv', 1),
            ('dataset/bhavik/fake.csv', 0),
            ('dataset/bhavik/true.csv', 1)
        ]
        
        for file_path, label in dataset_files:
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path)
                    if 'text' in df.columns:
                        df = df[['text']].copy()
                        df['label'] = label
                        datasets.append(df)
                        print(f"Loaded {file_path}: {len(df)} samples")
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        # Combine all datasets
        if datasets:
            combined_df = pd.concat(datasets, ignore_index=True)
            print(f"Total combined dataset: {len(combined_df)} samples")
            return combined_df
        else:
            print("No datasets loaded successfully!")
            return None
    
    def preprocess_text(self, text):
        """Clean and preprocess text data using simple preprocessor"""
        return self.preprocessor.simple_text_cleaning(text)
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """Train models using simplified training pipeline"""
        print("Starting simplified model training...")
        
        # Use simple TF-IDF vectorization with overfitting prevention
        print("Creating TF-IDF vectorization...")
        self.vectorizer = TfidfVectorizer(
            max_features=2000, stop_words='english', 
            ngram_range=(1, 1), min_df=10, max_df=0.8,
            strip_accents='ascii', lowercase=True
        )
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        # Store vectorized test data for visualizations
        self.X_test_vec = X_test_vec
        
        # Simplified model training
        best_model, best_model_name, best_score = self.trainer.train_advanced_pipeline(
            X_train_vec, X_test_vec, y_train, y_test,
            feature_names=None,
            use_ensemble=False,  # Disable for speed
            use_tuning=False     # Disable for speed
        )
        
        # Update legacy attributes for compatibility
        self.best_model = best_model
        self.best_model_name = best_model_name
        self.model_accuracies = self.trainer.model_scores
        
        print(f"\nSimplified training complete!")
        print(f"Best model: {best_model_name}")
        print(f"Best accuracy: {best_score:.4f}")
    
    def generate_visualizations(self, data, X_test, y_test):
        """Generate and save visualizations"""
        print("Generating visualizations...")
        
        # Create plots directory
        os.makedirs('static/plots', exist_ok=True)
        
        # 1. Data distribution
        plt.figure(figsize=(8, 6))
        data['label'].value_counts().plot(kind='bar')
        plt.title('Distribution of Real vs Fake News')
        plt.xlabel('Label (0=Fake, 1=Real)')
        plt.ylabel('Count')
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig('static/plots/data_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Model comparison
        if self.model_accuracies:
            plt.figure(figsize=(10, 6))
            models = list(self.model_accuracies.keys())
            scores = list(self.model_accuracies.values())
            
            bars = plt.bar(models, scores)
            plt.title('Model Performance Comparison')
            plt.xlabel('Models')
            plt.ylabel('Accuracy')
            plt.xticks(rotation=45)
            
            # Add value labels on bars
            for bar, score in zip(bars, scores):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{score:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig('static/plots/model_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Confusion matrix for best model
        if self.best_model and hasattr(self, 'X_test_vec'):
            y_pred = self.best_model.predict(self.X_test_vec)
            cm = confusion_matrix(y_test, y_pred)
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
            plt.title(f'Confusion Matrix - {self.best_model_name}')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            plt.savefig('static/plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print("Visualizations saved to static/plots/")
    
    def save_model(self, filename='best_model.pkl'):
        """Save the best trained model and vectorizer"""
        if self.best_model:
            # Save the model
            joblib.dump(self.best_model, filename)
            # Save the vectorizer
            vectorizer_filename = filename.replace('.pkl', '_vectorizer.pkl')
            if self.vectorizer:
                joblib.dump(self.vectorizer, vectorizer_filename)
                print(f"Best model and vectorizer saved as {filename} and {vectorizer_filename}")
            else:
                print(f"Best model saved as {filename} (no vectorizer to save)")
        else:
            print("No model to save!")
    
    def load_model(self, filename='best_model.pkl'):
        """Load a saved model and vectorizer"""
        try:
            # Load the model
            self.best_model = joblib.load(filename)
            # Load the vectorizer
            vectorizer_filename = filename.replace('.pkl', '_vectorizer.pkl')
            if os.path.exists(vectorizer_filename):
                self.vectorizer = joblib.load(vectorizer_filename)
                print(f"Model and vectorizer loaded from {filename} and {vectorizer_filename}")
            else:
                print(f"Model loaded from {filename} but no vectorizer found")
                return False
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict(self, text):
        """Predict if a news article is fake or real"""
        if not self.best_model or not self.vectorizer:
            return None, "No model loaded"
        
        try:
            # Preprocess the text
            processed_text = self.preprocess_text(text)
            
            # Vectorize the text
            vectorized_text = self.vectorizer.transform([processed_text])
            
            # Make prediction
            prediction = self.best_model.predict(vectorized_text)
            
            # Convert prediction to scalar value
            pred_value = np.asarray(prediction).flatten()[0]
            pred_int = int(pred_value) if pred_value in [0, 1] else (1 if float(pred_value) > 0.5 else 0)
            
            # Get probability scores
            fake_prob = 50.0
            real_prob = 50.0
            
            try:
                if hasattr(self.best_model, 'predict_proba'):
                    probability = self.best_model.predict_proba(vectorized_text)
                    prob_values = np.asarray(probability).flatten()
                    if len(prob_values) >= 2:
                        fake_prob = float(prob_values[0]) * 100
                        real_prob = float(prob_values[1]) * 100
            except:
                # Use confidence based on prediction
                if pred_int == 1:
                    real_prob = 85.0
                    fake_prob = 15.0
                else:
                    fake_prob = 85.0
                    real_prob = 15.0
            
            result = {
                'prediction': 'Real' if pred_int == 1 else 'Fake',
                'confidence': max(fake_prob, real_prob),
                'fake_probability': fake_prob,
                'real_probability': real_prob
            }
            
            return result, None
        except Exception as e:
            return None, f"Prediction error: {str(e)}"

def main():
    """Simplified main training pipeline"""
    print("Starting Simplified Fake News Detector Training Pipeline...")
    print("=" * 60)
    
    # Initialize detector
    detector = FakeNewsDetector()
    
    # Download NLTK data
    detector.download_nltk_data()
    
    # Load and prepare data
    print("\n[1/5] Loading and preparing datasets...")
    data = detector.load_and_prepare_data()
    
    if data is None or len(data) == 0:
        print("Error: No data loaded. Please check your dataset files.")
        return
    
    print(f"Dataset loaded successfully: {data.shape}")
    
    # Perform data analysis
    print("\n[2/5] Performing basic data analysis...")
    analyzed_data = detector.analyzer.analyze_dataset(data)
    
    # Simple preprocessing
    print("\n[3/5] Simple preprocessing...")
    enhanced_data = detector.preprocessor.process_dataset(analyzed_data)
    
    # Prepare features and labels
    print("\n[4/5] Preparing features for model training...")
    
    # Clean and filter data
    enhanced_data = enhanced_data.dropna(subset=['text'])
    enhanced_data = enhanced_data[enhanced_data['text'].str.strip() != '']
    
    print(f"Training samples: {len(enhanced_data)}")
    print("Label distribution:")
    print(enhanced_data['label'].value_counts())
    
    # Split data
    X = enhanced_data['text']
    y = enhanced_data['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Testing set: {len(X_test)} samples")
    
    # Simplified model training
    print("\n[5/5] Training ML models...")
    detector.train_models(X_train, X_test, y_train, y_test)
    
    # Generate basic visualizations
    detector.generate_visualizations(enhanced_data, X_test, y_test)
    
    # Save models and results
    detector.save_model('models/best_model.pkl')
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Print final summary
    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETED SUCCESSFULLY! 🎉")
    print("=" * 60)
    print(f"✅ Best Model: {detector.best_model_name}")
    print(f"✅ Best Accuracy: {max(detector.model_accuracies.values()):.4f}")
    print(f"✅ Total Models Trained: {len(detector.model_accuracies)}")
    print(f"✅ Visualizations: Generated in static/plots/")
    print("=" * 60)
    print()
    print("📊 MODEL PERFORMANCE SUMMARY:")
    for i, (model, score) in enumerate(sorted(detector.model_accuracies.items(), 
                                             key=lambda x: x[1], reverse=True), 1):
        print(f"{i}. {model}: {score:.4f}")
    print()
    print("🚀 Ready to run the application with: run_app.bat")
    print("=" * 60)

if __name__ == "__main__":
    main()