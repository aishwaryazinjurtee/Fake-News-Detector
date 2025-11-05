import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import learning_curve, validation_curve
import joblib
import json
from train_model import FakeNewsDetector
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    def __init__(self):
        self.detector = None
        self.model = None
        self.X_test = None
        self.y_test = None
        
    def load_model_and_data(self):
        """Load the trained model and test data"""
        try:
            # Load the detector
            self.detector = FakeNewsDetector()
            
            # Load model info
            with open('models/model_info.json', 'r') as f:
                model_info = json.load(f)
            
            print(f"Loading model: {model_info['best_model']}")
            
            # Load the saved model
            self.model = joblib.load('models/best_model.pkl')
            
            print("Model loaded successfully!")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def generate_detailed_evaluation(self, X_test, y_test):
        """Generate comprehensive model evaluation"""
        print("Generating detailed evaluation report...")
        
        # Make predictions
        if hasattr(self.model, 'predict'):
            y_pred = self.model.predict(X_test)
        else:
            # If it's our custom model
            predictions = []
            for text in X_test:
                result, error = self.detector.predict(text)
                if result:
                    pred = 1 if result['prediction'] == 'Real' else 0
                else:
                    pred = 0
                predictions.append(pred)
            y_pred = np.array(predictions)
        
        # Classification report
        print("\n" + "="*50)
        print("CLASSIFICATION REPORT")
        print("="*50)
        print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(15, 12))
        
        # 1. Enhanced Confusion Matrix
        plt.subplot(2, 3, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
        plt.title('Confusion Matrix', fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # 2. Normalized Confusion Matrix
        plt.subplot(2, 3, 2)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
        plt.title('Normalized Confusion Matrix', fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # 3. ROC Curve (if probabilities available)
        plt.subplot(2, 3, 3)
        try:
            if hasattr(self.model, 'predict_proba'):
                y_pred_proba = self.model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                roc_auc = auc(fpr, tpr)
                
                plt.plot(fpr, tpr, color='darkorange', lw=2, 
                        label=f'ROC curve (AUC = {roc_auc:.2f})')
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('ROC Curve', fontweight='bold')
                plt.legend(loc="lower right")
            else:
                plt.text(0.5, 0.5, 'ROC Curve\nNot Available', 
                        ha='center', va='center', fontsize=12)
                plt.xlim([0, 1])
                plt.ylim([0, 1])
        except Exception as e:
            plt.text(0.5, 0.5, f'ROC Curve\nError: {str(e)[:30]}...', 
                    ha='center', va='center', fontsize=10)
        
        # 4. Prediction Distribution
        plt.subplot(2, 3, 4)
        fake_correct = np.sum((y_test == 0) & (y_pred == 0))
        fake_incorrect = np.sum((y_test == 0) & (y_pred == 1))
        real_correct = np.sum((y_test == 1) & (y_pred == 1))
        real_incorrect = np.sum((y_test == 1) & (y_pred == 0))
        
        categories = ['Fake\nCorrect', 'Fake\nIncorrect', 'Real\nCorrect', 'Real\nIncorrect']
        values = [fake_correct, fake_incorrect, real_correct, real_incorrect]
        colors = ['#ff6b6b', '#ffcccb', '#4ecdc4', '#90caa7']
        
        bars = plt.bar(categories, values, color=colors, alpha=0.8)
        plt.title('Prediction Breakdown', fontweight='bold')
        plt.ylabel('Count')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    str(value), ha='center', va='bottom', fontweight='bold')
        
        # 5. Performance Metrics
        plt.subplot(2, 3, 5)
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        scores = [accuracy, precision, recall, f1]
        
        bars = plt.bar(metrics, scores, color=['#667eea', '#764ba2', '#f093fb', '#f5576c'], alpha=0.8)
        plt.title('Performance Metrics', fontweight='bold')
        plt.ylabel('Score')
        plt.ylim(0, 1)
        
        # Add value labels
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 6. Error Analysis
        plt.subplot(2, 3, 6)
        
        # Calculate error types
        false_positives = np.sum((y_test == 0) & (y_pred == 1))  # Fake predicted as Real
        false_negatives = np.sum((y_test == 1) & (y_pred == 0))  # Real predicted as Fake
        true_positives = np.sum((y_test == 1) & (y_pred == 1))
        true_negatives = np.sum((y_test == 0) & (y_pred == 0))
        
        error_types = ['True\nNegatives', 'False\nPositives', 'False\nNegatives', 'True\nPositives']
        error_counts = [true_negatives, false_positives, false_negatives, true_positives]
        error_colors = ['#2ecc71', '#e74c3c', '#f39c12', '#3498db']
        
        plt.pie(error_counts, labels=error_types, colors=error_colors, autopct='%1.1f%%',
               startangle=90)
        plt.title('Error Analysis', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('static/plots/detailed_evaluation.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Generate numerical summary
        self._generate_evaluation_summary(y_test, y_pred, accuracy, precision, recall, f1)
        
        print("Detailed evaluation saved to static/plots/detailed_evaluation.png")
    
    def _generate_evaluation_summary(self, y_test, y_pred, accuracy, precision, recall, f1):
        """Generate text summary of evaluation"""
        
        summary = []
        summary.append("# Model Evaluation Summary\n")
        
        # Overall Performance
        summary.append("## Overall Performance")
        summary.append(f"- **Accuracy**: {accuracy:.4f} ({accuracy*100:.2f}%)")
        summary.append(f"- **Precision**: {precision:.4f}")
        summary.append(f"- **Recall**: {recall:.4f}")
        summary.append(f"- **F1-Score**: {f1:.4f}")
        
        # Confusion Matrix Analysis
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        summary.append("\n## Confusion Matrix Analysis")
        summary.append(f"- **True Negatives (Correct Fake)**: {tn}")
        summary.append(f"- **False Positives (Fake as Real)**: {fp}")
        summary.append(f"- **False Negatives (Real as Fake)**: {fn}")
        summary.append(f"- **True Positives (Correct Real)**: {tp}")
        
        # Error Analysis
        total_errors = fp + fn
        total_samples = len(y_test)
        error_rate = total_errors / total_samples
        
        summary.append("\n## Error Analysis")
        summary.append(f"- **Total Errors**: {total_errors} out of {total_samples} samples")
        summary.append(f"- **Error Rate**: {error_rate:.4f} ({error_rate*100:.2f}%)")
        summary.append(f"- **Type I Errors (False Positives)**: {fp} ({fp/total_samples*100:.2f}%)")
        summary.append(f"- **Type II Errors (False Negatives)**: {fn} ({fn/total_samples*100:.2f}%)")
        
        # Class-specific Performance
        summary.append("\n## Class-specific Performance")
        
        # Fake News (Class 0)
        fake_precision = tn / (tn + fn) if (tn + fn) > 0 else 0
        fake_recall = tn / (tn + fp) if (tn + fp) > 0 else 0
        fake_f1 = 2 * (fake_precision * fake_recall) / (fake_precision + fake_recall) if (fake_precision + fake_recall) > 0 else 0
        
        summary.append(f"### Fake News Detection:")
        summary.append(f"- **Precision**: {fake_precision:.4f}")
        summary.append(f"- **Recall**: {fake_recall:.4f}")
        summary.append(f"- **F1-Score**: {fake_f1:.4f}")
        
        # Real News (Class 1)
        real_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        real_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        real_f1 = 2 * (real_precision * real_recall) / (real_precision + real_recall) if (real_precision + real_recall) > 0 else 0
        
        summary.append(f"### Real News Detection:")
        summary.append(f"- **Precision**: {real_precision:.4f}")
        summary.append(f"- **Recall**: {real_recall:.4f}")
        summary.append(f"- **F1-Score**: {real_f1:.4f}")
        
        # Model Interpretation
        summary.append("\n## Model Interpretation")
        if accuracy > 0.9:
            summary.append("- **Excellent Performance**: The model shows outstanding accuracy.")
        elif accuracy > 0.8:
            summary.append("- **Good Performance**: The model demonstrates reliable accuracy.")
        elif accuracy > 0.7:
            summary.append("- **Moderate Performance**: The model shows acceptable accuracy.")
        else:
            summary.append("- **Needs Improvement**: The model accuracy could be enhanced.")
        
        if fp > fn:
            summary.append("- **Bias Analysis**: The model tends to classify fake news as real (false positives).")
        elif fn > fp:
            summary.append("- **Bias Analysis**: The model tends to classify real news as fake (false negatives).")
        else:
            summary.append("- **Bias Analysis**: The model shows balanced error distribution.")
        
        # Save summary
        with open('static/evaluation_summary.md', 'w') as f:
            f.write('\n'.join(summary))
        
        print("Evaluation summary saved to static/evaluation_summary.md")
    
    def test_sample_predictions(self, sample_texts=None):
        """Test the model with sample predictions"""
        if sample_texts is None:
            sample_texts = [
                "Scientists discover breakthrough cure for cancer in major medical advancement",
                "SHOCKING: This one weird trick doctors don't want you to know will cure everything!",
                "The Federal Reserve announced a new monetary policy to address inflation concerns",
                "BREAKING: Celebrities are leaving the country because of new shocking government policy",
                "Local community center opens new educational program for students",
                "You won't believe what happened next! Click here for amazing results!"
            ]
        
        print("\n" + "="*60)
        print("SAMPLE PREDICTION TESTS")
        print("="*60)
        
        for i, text in enumerate(sample_texts, 1):
            result, error = self.detector.predict(text)
            
            if result:
                print(f"\n{i}. Text: {text[:80]}{'...' if len(text) > 80 else ''}")
                print(f"   Prediction: {result['prediction']}")
                print(f"   Confidence: {result['confidence']:.1f}%")
                print(f"   Fake Prob: {result['fake_probability']:.1f}% | Real Prob: {result['real_probability']:.1f}%")
            else:
                print(f"\n{i}. Error: {error}")

def main():
    """Run comprehensive model evaluation"""
    print("Starting Comprehensive Model Evaluation...")
    
    evaluator = ModelEvaluator()
    
    # Load model
    if not evaluator.load_model_and_data():
        print("Failed to load model. Please run training first.")
        return
    
    # Test sample predictions
    evaluator.test_sample_predictions()
    
    print("\nEvaluation completed! Check static/plots/ for visualizations.")

if __name__ == "__main__":
    main()