import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
import warnings
warnings.filterwarnings('ignore')

class AdvancedModelTrainer:
    def __init__(self):
        self.models = {}
        self.ensemble_model = None
        self.best_model = None
        self.best_score = 0
        self.feature_importance = {}
        self.model_scores = {}
        
    def create_advanced_models(self):
        """Create a focused collection of ML models"""
        models = {
            'Logistic_Regression': LogisticRegression(
                random_state=42, max_iter=1000, C=0.5, penalty='l2'
            ),
            
            'Random_Forest': RandomForestClassifier(
                n_estimators=100, random_state=42, max_depth=6,
                min_samples_split=20, min_samples_leaf=10, n_jobs=-1
            ),
            
            'Gradient_Boosting': GradientBoostingClassifier(
                n_estimators=75, random_state=42, learning_rate=0.1,
                max_depth=4, subsample=0.7, max_features='sqrt'
            ),
            
            'Multinomial_NB': MultinomialNB(alpha=1.0)
        }
        
        return models
    
    def feature_selection_pipeline(self, X_train, y_train, method='chi2', k=5000):
        """Advanced feature selection"""
        print(f"Performing feature selection using {method}...")
        
        if method == 'chi2':
            selector = SelectKBest(chi2, k=k)
        elif method == 'mutual_info':
            selector = SelectKBest(mutual_info_classif, k=k)
        else:
            return X_train, None
        
        X_selected = selector.fit_transform(X_train, y_train)
        
        print(f"Selected {X_selected.shape[1]} features from {X_train.shape[1]}")
        return X_selected, selector
    
    def dimensionality_reduction(self, X_train, n_components=1000):
        """Apply dimensionality reduction using Truncated SVD"""
        print(f"Applying dimensionality reduction to {n_components} components...")
        
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        X_reduced = svd.fit_transform(X_train)
        
        explained_variance = svd.explained_variance_ratio_.sum()
        print(f"Explained variance ratio: {explained_variance:.4f}")
        
        return X_reduced, svd
    
    def hyperparameter_tuning(self, model, param_grid, X_train, y_train, cv=3):
        """Perform hyperparameter tuning"""
        print("Performing hyperparameter tuning...")
        
        grid_search = GridSearchCV(
            model, param_grid, cv=cv, scoring='accuracy',
            n_jobs=-1, verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def train_individual_models(self, X_train, X_test, y_train, y_test, 
                              feature_names=None, use_tuning=False):
        """Train individual models with comprehensive evaluation"""
        print("Training individual models...")
        
        models = self.create_advanced_models()
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            try:
                # Hyperparameter tuning for selected models
                if use_tuning and name in ['Random_Forest', 'XGBoost']:
                    model = self._tune_model(model, name, X_train, y_train)
                
                # Train model
                model.fit(X_train, y_train)
                
                # Predictions
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
                
                # Skip cross-validation for speed
                metrics['cv_mean'] = metrics['accuracy']  # Use test accuracy
                metrics['cv_std'] = 0.0
                
                results[name] = {
                    'model': model,
                    'metrics': metrics,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                # Feature importance (if available)
                if hasattr(model, 'feature_importances_'):
                    self.feature_importance[name] = model.feature_importances_
                elif hasattr(model, 'coef_'):
                    self.feature_importance[name] = np.abs(model.coef_[0])
                
                print(f"{name} - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
                
                # Update best model
                if metrics['accuracy'] > self.best_score:
                    self.best_score = metrics['accuracy']
                    self.best_model = model
                    self.best_model_name = name
                
                self.model_scores[name] = metrics['accuracy']
                
            except Exception as e:
                print(f"Error training {name}: {e}")
                continue
        
        self.models = results
        return results
    
    def _tune_model(self, model, model_name, X_train, y_train):
        """Hyperparameter tuning for specific models"""
        if model_name == 'Random_Forest':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        elif model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 6, 9],
                'min_child_weight': [1, 3]
            }
        else:
            return model
        
        return self.hyperparameter_tuning(model, param_grid, X_train, y_train)
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """Calculate comprehensive metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
        
        if y_pred_proba is not None:
            metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
        
        return metrics
    
    def create_ensemble_model(self, X_train, X_test, y_train, y_test):
        """Create an ensemble model using the best performing models"""
        print("\nCreating ensemble model...")
        
        # Select top 3 models based on accuracy
        sorted_models = sorted(self.model_scores.items(), key=lambda x: x[1], reverse=True)
        top_models = sorted_models[:3]
        
        print(f"Selected models for ensemble: {[name for name, score in top_models]}")
        
        # Create ensemble
        estimators = []
        for name, score in top_models:
            model = self.models[name]['model']
            estimators.append((name, model))
        
        # Voting classifier
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft'  # Use probability voting
        )
        
        # Train ensemble
        ensemble.fit(X_train, y_train)
        
        # Evaluate ensemble
        y_pred = ensemble.predict(X_test)
        y_pred_proba = ensemble.predict_proba(X_test)[:, 1]
        
        ensemble_metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        print(f"Ensemble Accuracy: {ensemble_metrics['accuracy']:.4f}")
        print(f"Ensemble F1 Score: {ensemble_metrics['f1']:.4f}")
        
        # Update best model if ensemble is better
        if ensemble_metrics['accuracy'] > self.best_score:
            self.best_score = ensemble_metrics['accuracy']
            self.best_model = ensemble
            self.best_model_name = 'Ensemble'
            self.model_scores['Ensemble'] = ensemble_metrics['accuracy']
        
        self.ensemble_model = ensemble
        return ensemble, ensemble_metrics
    
    def create_stacked_model(self, X_train, X_test, y_train, y_test):
        """Create a stacked ensemble model"""
        print("\nCreating stacked ensemble...")
        
        from sklearn.ensemble import StackingClassifier
        
        # Base models
        base_models = []
        for name, result in list(self.models.items())[:4]:  # Top 4 models
            base_models.append((name, result['model']))
        
        # Meta-learner
        meta_learner = LogisticRegression(random_state=42)
        
        # Stacking classifier
        stacked_model = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_learner,
            cv=3,
            n_jobs=-1
        )
        
        # Train
        stacked_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = stacked_model.predict(X_test)
        y_pred_proba = stacked_model.predict_proba(X_test)[:, 1]
        
        stacked_metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        print(f"Stacked Model Accuracy: {stacked_metrics['accuracy']:.4f}")
        
        # Update best model if stacked is better
        if stacked_metrics['accuracy'] > self.best_score:
            self.best_score = stacked_metrics['accuracy']
            self.best_model = stacked_model
            self.best_model_name = 'Stacked_Ensemble'
            self.model_scores['Stacked_Ensemble'] = stacked_metrics['accuracy']
        
        return stacked_model, stacked_metrics
    
    def analyze_feature_importance(self, feature_names=None, top_n=20):
        """Analyze and visualize feature importance"""
        print("\nAnalyzing feature importance...")
        
        if not self.feature_importance:
            print("No feature importance data available.")
            return
        
        # Create feature importance plot
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        axes = axes.ravel()
        
        plot_count = 0
        for model_name, importance in self.feature_importance.items():
            if plot_count >= 4:
                break
                
            # Get top features
            if feature_names is not None:
                feature_imp = pd.DataFrame({
                    'feature': feature_names[:len(importance)],
                    'importance': importance
                }).sort_values('importance', ascending=False).head(top_n)
            else:
                feature_imp = pd.DataFrame({
                    'feature': [f'Feature_{i}' for i in range(len(importance))],
                    'importance': importance
                }).sort_values('importance', ascending=False).head(top_n)
            
            # Plot
            axes[plot_count].barh(feature_imp['feature'][::-1], feature_imp['importance'][::-1])
            axes[plot_count].set_title(f'Top Features - {model_name}', fontsize=12, fontweight='bold')
            axes[plot_count].set_xlabel('Importance')
            
            plot_count += 1
        
        # Hide unused subplots
        for i in range(plot_count, 4):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig('static/plots/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_model_comparison_plots(self, X_test, y_test):
        """Create comprehensive model comparison visualizations"""
        print("Creating model comparison plots...")
        
        # Prepare data for plotting
        model_names = list(self.model_scores.keys())
        accuracies = list(self.model_scores.values())
        
        # 1. Model accuracy comparison
        plt.figure(figsize=(12, 8))
        bars = plt.bar(model_names, accuracies, color=['#667eea', '#764ba2', '#f093fb', '#f5576c', 
                                                      '#4facfe', '#00f2fe', '#43e97b', '#38f9d7'])
        plt.title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45, ha='right')
        
        # Add accuracy values on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.ylim(0, 1.1)
        plt.tight_layout()
        plt.savefig('static/plots/model_accuracy_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Detailed metrics comparison
        self._create_detailed_metrics_plot(X_test, y_test)
        
        # 3. Confusion matrices for top models
        self._create_confusion_matrices(X_test, y_test)
    
    def _create_detailed_metrics_plot(self, X_test, y_test):
        """Create detailed metrics comparison plot"""
        metrics_data = []
        
        for name, result in self.models.items():
            model = result['model']
            y_pred = model.predict(X_test)
            
            metrics = {
                'Model': name,
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred, average='weighted'),
                'Recall': recall_score(y_test, y_pred, average='weighted'),
                'F1-Score': f1_score(y_test, y_pred, average='weighted')
            }
            metrics_data.append(metrics)
        
        # Add ensemble if available
        if self.ensemble_model:
            y_pred_ensemble = self.ensemble_model.predict(X_test)
            ensemble_metrics = {
                'Model': 'Ensemble',
                'Accuracy': accuracy_score(y_test, y_pred_ensemble),
                'Precision': precision_score(y_test, y_pred_ensemble, average='weighted'),
                'Recall': recall_score(y_test, y_pred_ensemble, average='weighted'),
                'F1-Score': f1_score(y_test, y_pred_ensemble, average='weighted')
            }
            metrics_data.append(ensemble_metrics)
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Create grouped bar plot
        fig, ax = plt.subplots(figsize=(15, 8))
        
        x = np.arange(len(metrics_df))
        width = 0.2
        
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c']
        
        for i, metric in enumerate(metrics_to_plot):
            ax.bar(x + i*width, metrics_df[metric], width, label=metric, color=colors[i], alpha=0.8)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Detailed Model Performance Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(metrics_df['Model'], rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        plt.savefig('static/plots/detailed_metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_confusion_matrices(self, X_test, y_test):
        """Create confusion matrices for top 3 models"""
        top_models = sorted(self.model_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (name, score) in enumerate(top_models):
            model = self.models[name]['model']
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
            axes[i].set_title(f'{name}\nAccuracy: {score:.3f}', fontweight='bold')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('static/plots/confusion_matrices_top3.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_models(self, save_dir='models'):
        """Save all trained models"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # Save best model
        if self.best_model:
            joblib.dump(self.best_model, f'{save_dir}/best_model.pkl')
            print(f"Best model ({self.best_model_name}) saved.")
        
        # Save ensemble if available
        if self.ensemble_model:
            joblib.dump(self.ensemble_model, f'{save_dir}/ensemble_model.pkl')
            print("Ensemble model saved.")
        
        # Save model information
        model_info = {
            'best_model': self.best_model_name,
            'best_score': self.best_score,
            'all_scores': self.model_scores,
            'model_count': len(self.models)
        }
        
        import json
        with open(f'{save_dir}/advanced_model_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"Model information saved to {save_dir}/advanced_model_info.json")
    
    def train_advanced_pipeline(self, X_train, X_test, y_train, y_test, 
                               feature_names=None, use_ensemble=False, use_tuning=False):
        """Complete training pipeline - simplified for speed"""
        print("Starting focused model training pipeline...")
        
        # Train individual models
        results = self.train_individual_models(X_train, X_test, y_train, y_test, 
                                             feature_names, use_tuning)
        
        # Create simple ensemble if requested
        if use_ensemble and len(results) >= 2:
            try:
                ensemble_model, ensemble_metrics = self.create_ensemble_model(X_train, X_test, y_train, y_test)
            except Exception as e:
                print(f"Ensemble creation failed: {e}")
        
        # Create comparison plots
        self.create_model_comparison_plots(X_test, y_test)
        
        # Save models
        self.save_models()
        
        print(f"\nTraining complete!")
        print(f"Best model: {self.best_model_name}")
        print(f"Best accuracy: {self.best_score:.4f}")
        
        return self.best_model, self.best_model_name, self.best_score