import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from wordcloud import WordCloud
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

class DataAnalyzer:
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        self.colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe']
        
    def basic_statistics(self, df):
        """Generate basic statistics about the dataset"""
        print("=== DATASET STATISTICS ===")
        print(f"Total samples: {len(df)}")
        print(f"Features: {df.shape[1]}")
        print(f"\nLabel distribution:")
        print(df['label'].value_counts())
        print(f"\nLabel percentages:")
        print(df['label'].value_counts(normalize=True) * 100)
        
        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"\nMissing values:")
            print(missing[missing > 0])
        else:
            print("\nNo missing values found.")
        
        return df['label'].value_counts()
    
    def text_length_analysis(self, df):
        """Analyze text length distributions"""
        print("\n=== TEXT LENGTH ANALYSIS ===")
        
        df['text_length'] = df['text'].str.len()
        df['word_count'] = df['text'].str.split().str.len()
        
        # Statistics by label
        for label in df['label'].unique():
            subset = df[df['label'] == label]
            label_name = 'Real' if label == 1 else 'Fake'
            print(f"\n{label_name} News:")
            print(f"  Avg text length: {subset['text_length'].mean():.0f} characters")
            print(f"  Avg word count: {subset['word_count'].mean():.0f} words")
            print(f"  Max text length: {subset['text_length'].max():.0f} characters")
            print(f"  Min text length: {subset['text_length'].min():.0f} characters")
    
    def create_comprehensive_plots(self, df):
        """Create comprehensive visualizations"""
        print("\n=== GENERATING VISUALIZATIONS ===")
        
        # Create plots directory
        import os
        os.makedirs('static/plots', exist_ok=True)
        
        # 1. Enhanced distribution plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Label distribution
        label_counts = df['label'].value_counts()
        labels = ['Fake News', 'Real News']
        colors = ['#ff6b6b', '#4ecdc4']
        
        wedges, texts, autotexts = axes[0,0].pie(label_counts.values, labels=labels, 
                                                colors=colors, autopct='%1.1f%%',
                                                startangle=90, explode=(0.05, 0))
        axes[0,0].set_title('Distribution of News Labels', fontsize=14, fontweight='bold')
        
        # Text length distribution
        fake_lengths = df[df['label'] == 0]['text'].str.len()
        real_lengths = df[df['label'] == 1]['text'].str.len()
        
        axes[0,1].hist(fake_lengths, bins=50, alpha=0.7, label='Fake', color='#ff6b6b', density=True)
        axes[0,1].hist(real_lengths, bins=50, alpha=0.7, label='Real', color='#4ecdc4', density=True)
        axes[0,1].set_xlabel('Text Length (characters)')
        axes[0,1].set_ylabel('Density')
        axes[0,1].set_title('Text Length Distribution', fontweight='bold')
        axes[0,1].legend()
        
        # Word count distribution
        fake_words = df[df['label'] == 0]['text'].str.split().str.len()
        real_words = df[df['label'] == 1]['text'].str.split().str.len()
        
        axes[1,0].hist(fake_words, bins=50, alpha=0.7, label='Fake', color='#ff6b6b', density=True)
        axes[1,0].hist(real_words, bins=50, alpha=0.7, label='Real', color='#4ecdc4', density=True)
        axes[1,0].set_xlabel('Word Count')
        axes[1,0].set_ylabel('Density')
        axes[1,0].set_title('Word Count Distribution', fontweight='bold')
        axes[1,0].legend()
        
        # Box plot comparison
        data_for_box = [fake_lengths, real_lengths]
        axes[1,1].boxplot(data_for_box, labels=['Fake', 'Real'], patch_artist=True,
                         boxprops=dict(facecolor='lightblue', alpha=0.7))
        axes[1,1].set_ylabel('Text Length (characters)')
        axes[1,1].set_title('Text Length Comparison', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('static/plots/comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Advanced feature analysis (if available)
        if 'char_count' in df.columns:
            self._plot_advanced_features(df)
        
        # 3. Word frequency analysis
        self._create_word_frequency_plots(df)
        
        # 4. Statistical comparison
        self._create_statistical_comparison(df)
        
        print("All visualizations saved to static/plots/")
    
    def _plot_advanced_features(self, df):
        """Plot advanced linguistic features"""
        feature_columns = [
            'char_count', 'word_count', 'sentence_count', 'avg_word_length',
            'flesch_reading_ease', 'exclamation_count', 'caps_ratio', 'suspicious_patterns'
        ]
        
        available_features = [col for col in feature_columns if col in df.columns]
        
        if len(available_features) >= 4:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            axes = axes.ravel()
            
            for i, feature in enumerate(available_features[:4]):
                fake_data = df[df['label'] == 0][feature]
                real_data = df[df['label'] == 1][feature]
                
                axes[i].hist(fake_data, bins=30, alpha=0.7, label='Fake', color='#ff6b6b', density=True)
                axes[i].hist(real_data, bins=30, alpha=0.7, label='Real', color='#4ecdc4', density=True)
                axes[i].set_xlabel(feature.replace('_', ' ').title())
                axes[i].set_ylabel('Density')
                axes[i].set_title(f'Distribution of {feature.replace("_", " ").title()}', fontweight='bold')
                axes[i].legend()
            
            plt.tight_layout()
            plt.savefig('static/plots/advanced_features.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _create_word_frequency_plots(self, df):
        """Create word frequency analysis"""
        print("Analyzing word frequencies...")
        
        # Get top words for fake and real news
        fake_text = ' '.join(df[df['label'] == 0]['text'].head(1000))
        real_text = ' '.join(df[df['label'] == 1]['text'].head(1000))
        
        # Process texts
        stop_words = set(stopwords.words('english'))
        
        def get_top_words(text, n=20):
            words = text.lower().split()  # Simple split instead of word_tokenize
            words = [word for word in words if word.isalpha() and word not in stop_words and len(word) > 2]
            return Counter(words).most_common(n)
        
        fake_words = get_top_words(fake_text)
        real_words = get_top_words(real_text)
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Fake news top words
        fake_words_df = pd.DataFrame(fake_words, columns=['word', 'frequency'])
        bars1 = ax1.barh(fake_words_df['word'], fake_words_df['frequency'], color='#ff6b6b', alpha=0.8)
        ax1.set_title('Top Words in Fake News', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Frequency')
        
        # Real news top words
        real_words_df = pd.DataFrame(real_words, columns=['word', 'frequency'])
        bars2 = ax2.barh(real_words_df['word'], real_words_df['frequency'], color='#4ecdc4', alpha=0.8)
        ax2.set_title('Top Words in Real News', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('static/plots/word_frequency_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Enhanced word clouds
        self._create_enhanced_wordclouds(fake_text, real_text)
    
    def _create_enhanced_wordclouds(self, fake_text, real_text):
        """Create enhanced word clouds"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
        
        # Fake news word cloud
        fake_wordcloud = WordCloud(
            width=800, height=400, 
            background_color='white',
            colormap='Reds',
            max_words=100,
            relative_scaling=0.5,
            random_state=42
        ).generate(fake_text)
        
        ax1.imshow(fake_wordcloud, interpolation='bilinear')
        ax1.set_title('Fake News Word Cloud', fontsize=16, fontweight='bold', color='#d32f2f')
        ax1.axis('off')
        
        # Real news word cloud
        real_wordcloud = WordCloud(
            width=800, height=400,
            background_color='white',
            colormap='Greens',
            max_words=100,
            relative_scaling=0.5,
            random_state=42
        ).generate(real_text)
        
        ax2.imshow(real_wordcloud, interpolation='bilinear')
        ax2.set_title('Real News Word Cloud', fontsize=16, fontweight='bold', color='#388e3c')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.savefig('static/plots/enhanced_wordclouds.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_statistical_comparison(self, df):
        """Create statistical comparison between fake and real news"""
        # Calculate statistics
        stats_comparison = []
        
        text_features = ['text']
        if 'char_count' in df.columns:
            text_features.extend(['char_count', 'word_count', 'sentence_count', 
                                'avg_word_length', 'flesch_reading_ease'])
        
        for feature in text_features:
            if feature == 'text':
                # Text length
                fake_vals = df[df['label'] == 0]['text'].str.len()
                real_vals = df[df['label'] == 1]['text'].str.len()
                feature_name = 'Text Length'
            else:
                if feature not in df.columns:
                    continue
                fake_vals = df[df['label'] == 0][feature]
                real_vals = df[df['label'] == 1][feature]
                feature_name = feature.replace('_', ' ').title()
            
            stats_comparison.append({
                'Feature': feature_name,
                'Fake_Mean': fake_vals.mean(),
                'Real_Mean': real_vals.mean(),
                'Fake_Std': fake_vals.std(),
                'Real_Std': real_vals.std(),
                'Difference': abs(fake_vals.mean() - real_vals.mean())
            })
        
        stats_df = pd.DataFrame(stats_comparison)
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Mean comparison
        x = range(len(stats_df))
        width = 0.35
        
        bars1 = ax1.bar([i - width/2 for i in x], stats_df['Fake_Mean'], width, 
                       label='Fake News', color='#ff6b6b', alpha=0.8)
        bars2 = ax1.bar([i + width/2 for i in x], stats_df['Real_Mean'], width,
                       label='Real News', color='#4ecdc4', alpha=0.8)
        
        ax1.set_xlabel('Features')
        ax1.set_ylabel('Mean Values')
        ax1.set_title('Mean Feature Comparison', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(stats_df['Feature'], rotation=45, ha='right')
        ax1.legend()
        
        # Standard deviation comparison
        bars3 = ax2.bar([i - width/2 for i in x], stats_df['Fake_Std'], width,
                       label='Fake News', color='#ff6b6b', alpha=0.8)
        bars4 = ax2.bar([i + width/2 for i in x], stats_df['Real_Std'], width,
                       label='Real News', color='#4ecdc4', alpha=0.8)
        
        ax2.set_xlabel('Features')
        ax2.set_ylabel('Standard Deviation')
        ax2.set_title('Feature Variability Comparison', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(stats_df['Feature'], rotation=45, ha='right')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('static/plots/statistical_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_interactive_plots(self, df):
        """Create interactive Plotly visualizations"""
        print("Creating interactive visualizations...")
        
        # Text length vs word count scatter
        fig = px.scatter(
            df, x='text_length', y='word_count', 
            color='label', 
            title='Text Length vs Word Count',
            labels={'label': 'News Type', 'text_length': 'Text Length', 'word_count': 'Word Count'},
            color_discrete_map={0: '#ff6b6b', 1: '#4ecdc4'}
        )
        fig.write_html('static/plots/interactive_scatter.html')
        
        # Feature correlation heatmap (if advanced features available)
        if 'char_count' in df.columns:
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            correlation_matrix = df[numeric_columns].corr()
            
            fig = px.imshow(
                correlation_matrix,
                title='Feature Correlation Heatmap',
                color_continuous_scale='RdBu_r'
            )
            fig.write_html('static/plots/correlation_heatmap.html')
    
    def generate_detailed_report(self, df):
        """Generate a detailed analysis report"""
        print("\n=== GENERATING DETAILED REPORT ===")
        
        report = []
        report.append("# Fake News Detection Dataset Analysis Report\n")
        
        # Basic statistics
        report.append("## Dataset Overview")
        report.append(f"- Total samples: {len(df):,}")
        report.append(f"- Number of features: {df.shape[1]}")
        
        label_dist = df['label'].value_counts()
        fake_pct = (label_dist[0] / len(df)) * 100
        real_pct = (label_dist[1] / len(df)) * 100
        
        report.append(f"- Fake news samples: {label_dist[0]:,} ({fake_pct:.1f}%)")
        report.append(f"- Real news samples: {label_dist[1]:,} ({real_pct:.1f}%)")
        
        # Text analysis
        df['text_length'] = df['text'].str.len()
        df['word_count'] = df['text'].str.split().str.len()
        
        report.append("\n## Text Characteristics")
        
        for label in [0, 1]:
            label_name = 'Fake' if label == 0 else 'Real'
            subset = df[df['label'] == label]
            
            report.append(f"\n### {label_name} News:")
            report.append(f"- Average text length: {subset['text_length'].mean():.0f} characters")
            report.append(f"- Average word count: {subset['word_count'].mean():.0f} words")
            report.append(f"- Median text length: {subset['text_length'].median():.0f} characters")
            report.append(f"- Standard deviation: {subset['text_length'].std():.0f} characters")
        
        # Advanced features (if available)
        if 'flesch_reading_ease' in df.columns:
            report.append("\n## Readability Analysis")
            for label in [0, 1]:
                label_name = 'Fake' if label == 0 else 'Real'
                subset = df[df['label'] == label]
                report.append(f"\n### {label_name} News:")
                report.append(f"- Average Flesch Reading Ease: {subset['flesch_reading_ease'].mean():.1f}")
                report.append(f"- Average Flesch-Kincaid Grade: {subset['flesch_kincaid_grade'].mean():.1f}")
        
        # Save report
        with open('static/analysis_report.md', 'w') as f:
            f.write('\n'.join(report))
        
        print("Detailed report saved to static/analysis_report.md")
    
    def analyze_dataset(self, df):
        """Complete analysis pipeline"""
        print("Starting comprehensive data analysis...")
        
        # Basic statistics
        self.basic_statistics(df)
        
        # Text analysis
        self.text_length_analysis(df)
        
        # Create visualizations
        self.create_comprehensive_plots(df)
        
        # Interactive plots
        if 'text_length' not in df.columns:
            df['text_length'] = df['text'].str.len()
        if 'word_count' not in df.columns:
            df['word_count'] = df['text'].str.split().str.len()
        
        self.create_interactive_plots(df)
        
        # Generate report
        self.generate_detailed_report(df)
        
        print("\nData analysis complete!")
        return df