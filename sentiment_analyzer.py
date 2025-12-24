from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
import numpy as np

class SentimentAnalyzer:
    """Analyze sentiment of text using VADER"""

    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()

    def analyze_text(self, text):
        """
        Analyze sentiment of a single text

        Args:
            text: Text to analyze

        Returns:
            Dictionary with sentiment scores
        """
        if not text or pd.isna(text):
            return {
                'compound': 0,
                'positive': 0,
                'negative': 0,
                'neutral': 1,
                'label': 'Neutral'
            }

        scores = self.analyzer.polarity_scores(str(text))

        # figure out label from compound score
        if scores['compound'] >= 0.05:
            label = 'Positive'
        elif scores['compound'] <= -0.05:
            label = 'Negative'
        else:
            label = 'Neutral'

        # normalize key names (VADER uses 'pos', 'neg', 'neu')
        return {
            'compound': scores['compound'],
            'positive': scores['pos'],
            'negative': scores['neg'],
            'neutral': scores['neu'],
            'label': label
        }

    def analyze_dataframe(self, df, text_column='title', include_text_column=None):
        """
        Analyze sentiment for a DataFrame

        Args:
            df: DataFrame with text data
            text_column: Primary column to analyze
            include_text_column: Additional text column to include in analysis

        Returns:
            DataFrame with sentiment scores added
        """
        if df.empty:
            return df

        df = df.copy()

        # merge title and text if we have both
        if include_text_column and include_text_column in df.columns:
            df['combined_text'] = df[text_column].fillna('') + ' ' + df[include_text_column].fillna('')
            analysis_column = 'combined_text'
        else:
            analysis_column = text_column

        # run analysis on each row
        sentiments = df[analysis_column].apply(self.analyze_text)

        # split scores into columns
        df['sentiment_compound'] = sentiments.apply(lambda x: x['compound'])
        df['sentiment_positive'] = sentiments.apply(lambda x: x['positive'])
        df['sentiment_negative'] = sentiments.apply(lambda x: x['negative'])
        df['sentiment_neutral'] = sentiments.apply(lambda x: x['neutral'])
        df['sentiment_label'] = sentiments.apply(lambda x: x['label'])

        return df

    def get_summary_statistics(self, df):
        """
        Get summary statistics for sentiment analysis

        Args:
            df: DataFrame with sentiment scores

        Returns:
            Dictionary with summary statistics
        """
        if df.empty or 'sentiment_label' not in df.columns:
            return {
                'total_items': 0,
                'positive_count': 0,
                'negative_count': 0,
                'neutral_count': 0,
                'positive_percentage': 0,
                'negative_percentage': 0,
                'neutral_percentage': 0,
                'average_compound': 0
            }

        total = len(df)
        positive_count = len(df[df['sentiment_label'] == 'Positive'])
        negative_count = len(df[df['sentiment_label'] == 'Negative'])
        neutral_count = len(df[df['sentiment_label'] == 'Neutral'])

        return {
            'total_items': total,
            'positive_count': positive_count,
            'negative_count': negative_count,
            'neutral_count': neutral_count,
            'positive_percentage': (positive_count / total * 100) if total > 0 else 0,
            'negative_percentage': (negative_count / total * 100) if total > 0 else 0,
            'neutral_percentage': (neutral_count / total * 100) if total > 0 else 0,
            'average_compound': df['sentiment_compound'].mean() if 'sentiment_compound' in df.columns else 0
        }

    def get_top_items(self, df, sentiment='positive', n=5):
        """
        Get top N items by sentiment

        Args:
            df: DataFrame with sentiment scores
            sentiment: 'positive' or 'negative'
            n: Number of items to return

        Returns:
            DataFrame with top items
        """
        if df.empty or 'sentiment_compound' not in df.columns:
            return pd.DataFrame()

        if sentiment.lower() == 'positive':
            return df.nlargest(n, 'sentiment_compound')
        else:
            return df.nsmallest(n, 'sentiment_compound')
