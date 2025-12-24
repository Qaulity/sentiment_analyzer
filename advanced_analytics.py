import pandas as pd
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class AdvancedAnalytics:
    """Advanced analytics features for sentiment analysis"""

    def __init__(self):
        self.spacy_model = None
        self.bert_model = None
        self.openai_client = None

    def load_spacy_model(self):
        """Load spacy model on demand"""
        if self.spacy_model is None:
            try:
                import spacy
                # try loading the model
                try:
                    self.spacy_model = spacy.load("en_core_web_sm")
                except OSError:
                    # not installed
                    print("spaCy model not found. Run: python -m spacy download en_core_web_sm")
                    return None
            except ImportError:
                print("spaCy not installed")
                return None
        return self.spacy_model

    def load_bert_model(self):
        """Load BERT model on demand"""
        if self.bert_model is None:
            try:
                from transformers import pipeline
                self.bert_model = pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english",
                    device=-1  # use CPU
                )
            except Exception as e:
                print(f"Could not load BERT model: {e}")
                return None
        return self.bert_model

    def extract_entities(self, df, text_column='title'):
        """
        Extract named entities from text using spaCy NER

        Args:
            df: DataFrame with text data
            text_column: Column containing text to analyze

        Returns:
            Dictionary with entity types and their counts
        """
        nlp = self.load_spacy_model()
        if nlp is None:
            return None

        entities = {
            'PERSON': [],
            'ORG': [],
            'GPE': [],  # countries, cities, etc
            'PRODUCT': [],
            'EVENT': []
        }

        for text in df[text_column].dropna():
            try:
                doc = nlp(str(text)[:1000000])  # cap text length
                for ent in doc.ents:
                    if ent.label_ in entities:
                        entities[ent.label_].append(ent.text)
            except Exception:
                continue

        # count how often each appears
        entity_counts = {}
        for entity_type, entity_list in entities.items():
            if entity_list:
                counter = Counter(entity_list)
                entity_counts[entity_type] = counter.most_common(10)

        return entity_counts

    def detect_trending_topics(self, df, text_column='title', max_features=15):
        """
        Detect trending topics using TF-IDF

        Args:
            df: DataFrame with text data
            text_column: Column containing text to analyze
            max_features: Number of top topics to return

        Returns:
            List of trending topics with scores
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            # combine all text
            texts = df[text_column].dropna().astype(str).tolist()

            if len(texts) < 2:
                return []

            # TF-IDF to find important terms
            vectorizer = TfidfVectorizer(
                max_features=max_features,
                stop_words='english',
                ngram_range=(1, 2),  # 1-2 word phrases
                min_df=2  # must appear at least twice
            )

            tfidf_matrix = vectorizer.fit_transform(texts)
            feature_names = vectorizer.get_feature_names_out()

            # average score per term
            avg_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()

            # make list of (term, score) tuples
            topics = [(feature_names[i], avg_scores[i])
                     for i in avg_scores.argsort()[::-1]]

            return topics[:max_features]

        except Exception as e:
            print(f"Error detecting trending topics: {e}")
            return []

    def create_sentiment_heatmap_data(self, df, date_column='created_utc'):
        """
        Prepare data for sentiment heatmap (sentiment by date and hour)

        Args:
            df: DataFrame with sentiment data
            date_column: Column containing datetime

        Returns:
            Pivot table for heatmap
        """
        try:
            # work on a copy
            df_copy = df.copy()

            # extract date and hour
            df_copy['datetime'] = pd.to_datetime(df_copy[date_column])
            df_copy['hour'] = df_copy['datetime'].dt.hour
            df_copy['date'] = df_copy['datetime'].dt.date

            # pivot into heatmap format
            pivot = df_copy.pivot_table(
                values='sentiment_compound',
                index='hour',
                columns='date',
                aggfunc='mean'
            )

            return pivot

        except Exception as e:
            print(f"Error creating heatmap data: {e}")
            return None

    def analyze_with_bert(self, texts):
        """
        Analyze sentiment using BERT model

        Args:
            texts: List of texts to analyze

        Returns:
            DataFrame with BERT sentiment labels and scores
        """
        bert = self.load_bert_model()
        if bert is None:
            return None

        try:
            results = []

            for text in texts:
                # BERT can only handle 512 tokens
                truncated_text = str(text)[:512]

                # run prediction
                bert_result = bert(truncated_text)[0]

                # convert label to score
                bert_label = bert_result['label']
                bert_confidence = bert_result['score']

                if bert_label == 'POSITIVE':
                    bert_score = bert_confidence
                    label = 'Positive'
                else:  # NEGATIVE
                    bert_score = -bert_confidence
                    label = 'Negative'

                results.append({
                    'bert_label': label,
                    'bert_score': bert_score
                })

            return pd.DataFrame(results)

        except Exception as e:
            print(f"Error analyzing with BERT: {e}")
            return None

    def compare_with_bert(self, texts, vader_scores):
        """
        Compare VADER sentiment with BERT sentiment

        Args:
            texts: List of texts to analyze
            vader_scores: List of VADER compound scores

        Returns:
            DataFrame comparing both models
        """
        bert = self.load_bert_model()
        if bert is None:
            return None

        try:
            results = []

            for text, vader_score in zip(texts[:10], vader_scores[:10]):  # just compare top 10
                # BERT's token limit
                truncated_text = str(text)[:512]

                # get BERT's take
                bert_result = bert(truncated_text)[0]

                # convert to score
                bert_label = bert_result['label']
                bert_confidence = bert_result['score']

                if bert_label == 'POSITIVE':
                    bert_score = bert_confidence
                else:  # NEGATIVE
                    bert_score = -bert_confidence

                results.append({
                    'text': text[:100] + '...' if len(text) > 100 else text,
                    'vader_score': vader_score,
                    'vader_label': 'Positive' if vader_score > 0.05 else ('Negative' if vader_score < -0.05 else 'Neutral'),
                    'bert_score': bert_score,
                    'bert_label': bert_label,
                    'agreement': abs(vader_score - bert_score) < 0.3
                })

            return pd.DataFrame(results)

        except Exception as e:
            print(f"Error comparing with BERT: {e}")
            return None

    def generate_claude_summary(self, df, query, api_key=None, custom_prompt=None):
        """
        Generate AI summary of sentiment using Claude (Anthropic)

        Args:
            df: DataFrame with analyzed data
            query: Search query
            api_key: Claude API key
            custom_prompt: Optional custom prompt to use instead of default

        Returns:
            Summary text
        """
        if not api_key:
            return "No API key provided"

        try:
            from anthropic import Anthropic

            client = Anthropic(api_key=api_key)

            # use custom prompt if they gave us one
            if custom_prompt:
                prompt = custom_prompt
            else:
                # grab some samples
                sample_positive = df[df['sentiment_label'] == 'Positive']['title'].head(5).tolist()
                sample_negative = df[df['sentiment_label'] == 'Negative']['title'].head(5).tolist()

                # calc percentages
                total = len(df)
                pos_pct = (len(df[df['sentiment_label'] == 'Positive']) / total * 100) if total > 0 else 0
                neg_pct = (len(df[df['sentiment_label'] == 'Negative']) / total * 100) if total > 0 else 0

                # build prompt
                prompt = f"""Analyze the sentiment around "{query}" based on this data:

Total items analyzed: {total}
Positive: {pos_pct:.1f}%
Negative: {neg_pct:.1f}%

Sample positive comments:
{chr(10).join(f'- {text}' for text in sample_positive)}

Sample negative comments:
{chr(10).join(f'- {text}' for text in sample_negative)}

Provide a 2-3 sentence executive summary of the overall sentiment and key themes. Be specific and insightful."""

            # try different models until one works
            models = [
                "claude-3-haiku-20240307",
                "claude-3-sonnet-20240229",
                "claude-2.1"
            ]

            last_error = None
            for model in models:
                try:
                    message = client.messages.create(
                        model=model,
                        max_tokens=200,
                        messages=[
                            {"role": "user", "content": f"You are a sentiment analysis expert who provides concise, insightful summaries.\n\n{prompt}"}
                        ]
                    )
                    return message.content[0].text
                except Exception as model_error:
                    last_error = model_error
                    continue

            # none of them worked
            return f"API key might not have model access. Error: {str(last_error)}"

        except Exception as e:
            return f"Error: {str(e)}"

    def generate_pdf_report(self, df, stats, query, data_type, filename="sentiment_report.pdf"):
        """
        Generate PDF report of sentiment analysis

        Args:
            df: DataFrame with analyzed data
            stats: Summary statistics dictionary
            query: Search query
            data_type: Type of data source
            filename: Output filename

        Returns:
            PDF file bytes
        """
        try:
            from fpdf import FPDF
            from datetime import datetime

            # make sure we have valid data
            if df is None or df.empty:
                print("Error: DataFrame is empty")
                return None

            if not stats or 'total_items' not in stats:
                print("Error: Invalid stats dictionary")
                return None

            pdf = FPDF()
            pdf.add_page()

            # title section
            pdf.set_font("Arial", 'B', 20)
            pdf.cell(0, 10, "Sentiment Analysis Report", ln=True, align='C')
            pdf.ln(5)

            # query info (clean up special chars for PDF)
            pdf.set_font("Arial", 'B', 14)
            safe_query = str(query).encode('latin-1', 'replace').decode('latin-1')[:100]
            pdf.cell(0, 10, f"Query: {safe_query}", ln=True)
            pdf.set_font("Arial", '', 12)
            pdf.cell(0, 8, f"Data Source: {str(data_type).title()}", ln=True)
            pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
            pdf.ln(5)

            # stats summary
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 10, "Summary Statistics", ln=True)
            pdf.set_font("Arial", '', 12)

            pdf.cell(0, 8, f"Total Items Analyzed: {stats['total_items']}", ln=True)
            pdf.cell(0, 8, f"Positive: {stats['positive_count']} ({stats['positive_percentage']:.1f}%)", ln=True)
            pdf.cell(0, 8, f"Neutral: {stats['neutral_count']} ({stats['neutral_percentage']:.1f}%)", ln=True)
            pdf.cell(0, 8, f"Negative: {stats['negative_count']} ({stats['negative_percentage']:.1f}%)", ln=True)
            pdf.cell(0, 8, f"Average Sentiment Score: {stats['average_compound']:.3f}", ln=True)
            pdf.ln(5)

            # sentiment breakdown
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 10, "Sentiment Breakdown", ln=True)
            pdf.set_font("Arial", '', 11)

            # overall vibe
            avg_score = stats['average_compound']
            if avg_score > 0.3:
                assessment = "Overall sentiment is POSITIVE"
            elif avg_score < -0.3:
                assessment = "Overall sentiment is NEGATIVE"
            else:
                assessment = "Overall sentiment is NEUTRAL"

            pdf.cell(0, 8, f"Assessment: {assessment}", ln=True)
            pdf.ln(5)

            # top positive posts
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 10, "Top 5 Positive Items", ln=True)
            pdf.set_font("Arial", '', 10)

            if len(df) > 0 and 'sentiment_compound' in df.columns:
                top_positive = df.nlargest(min(5, len(df)), 'sentiment_compound')
                for idx, row in top_positive.iterrows():
                    score = row['sentiment_compound']
                    # clean up text for PDF compatibility
                    title = str(row['title']).encode('latin-1', 'replace').decode('latin-1')
                    title = title[:80] + '...' if len(title) > 80 else title
                    pdf.multi_cell(0, 6, f"{score:.3f} - {title}")
                    pdf.ln(2)
            else:
                pdf.cell(0, 8, "No data available", ln=True)

            pdf.ln(3)

            # top negative posts
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 10, "Top 5 Negative Items", ln=True)
            pdf.set_font("Arial", '', 10)

            if len(df) > 0 and 'sentiment_compound' in df.columns:
                top_negative = df.nsmallest(min(5, len(df)), 'sentiment_compound')
                for idx, row in top_negative.iterrows():
                    score = row['sentiment_compound']
                    # clean up text for PDF compatibility
                    title = str(row['title']).encode('latin-1', 'replace').decode('latin-1')
                    title = title[:80] + '...' if len(title) > 80 else title
                    pdf.multi_cell(0, 6, f"{score:.3f} - {title}")
                    pdf.ln(2)
            else:
                pdf.cell(0, 8, "No data available", ln=True)

            # footer
            pdf.ln(10)
            pdf.set_font("Arial", 'I', 10)
            pdf.cell(0, 10, "Generated with QPulse Sentiment Analysis Dashboard", ln=True, align='C')
            pdf.cell(0, 8, "Powered by VADER Sentiment Analysis", ln=True, align='C')

            # return as bytes
            return pdf.output(dest='S').encode('latin-1')

        except ImportError as e:
            print(f"Error: fpdf library not installed. Run: pip install fpdf")
            return None
        except Exception as e:
            print(f"Error generating PDF: {e}")
            import traceback
            traceback.print_exc()
            return None
