import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from data_fetcher import RedditFetcher, NewsAPIFetcher, TwitterFetcher, YouTubeFetcher
from sentiment_analyzer import SentimentAnalyzer
from advanced_analytics import AdvancedAnalytics
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv

# grab environment variables
load_dotenv()

# page setup
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# session state init
if 'analyzed_data' not in st.session_state:
    st.session_state.analyzed_data = None
if 'last_query' not in st.session_state:
    st.session_state.last_query = ""

st.markdown('<p class="main-header">📊 Real-Time Sentiment Analysis Dashboard</p>', unsafe_allow_html=True)

# sidebar setup
st.sidebar.header("⚙️ Configuration")

data_source = st.sidebar.selectbox(
    "Select Data Source",
    ["Reddit Search", "Subreddit Posts", "YouTube Comments", "Twitter Search", "News API"]
)

# different inputs depending on data source
if data_source == "Reddit Search":
    query = st.sidebar.text_input(
        "Enter search topic",
        value="python programming",
        help="Search Reddit for posts about this topic"
    )
    limit = st.sidebar.slider("Number of posts to fetch", 10, 100, 50)

elif data_source == "Subreddit Posts":
    query = st.sidebar.text_input(
        "Enter subreddit name",
        value="python",
        help="Fetch recent posts from this subreddit (without r/)"
    )
    limit = st.sidebar.slider("Number of posts to fetch", 10, 100, 50)

elif data_source == "YouTube Comments":
    query = st.sidebar.text_input(
        "Enter search topic",
        value="artificial intelligence",
        help="Search YouTube videos and fetch their comments"
    )

    # check for key in .env
    env_youtube_key = os.getenv("YOUTUBE_KEY", "")
    if env_youtube_key:
        st.sidebar.success("✅ Using YouTube API key from .env file")
        youtube_api_key = env_youtube_key
    else:
        youtube_api_key = st.sidebar.text_input(
            "YouTube API Key",
            type="password",
            help="Get free API key from Google Cloud Console"
        )

    limit = st.sidebar.slider("Number of comments to fetch", 10, 100, 50)

elif data_source == "Twitter Search":
    query = st.sidebar.text_input(
        "Enter search topic",
        value="artificial intelligence",
        help="Search Twitter for tweets about this topic"
    )

    # check for twitter token
    env_twitter_token = os.getenv("TWITTER_BEARER_TOKEN", "")
    if env_twitter_token:
        st.sidebar.success("✅ Using Twitter Bearer Token from .env file")
        bearer_token = env_twitter_token
    else:
        bearer_token = st.sidebar.text_input(
            "Twitter Bearer Token",
            type="password",
            help="Get free Bearer Token from developer.twitter.com"
        )

    limit = st.sidebar.slider("Number of tweets to fetch", 10, 100, 50)

else:  # News API
    query = st.sidebar.text_input(
        "Enter news topic",
        value="artificial intelligence",
        help="Search news articles about this topic"
    )

    # check for news api key
    env_news_key = os.getenv("NEWS_API_KEY", "")
    if env_news_key:
        st.sidebar.success("✅ Using NewsAPI key from .env file")
        api_key = env_news_key
    else:
        api_key = st.sidebar.text_input(
            "NewsAPI Key (optional)",
            type="password",
            help="Get free API key from newsapi.org"
        )

    limit = st.sidebar.slider("Number of articles to fetch", 10, 100, 50)

analyze_button = st.sidebar.button("🔍 Fetch & Analyze", type="primary", use_container_width=True)

# main content
if analyze_button or st.session_state.analyzed_data is not None:
    if analyze_button:
        with st.spinner("Fetching data and analyzing sentiment..."):
            # grab data from whichever source they picked
            if data_source == "Reddit Search":
                fetcher = RedditFetcher()
                df = fetcher.fetch_posts(query, limit)
                data_type = "posts"
            elif data_source == "Subreddit Posts":
                fetcher = RedditFetcher()
                df = fetcher.fetch_from_subreddit(query, limit)
                data_type = "posts"
            elif data_source == "YouTube Comments":
                fetcher = YouTubeFetcher(youtube_api_key if youtube_api_key else None)
                df = fetcher.fetch_comments(query, limit)
                data_type = "youtube"
            elif data_source == "Twitter Search":
                fetcher = TwitterFetcher(bearer_token if bearer_token else None)
                df = fetcher.fetch_tweets(query, limit)
                data_type = "tweets"
            else:  # News API
                fetcher = NewsAPIFetcher(api_key if api_key else None)
                df = fetcher.fetch_articles(query, limit)
                data_type = "articles"

            # make sure we got something back
            if df.empty:
                st.error("❌ No data fetched. Please check your query or API key.")
                st.stop()

            # run sentiment analysis
            analyzer = SentimentAnalyzer()
            if data_type == "posts":
                df = analyzer.analyze_dataframe(df, text_column='title', include_text_column='text')
            elif data_type == "tweets":
                df = analyzer.analyze_dataframe(df, text_column='title', include_text_column='text')
            elif data_type == "youtube":
                df = analyzer.analyze_dataframe(df, text_column='title', include_text_column='text')
            else:
                df = analyzer.analyze_dataframe(df, text_column='title', include_text_column='text')

            # save to session
            st.session_state.analyzed_data = df
            st.session_state.last_query = query
            st.session_state.data_type = data_type

    # pull from session
    df = st.session_state.analyzed_data
    query = st.session_state.last_query
    data_type = st.session_state.data_type

    # init advanced features
    advanced = AdvancedAnalytics()

    # layout: main content + right sidebar
    main_col, sidebar_col = st.columns([3, 1])

    with sidebar_col:
        st.markdown("### 🚀 Advanced Tools")

        # AI summaries
        with st.expander("🤖 AI Summary", expanded=False):
            st.write("Get executive summaries powered by Claude")

            # check for claude key
            env_claude_key = os.getenv("CLAUDE_KEY", "")
            if env_claude_key:
                st.success("✅ Key loaded")
                claude_key = env_claude_key
            else:
                claude_key = st.text_input(
                    "Claude API Key",
                    type="password",
                    key="claude_key_input"
                )

            # see if we have BERT results to compare
            has_bert = 'bert_data' in st.session_state and st.session_state.bert_data is not None

            if st.button("Generate Summary", key="generate_summary_btn", use_container_width=True):
                if claude_key:
                    # get VADER summary first
                    with st.spinner("Generating VADER summary..."):
                        vader_summary = advanced.generate_claude_summary(df, query, api_key=claude_key)

                    if vader_summary and not vader_summary.startswith("Error"):
                        st.success("✨ VADER Summary")
                        st.write(vader_summary)

                        # if we ran BERT, get that summary too
                        if has_bert:
                            with st.spinner("Generating BERT summary..."):
                                bert_summary = advanced.generate_claude_summary(
                                    st.session_state.bert_data, query, api_key=claude_key
                                )

                            if bert_summary and not bert_summary.startswith("Error"):
                                st.markdown("---")
                                st.success("✨ BERT Summary")
                                st.write(bert_summary)

                                # compare the two models
                                st.markdown("---")
                                st.info("🔍 Model Comparison Analysis")
                                with st.spinner("Comparing models..."):
                                    comparison_prompt = f"""Compare these two sentiment analysis summaries for "{query}":

VADER Summary (Rule-based):
{vader_summary}

BERT Summary (Deep Learning):
{bert_summary}

In 2-3 sentences, explain the key differences between what VADER and BERT found. Focus on any significant disagreements in sentiment or themes."""

                                    comparison = advanced.generate_claude_summary(
                                        df, "", api_key=claude_key, custom_prompt=comparison_prompt
                                    )

                                    if comparison:
                                        st.write(comparison)
                            else:
                                st.error("Failed to generate BERT summary")
                        else:
                            st.info("💡 Run BERT analysis to compare models")
                    else:
                        st.error("Failed. Check API key.")
                else:
                    st.warning("Enter API key")

        # model comparison
        with st.expander("⚖️ Model Comparison", expanded=False):
            st.write("**VADER vs BERT Comparison**")
            st.caption("VADER: Fast rule-based | BERT: AI deep learning")

            if st.button("Compare Models (Top 10)", key="compare_models_btn", use_container_width=True):
                with st.spinner("Running BERT analysis..."):
                    comparison_df = advanced.compare_with_bert(
                        df['title'].head(10).tolist(),
                        df['sentiment_compound'].head(10).tolist()
                    )

                if comparison_df is not None:
                    # calc metrics
                    agreement_rate = comparison_df['agreement'].mean() * 100
                    disagreements = comparison_df[~comparison_df['agreement']]

                    # show summary
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Agreement Rate", f"{agreement_rate:.1f}%",
                                 help="How often VADER and BERT agree on sentiment")
                    with col2:
                        st.metric("Disagreements", f"{len(disagreements)}/10",
                                 help="Items where models disagree")

                    # show disagreements if any exist
                    if len(disagreements) > 0:
                        st.warning(f"⚠️ Models disagree on {len(disagreements)} items")
                        st.dataframe(
                            disagreements[['text', 'vader_label', 'bert_label', 'vader_score', 'bert_score']],
                            use_container_width=True
                        )
                    else:
                        st.success("✅ Perfect agreement!")

                    # full breakdown
                    st.write("**Full Comparison:**")
                    st.dataframe(
                        comparison_df[['text', 'vader_label', 'vader_score', 'bert_label', 'bert_score', 'agreement']],
                        use_container_width=True
                    )

                    # scatter plot comparison
                    fig_comparison = px.scatter(
                        comparison_df,
                        x='vader_score',
                        y='bert_score',
                        hover_data=['text'],
                        title="VADER vs BERT Sentiment Scores",
                        labels={'vader_score': 'VADER Score', 'bert_score': 'BERT Score'},
                        color='agreement',
                        color_discrete_map={True: 'green', False: 'red'}
                    )
                    fig_comparison.add_shape(
                        type="line",
                        x0=-1, y0=-1, x1=1, y1=1,
                        line=dict(color="gray", dash="dash"),
                        name="Perfect Agreement"
                    )
                    st.plotly_chart(fig_comparison, use_container_width=True)
                else:
                    st.error("Failed to load BERT model. Install with: `pip install transformers torch`")

    with main_col:
        # grab stats
        analyzer = SentimentAnalyzer()
        stats = analyzer.get_summary_statistics(df)

        # BERT analysis section
        st.markdown("---")
        bert_col1, bert_col2 = st.columns([3, 1])

        with bert_col1:
            st.write("**Model View:**")

        with bert_col2:
            if st.button("🔬 Run BERT on All Data", key="run_bert_all", use_container_width=True):
                with st.spinner(f"Running BERT analysis on {len(df)} items... This may take a few minutes..."):
                    bert_results = advanced.analyze_with_bert(df['title'].tolist())

                    if bert_results is not None:
                        # make a BERT version of the dataframe
                        df_bert = df.copy()
                        df_bert['sentiment_label'] = bert_results['bert_label'].values
                        df_bert['sentiment_compound'] = bert_results['bert_score'].values

                        # add individual scores (BERT only does pos/neg)
                        df_bert['sentiment_positive'] = df_bert['sentiment_compound'].apply(lambda x: x if x > 0 else 0)
                        df_bert['sentiment_negative'] = df_bert['sentiment_compound'].apply(lambda x: abs(x) if x < 0 else 0)
                        df_bert['sentiment_neutral'] = 0.0

                        st.session_state.bert_data = df_bert
                        st.success(f"✅ BERT analysis complete on {len(df)} items!")
                        st.rerun()
                    else:
                        st.error("Failed to run BERT analysis. Make sure transformers and torch are installed.")

        # switch between models if we ran BERT
        if 'bert_data' in st.session_state and st.session_state.bert_data is not None:
            model_view = st.radio(
                "Select Model:",
                ["VADER (Rule-based)", "BERT (Deep Learning)"],
                horizontal=True,
                key="model_view_toggle"
            )

            if model_view == "BERT (Deep Learning)":
                df = st.session_state.bert_data
                stats = analyzer.get_summary_statistics(df)
                st.info("📊 Viewing BERT results")
            else:
                st.info("📊 Viewing VADER results")

        # summary stats
        st.subheader(f"📈 Sentiment Overview for: '{query}'")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                label="Total Items Analyzed",
                value=stats['total_items']
            )

        with col2:
            st.metric(
                label="😊 Positive",
                value=f"{stats['positive_percentage']:.1f}%",
                delta=f"{stats['positive_count']} items"
            )

        with col3:
            st.metric(
                label="😐 Neutral",
                value=f"{stats['neutral_percentage']:.1f}%",
                delta=f"{stats['neutral_count']} items"
            )

        with col4:
            st.metric(
                label="😞 Negative",
                value=f"{stats['negative_percentage']:.1f}%",
                delta=f"{stats['negative_count']} items"
            )

        # charts
        st.markdown("---")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            # pie chart
            st.subheader("Sentiment Distribution")
            sentiment_counts = df['sentiment_label'].value_counts()

            fig_pie = px.pie(
                values=sentiment_counts.values,
                names=sentiment_counts.index,
                color=sentiment_counts.index,
                color_discrete_map={
                    'Positive': '#00CC96',
                    'Neutral': '#636EFA',
                    'Negative': '#EF553B'
                },
                hole=0.4
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig_pie, use_container_width=True)

        with chart_col2:
            # histogram
            st.subheader("Sentiment Score Distribution")

            fig_hist = px.histogram(
                df,
                x='sentiment_compound',
                nbins=30,
                color='sentiment_label',
                color_discrete_map={
                    'Positive': '#00CC96',
                    'Neutral': '#636EFA',
                    'Negative': '#EF553B'
                },
                labels={'sentiment_compound': 'Compound Sentiment Score'}
            )
            fig_hist.update_layout(showlegend=True)
            st.plotly_chart(fig_hist, use_container_width=True)

    # timeline chart (if we have timestamps)
    if data_type == "posts" and 'created_utc' in df.columns:
        st.subheader("📅 Sentiment Over Time")

        # group by date
        df['date'] = pd.to_datetime(df['created_utc']).dt.date
        sentiment_by_date = df.groupby(['date', 'sentiment_label']).size().reset_index(name='count')

        fig_timeline = px.bar(
            sentiment_by_date,
            x='date',
            y='count',
            color='sentiment_label',
            color_discrete_map={
                'Positive': '#00CC96',
                'Neutral': '#636EFA',
                'Negative': '#EF553B'
            },
            labels={'date': 'Date', 'count': 'Number of Posts'}
        )
        st.plotly_chart(fig_timeline, use_container_width=True)

    elif data_type == "tweets" and 'created_at' in df.columns:
        st.subheader("📅 Sentiment Over Time")

        # group by date
        df['date'] = pd.to_datetime(df['created_at']).dt.date
        sentiment_by_date = df.groupby(['date', 'sentiment_label']).size().reset_index(name='count')

        fig_timeline = px.bar(
            sentiment_by_date,
            x='date',
            y='count',
            color='sentiment_label',
            color_discrete_map={
                'Positive': '#00CC96',
                'Neutral': '#636EFA',
                'Negative': '#EF553B'
            },
            labels={'date': 'Date', 'count': 'Number of Tweets'}
        )
        st.plotly_chart(fig_timeline, use_container_width=True)

    elif data_type == "youtube" and 'published_at' in df.columns:
        st.subheader("📅 Sentiment Over Time")

        # group by date
        df['date'] = pd.to_datetime(df['published_at']).dt.date
        sentiment_by_date = df.groupby(['date', 'sentiment_label']).size().reset_index(name='count')

        fig_timeline = px.bar(
            sentiment_by_date,
            x='date',
            y='count',
            color='sentiment_label',
            color_discrete_map={
                'Positive': '#00CC96',
                'Neutral': '#636EFA',
                'Negative': '#EF553B'
            },
            labels={'date': 'Date', 'count': 'Number of Comments'}
        )
        st.plotly_chart(fig_timeline, use_container_width=True)

    # top/bottom posts
    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("😊 Most Positive Items")
        top_positive = analyzer.get_top_items(df, sentiment='positive', n=5)

        for idx, row in top_positive.iterrows():
            with st.expander(f"📝 Score: {row['sentiment_compound']:.3f}"):
                st.write(f"**Title:** {row['title']}")
                if 'text' in row and row['text']:
                    st.write(f"**Text:** {row['text'][:200]}...")
                if data_type == "tweets" and 'author' in row:
                    st.write(f"**Author:** {row['author']} (@{row['username']})")
                    st.write(f"**Engagement:** {row['likes']} likes, {row['retweets']} retweets")
                elif data_type == "youtube" and 'author' in row:
                    st.write(f"**Author:** {row['author']}")
                    st.write(f"**Likes:** {row['likes']}")
                if 'url' in row:
                    st.write(f"[View Source]({row['url']})")

    with col2:
        st.subheader("😞 Most Negative Items")
        top_negative = analyzer.get_top_items(df, sentiment='negative', n=5)

        for idx, row in top_negative.iterrows():
            with st.expander(f"📝 Score: {row['sentiment_compound']:.3f}"):
                st.write(f"**Title:** {row['title']}")
                if 'text' in row and row['text']:
                    st.write(f"**Text:** {row['text'][:200]}...")
                if data_type == "tweets" and 'author' in row:
                    st.write(f"**Author:** {row['author']} (@{row['username']})")
                    st.write(f"**Engagement:** {row['likes']} likes, {row['retweets']} retweets")
                elif data_type == "youtube" and 'author' in row:
                    st.write(f"**Author:** {row['author']}")
                    st.write(f"**Likes:** {row['likes']}")
                if 'url' in row:
                    st.write(f"[View Source]({row['url']})")

    # word clouds
    st.markdown("---")
    st.subheader("☁️ Word Cloud")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("**Positive Sentiments**")
        positive_text = ' '.join(df[df['sentiment_label'] == 'Positive']['title'].astype(str))
        if positive_text.strip():
            # filter out common boring words
            custom_stopwords = set(STOPWORDS)
            custom_stopwords.update(['will', 'one', 'two', 'new', 'like', 'get', 'got', 'would', 'could', 'also', 'much', 'many'])

            wordcloud = WordCloud(
                width=400,
                height=300,
                background_color='white',
                colormap='Greens',
                stopwords=custom_stopwords,
                collocations=False
            ).generate(positive_text)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        else:
            st.info("No positive items to display")

    with col2:
        st.write("**Neutral Sentiments**")
        neutral_text = ' '.join(df[df['sentiment_label'] == 'Neutral']['title'].astype(str))
        if neutral_text.strip():
            # filter out common boring words
            custom_stopwords = set(STOPWORDS)
            custom_stopwords.update(['will', 'one', 'two', 'new', 'like', 'get', 'got', 'would', 'could', 'also', 'much', 'many'])

            wordcloud = WordCloud(
                width=400,
                height=300,
                background_color='white',
                colormap='Blues',
                stopwords=custom_stopwords,
                collocations=False
            ).generate(neutral_text)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        else:
            st.info("No neutral items to display")

    with col3:
        st.write("**Negative Sentiments**")
        negative_text = ' '.join(df[df['sentiment_label'] == 'Negative']['title'].astype(str))
        if negative_text.strip():
            # filter out common boring words
            custom_stopwords = set(STOPWORDS)
            custom_stopwords.update(['will', 'one', 'two', 'new', 'like', 'get', 'got', 'would', 'could', 'also', 'much', 'many'])

            wordcloud = WordCloud(
                width=400,
                height=300,
                background_color='white',
                colormap='Reds',
                stopwords=custom_stopwords,
                collocations=False
            ).generate(negative_text)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        else:
            st.info("No negative items to display")

    # extra analytics stuff
    st.markdown("---")
    st.header("🚀 Additional Analytics")

    # entity extraction
    st.subheader("🔍 Entity Recognition")
    st.write("Identify people, organizations, locations, products, and events mentioned in the data")

    with st.spinner("Extracting entities..."):
        entity_counts = advanced.extract_entities(df, text_column='title')

    if entity_counts is not None and len(entity_counts) > 0:
        # prepare data for viz
        entity_data = []
        for entity_type, entities in entity_counts.items():
            for entity, count in entities:
                entity_data.append({'Type': entity_type, 'Entity': entity, 'Count': count})

        entities_df = pd.DataFrame(entity_data)

        # entity type breakdown
        type_counts = entities_df.groupby('Type')['Count'].sum().reset_index()
        fig_entities = px.bar(
            type_counts,
            x='Type',
            y='Count',
            labels={'Type': 'Entity Type', 'Count': 'Total Mentions'},
            title="Entity Type Distribution",
            color='Type'
        )
        st.plotly_chart(fig_entities, use_container_width=True)

        # show top entities
        st.write("**Top Entities by Type:**")
        st.dataframe(entities_df, use_container_width=True)
    else:
        st.info("No entities detected. Install spaCy model with: `python -m spacy download en_core_web_sm`")

    # trending topics
    st.markdown("---")
    st.subheader("📊 Trending Topics")
    st.write("Discover the most important themes and keywords using TF-IDF analysis")

    with st.spinner("Analyzing trending topics..."):
        topics = advanced.detect_trending_topics(df, text_column='title', max_features=15)

    if topics is not None and len(topics) > 0:
        # convert to df
        topics_df = pd.DataFrame(topics, columns=['term', 'score'])

        fig_topics = px.bar(
            topics_df,
            x='score',
            y='term',
            orientation='h',
            labels={'score': 'Importance Score', 'term': 'Topic'},
            title="Top Trending Topics (TF-IDF)",
            color='score',
            color_continuous_scale='Viridis'
        )
        fig_topics.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_topics, use_container_width=True)
    else:
        st.info("Could not generate trending topics. Install scikit-learn with: `pip install scikit-learn`")

    # heatmap visualization
    st.markdown("---")
    st.subheader("🔥 Sentiment Heatmap")
    st.write("Visualize sentiment intensity across different times of day and dates")

    # figure out which timestamp column we have
    timestamp_col = None
    if data_type == "posts" and 'created_utc' in df.columns:
        timestamp_col = 'created_utc'
    elif data_type == "tweets" and 'created_at' in df.columns:
        timestamp_col = 'created_at'
    elif data_type == "youtube" and 'published_at' in df.columns:
        timestamp_col = 'published_at'
    elif 'published_at' in df.columns:
        timestamp_col = 'published_at'

    if timestamp_col:
        heatmap_data = advanced.create_sentiment_heatmap_data(df, timestamp_col)

        if heatmap_data is not None and not heatmap_data.empty:
            # convert to heatmap format
            fig_heatmap = px.imshow(
                heatmap_data.T,  # Transpose so dates are on y-axis
                labels=dict(x="Hour of Day", y="Date", color="Avg Sentiment"),
                x=[f"{h}:00" for h in heatmap_data.index],
                y=[str(d) for d in heatmap_data.columns],
                color_continuous_scale='RdYlGn',
                aspect="auto",
                title="Sentiment Heatmap by Time and Date"
            )
            fig_heatmap.update_xaxes(side="bottom")
            st.plotly_chart(fig_heatmap, use_container_width=True)
        else:
            st.info("Not enough temporal data for heatmap visualization")
    else:
        st.info("Timestamp data not available for this data source")

    # raw data
    st.markdown("---")
    st.subheader("📊 Raw Data")

    # pick which columns to show based on data source
    if data_type == "posts":
        display_cols = ['title', 'sentiment_label', 'sentiment_compound', 'score', 'num_comments', 'subreddit', 'created_utc']
    elif data_type == "tweets":
        display_cols = ['title', 'sentiment_label', 'sentiment_compound', 'author', 'username', 'likes', 'retweets', 'created_at']
    elif data_type == "youtube":
        display_cols = ['title', 'sentiment_label', 'sentiment_compound', 'author', 'likes', 'published_at']
    else:
        display_cols = ['title', 'sentiment_label', 'sentiment_compound', 'source', 'published_at']

    available_cols = [col for col in display_cols if col in df.columns]
    st.dataframe(df[available_cols], use_container_width=True)

    # export buttons
    col1, col2 = st.columns(2)

    with col1:
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Data as CSV",
            data=csv,
            file_name=f"sentiment_analysis_{query}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

    with col2:
        # generate and download PDF
        pdf_bytes = advanced.generate_pdf_report(df, stats, query, data_type)
        if pdf_bytes:
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"sentiment_report_{query}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
            )
        else:
            st.button("📄 Download PDF Report", disabled=True, help="PDF generation unavailable")
else:
    # welcome message
    st.info("👈 Configure your analysis in the sidebar and click 'Fetch & Analyze' to get started!")

    st.markdown("""
    ### Welcome to the Sentiment Analysis Dashboard!

    This dashboard allows you to:
    - 🔍 Analyze sentiment from Reddit posts, YouTube comments, Twitter, or news articles
    - 📊 Visualize sentiment distribution with interactive charts
    - ⏱️ Track sentiment trends over time
    - ☁️ Generate word clouds for different sentiment categories
    - 📥 Export results to CSV and PDF

    **🚀 Advanced Features:**
    - 🔍 **Entity Recognition** - Identify people, organizations, and places
    - 📊 **Trending Topics** - Discover key themes using TF-IDF
    - 🔥 **Sentiment Heatmap** - Visualize sentiment patterns over time
    - 🤖 **AI Summaries** - Get Claude-powered executive summaries
    - ⚖️ **Model Comparison** - Compare VADER with BERT transformer model

    **Quick Start:**
    1. Select a data source (Reddit is recommended - no API key needed!)
    2. Enter your search topic or subreddit name
    3. Click "Fetch & Analyze" to see results

    **Examples to try:**
    - Reddit Search: "climate change", "electric vehicles", "chatgpt"
    - Subreddit: "technology", "worldnews", "movies"
    - YouTube: "iPhone review", "Tesla Model 3", "ChatGPT tutorial" (requires API key)
    - Twitter: "machine learning", "cryptocurrency", "space exploration" (requires API key)
    - News: "artificial intelligence", "climate summit", "tech industry"

    **Getting API Keys (Free):**
    - YouTube: Get API key at [Google Cloud Console](https://console.cloud.google.com)
    - Twitter: Get Bearer Token at [developer.twitter.com](https://developer.twitter.com)
    - NewsAPI: Get API key at [newsapi.org](https://newsapi.org)
    - Claude (for AI summaries): Get API key at [console.anthropic.com](https://console.anthropic.com/settings/keys)
    """)

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>Built with Streamlit | Powered by VADER Sentiment Analysis</div>",
    unsafe_allow_html=True
)
