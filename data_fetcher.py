import requests
import pandas as pd
from datetime import datetime
import time

class RedditFetcher:
    """Fetch posts from Reddit without authentication using the JSON API"""

    def __init__(self):
        self.base_url = "https://www.reddit.com"
        self.headers = {'User-Agent': 'SentimentAnalysisBot/1.0'}

    def fetch_posts(self, query, limit=100):
        """
        Fetch posts from Reddit search

        Args:
            query: Search term
            limit: Number of posts to fetch (max 100 per request)

        Returns:
            DataFrame with posts
        """
        posts_data = []

        try:
            # search across all subreddits
            url = f"{self.base_url}/search.json"
            params = {
                'q': query,
                'limit': min(limit, 100),
                'sort': 'new',
                't': 'week'  # last week's posts
            }

            response = requests.get(url, headers=self.headers, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            if 'data' in data and 'children' in data['data']:
                for post in data['data']['children']:
                    post_data = post['data']
                    posts_data.append({
                        'title': post_data.get('title', ''),
                        'text': post_data.get('selftext', ''),
                        'score': post_data.get('score', 0),
                        'num_comments': post_data.get('num_comments', 0),
                        'created_utc': datetime.fromtimestamp(post_data.get('created_utc', 0)),
                        'subreddit': post_data.get('subreddit', ''),
                        'url': f"https://reddit.com{post_data.get('permalink', '')}"
                    })

            # be nice to reddit's servers
            time.sleep(1)

        except Exception as e:
            print(f"Error fetching from Reddit: {e}")

        return pd.DataFrame(posts_data)

    def fetch_from_subreddit(self, subreddit, limit=100):
        """
        Fetch recent posts from a specific subreddit

        Args:
            subreddit: Subreddit name
            limit: Number of posts to fetch

        Returns:
            DataFrame with posts
        """
        posts_data = []

        try:
            url = f"{self.base_url}/r/{subreddit}/new.json"
            params = {'limit': min(limit, 100)}

            response = requests.get(url, headers=self.headers, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            if 'data' in data and 'children' in data['data']:
                for post in data['data']['children']:
                    post_data = post['data']
                    posts_data.append({
                        'title': post_data.get('title', ''),
                        'text': post_data.get('selftext', ''),
                        'score': post_data.get('score', 0),
                        'num_comments': post_data.get('num_comments', 0),
                        'created_utc': datetime.fromtimestamp(post_data.get('created_utc', 0)),
                        'subreddit': post_data.get('subreddit', ''),
                        'url': f"https://reddit.com{post_data.get('permalink', '')}"
                    })

            time.sleep(1)

        except Exception as e:
            print(f"Error fetching from subreddit: {e}")

        return pd.DataFrame(posts_data)


class NewsAPIFetcher:
    """Fetch news articles from NewsAPI (requires free API key)"""

    def __init__(self, api_key=None):
        self.api_key = api_key
        self.base_url = "https://newsapi.org/v2/everything"

    def fetch_articles(self, query, limit=100):
        """
        Fetch news articles about a topic

        Args:
            query: Search query
            limit: Number of articles to fetch (max 100 for free tier)

        Returns:
            DataFrame with articles
        """
        if not self.api_key:
            return pd.DataFrame()

        articles_data = []

        try:
            params = {
                'q': query,
                'apiKey': self.api_key,
                'pageSize': min(limit, 100),
                'sortBy': 'publishedAt',
                'language': 'en'
            }

            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            if data.get('status') == 'ok' and 'articles' in data:
                for article in data['articles']:
                    articles_data.append({
                        'title': article.get('title', ''),
                        'text': article.get('description', ''),
                        'source': article.get('source', {}).get('name', ''),
                        'published_at': pd.to_datetime(article.get('publishedAt', '')),
                        'url': article.get('url', '')
                    })

        except Exception as e:
            print(f"Error fetching from NewsAPI: {e}")

        return pd.DataFrame(articles_data)


class TwitterFetcher:
    """Fetch tweets from Twitter using API v2 (requires Bearer Token)"""

    def __init__(self, bearer_token=None):
        self.bearer_token = bearer_token
        self.base_url = "https://api.twitter.com/2/tweets/search/recent"
        self.headers = {
            'Authorization': f'Bearer {bearer_token}' if bearer_token else '',
            'User-Agent': 'SentimentAnalysisBot/1.0'
        }

    def fetch_tweets(self, query, limit=100):
        """
        Fetch recent tweets about a topic

        Args:
            query: Search query (supports Twitter search operators)
            limit: Number of tweets to fetch (max 100 per request for free tier)

        Returns:
            DataFrame with tweets
        """
        if not self.bearer_token:
            print("Twitter Bearer Token is required")
            return pd.DataFrame()

        tweets_data = []

        try:
            # API v2 params
            params = {
                'query': f"{query} -is:retweet lang:en",  # no retweets, english only
                'max_results': min(limit, 100),
                'tweet.fields': 'created_at,public_metrics,author_id',
                'expansions': 'author_id',
                'user.fields': 'username,name'
            }

            response = requests.get(self.base_url, headers=self.headers, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            # grab user info for later
            users = {}
            if 'includes' in data and 'users' in data['includes']:
                for user in data['includes']['users']:
                    users[user['id']] = {
                        'username': user.get('username', ''),
                        'name': user.get('name', '')
                    }

            # process tweets
            if 'data' in data:
                for tweet in data['data']:
                    author_id = tweet.get('author_id', '')
                    author_info = users.get(author_id, {'username': 'unknown', 'name': 'Unknown'})

                    metrics = tweet.get('public_metrics', {})

                    tweets_data.append({
                        'title': tweet.get('text', ''),
                        'text': '',  # Twitter doesn't have separate title/text
                        'author': author_info.get('name', ''),
                        'username': author_info.get('username', ''),
                        'likes': metrics.get('like_count', 0),
                        'retweets': metrics.get('retweet_count', 0),
                        'replies': metrics.get('reply_count', 0),
                        'created_at': pd.to_datetime(tweet.get('created_at', '')),
                        'url': f"https://twitter.com/{author_info.get('username', 'i')}/status/{tweet.get('id', '')}"
                    })

            time.sleep(1)

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                print("Twitter API authentication failed. Please check your Bearer Token.")
            elif e.response.status_code == 429:
                print("Twitter API rate limit reached. Please wait before making more requests.")
            else:
                print(f"Error fetching from Twitter: {e}")
        except Exception as e:
            print(f"Error fetching from Twitter: {e}")

        return pd.DataFrame(tweets_data)


class YouTubeFetcher:
    """Fetch comments from YouTube videos using YouTube Data API v3"""

    def __init__(self, api_key=None):
        self.api_key = api_key
        self.search_url = "https://www.googleapis.com/youtube/v3/search"
        self.comments_url = "https://www.googleapis.com/youtube/v3/commentThreads"

    def fetch_comments(self, query, limit=100):
        """
        Fetch comments from YouTube videos related to a search query

        Args:
            query: Search query to find relevant videos
            limit: Number of comments to fetch (max 100)

        Returns:
            DataFrame with comments
        """
        if not self.api_key:
            print("YouTube API key is required")
            return pd.DataFrame()

        comments_data = []

        try:
            # step 1: find videos
            search_params = {
                'part': 'id',
                'q': query,
                'type': 'video',
                'maxResults': 5,  # top 5 videos
                'order': 'relevance',
                'key': self.api_key
            }

            search_response = requests.get(self.search_url, params=search_params, timeout=10)
            search_response.raise_for_status()
            search_data = search_response.json()

            if 'items' not in search_data or len(search_data['items']) == 0:
                print("No videos found for the query")
                return pd.DataFrame()

            # step 2: grab comments from each video
            comments_per_video = max(limit // len(search_data['items']), 20)

            for video in search_data['items']:
                video_id = video['id']['videoId']

                # get comments from this video
                comments_params = {
                    'part': 'snippet',
                    'videoId': video_id,
                    'maxResults': min(comments_per_video, 100),
                    'order': 'relevance',
                    'textFormat': 'plainText',
                    'key': self.api_key
                }

                try:
                    comments_response = requests.get(self.comments_url, params=comments_params, timeout=10)
                    comments_response.raise_for_status()
                    comments_json = comments_response.json()

                    if 'items' in comments_json:
                        for item in comments_json['items']:
                            comment = item['snippet']['topLevelComment']['snippet']

                            comments_data.append({
                                'title': comment.get('textDisplay', ''),
                                'text': '',  # comments don't have separate title/text
                                'author': comment.get('authorDisplayName', ''),
                                'likes': comment.get('likeCount', 0),
                                'published_at': pd.to_datetime(comment.get('publishedAt', '')),
                                'video_id': video_id,
                                'url': f"https://www.youtube.com/watch?v={video_id}"
                            })

                            # bail if we hit the limit
                            if len(comments_data) >= limit:
                                break

                except requests.exceptions.HTTPError as e:
                    # some videos have comments disabled
                    if e.response.status_code == 403:
                        continue
                    else:
                        print(f"Error fetching comments for video {video_id}: {e}")

                if len(comments_data) >= limit:
                    break

                time.sleep(0.5)  # don't spam the API

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 403:
                print("YouTube API authentication failed or quota exceeded. Please check your API key.")
            elif e.response.status_code == 400:
                print("Invalid request. Please check your search query.")
            else:
                print(f"Error fetching from YouTube: {e}")
        except Exception as e:
            print(f"Error fetching from YouTube: {e}")

        return pd.DataFrame(comments_data)
