#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## News Stream

# You can run the following commands to retrieve data (`df`) using `sov.data`:
# 
# To fetch the **latest data** for a specific query:
# 
# ```python
# df = sov.data("query")
# ```
# 
# To fetch the **full historical data** for a specific query:
# 
# ```python
# df = sov.data("query", full_history=True)
# ```
# 
# To fetch the **full data** multiple **tickers** or identifiers like **cusip** and **openfigi**:
# 
# ```python
# df = sov.data("query", tickers=["AAPL", "594918104", "BBG001S5N8T1"])
# ```
# 
# To filter **any dataframe** just write some queries:
# 
# ```python
# df.filter(["market_cap > 10b", "debt_ratio < 0.5"])
# ```
# 

# In[1]:


import sovai as sov
sov.token_auth(token="visit https://sov.ai/profile for your token")

# #### Processed Dataset
# 
# The source of the news changes on 1 January 2019, so compare days within one source. From then on `sentiment` is calculated from `tone`.

# In[2]:


df_news = sov.data("news/daily", tickers=["MSFT","TSLA", "AAPL","NVDA"], start_date="2019-01-01"); df_news.tail()

# In[3]:


df_news.ticker("NVDA").plot_line("sentiment")

# In[4]:


df_news.ticker("NVDA").plot_line("tone")

# In[5]:


df_news.ticker("NVDA").plot_line("activeness")

# In[6]:


df_news.ticker("NVDA").plot_line("associated_people")

# In[7]:


df_sentiment = sov.data("news/sentiment")

# In[8]:


df_sentiment.sort_values("sentiment")

# In[9]:


df_tone = sov.data("news/tone")

# In[10]:


df_tone.sort_values("tone")

# In[11]:


sov.data("news/daily", tickers=["MSFT"])

# ### Time Series Topic Modelling

# In[12]:


df_sentiment = sov.data("news/sentiment_score", full_history=True)

# In[13]:


df_sentiment

# In[14]:


df_polarity = sov.data("news/polarity_score", full_history=True)

# In[15]:


df_probability = sov.data("news/topic_probability", full_history=True)

# #### Environmental Sustainability (Rolling Sentiment Score)

# In[16]:


import plotly.io as pio
# pio.renderers.default = "colab"

df_sentiment.query("calculation == 'sentiment_score_median'")["environmental_sustainability"].rolling(7).mean().plot()

# In[17]:


import plotly.io as pio
# pio.renderers.default = "colab"

df_sentiment.query("calculation == 'sentiment_score_mean'")["environmental_sustainability"].rolling(7).mean().plot()

# #### Interest Rate (Rolling Mean Sentiment Score)

# In[18]:


df_sentiment.query("calculation == 'sentiment_score_mean'")["interest_rates"].rolling(7).mean().tail(365).plot()

# In[19]:


# This chart is interactive: run the cell to see it.
sov.plot("news", chart_type="analysis")

# #### Percentile Creations

# In[20]:


import pandas as pd

# Select the numeric columns (excluding the calculation column)
numeric_columns = df_polarity.select_dtypes(include='number').columns

df_polarity_percentile = df_polarity.copy()
# Calculate the percentile for the numeric columns
df_polarity_percentile[numeric_columns] = df_polarity_percentile.groupby("calculation")[numeric_columns].rank(pct=True).rank(axis=1,pct=True) * 100
 
df_polarity_percentile

# ### Another Exploration

# In[21]:


import pandas as pd

df_news = sov.data("news/daily", tickers=["TSLA"]); df_news.tail()

# Reset index to manipulate the datetime
df_news = df_news.reset_index()

# Convert 'datetime' to datetime and extract date without time
df_news['date'] = pd.to_datetime(df_news['date']).dt.normalize()

# Set the MultiIndex back with 'ticker' and 'date'
df_news = df_news.set_index(['ticker', 'date'])


# In[22]:


# Function to resample per ticker
def resample_price(df):
    # Ensure the index is sorted
    df = df.sort_index(level='date')
    
    # Determine the full date range per ticker
    all_dates = pd.date_range(start=df.index.get_level_values('date').min(),
                              end=df.index.get_level_values('date').max(),
                              freq='D')
    
    # Create a MultiIndex with all dates for the ticker
    ticker = df.index.get_level_values('ticker')[0]
    full_index = pd.MultiIndex.from_product([[ticker], all_dates],
                                           names=['ticker', 'date'])
    
    # Reindex the dataframe to include all dates
    df_full = df.reindex(full_index)
    
    # Forward fill missing 'closeadj' values
    df_full = df_full.ffill()
    
    return df_full

df_price = sov.data("market/closeadj",tickers=["TSLA"])

# Apply the resampling function to each ticker
df_price = df_price.groupby(level='ticker').apply(resample_price).reset_index(level=0, drop=True)

# In[23]:


# Apply the resampling function to each ticker
df_news = df_news.groupby(level='ticker').apply(resample_price).reset_index(level=0, drop=True)

# In[24]:


df_price = df_price.tail(90)

# In[25]:


df_price = df_price.droplevel(0)

# In[26]:


df_news = df_news.query("ticker =='TSLA'")

# In[27]:


df_news = df_news.droplevel(0)

# In[28]:


df_news = df_news[["sentiment","polarity"]].rolling(14).mean()

# In[29]:


df_price = df_price.merge(df_news, left_index=True, right_index=True,how="left")

# In[30]:


df_price = df_price[["closeadj","sentiment","polarity"]]

# In[31]:


import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# Normalize function
def normalize_to_price(series, price_series):
    price_min = price_series.min()
    price_max = price_series.max()
    series_normalized = ((series - series.min()) / (series.max() - series.min())) * (price_max - price_min) + price_min
    return series_normalized

# Normalize sentiment to price range
sentiment_norm = normalize_to_price(df_price['sentiment'], df_price['closeadj'])

# Create the figure
fig = go.Figure()

# Add sentiment line (will serve as outline)
fig.add_trace(go.Scatter(
    x=df_price.index,
    y=sentiment_norm,
    name='Sentiment',
    line=dict(color='gray', width=1),
    showlegend=False
))

# Add stock price line
fig.add_trace(go.Scatter(
    x=df_price.index,
    y=df_price['closeadj'],
    name='Stock Price',
    line=dict(color='black', width=2)
))

# Add blue sentiment overlay (above price)
fig.add_trace(go.Scatter(
    x=df_price.index,
    y=np.maximum(sentiment_norm, df_price['closeadj']),
    name='Sentiment Above',
    fill='tonexty',
    line=dict(color='blue', width=1),
    fillcolor='rgba(0,0,255,0.2)',
    hovertemplate='Date: %{x}<br>Sentiment: %{text:.3f}<extra></extra>',
    text=df_price['sentiment']
))

# Add red sentiment overlay (below price)
fig.add_trace(go.Scatter(
    x=df_price.index,
    y=np.minimum(sentiment_norm, df_price['closeadj']),
    name='Sentiment Below',
    fill='tonexty',
    line=dict(color='red', width=1),
    fillcolor='rgba(255,0,0,0.2)',
    hovertemplate='Date: %{x}<br>Sentiment: %{text:.3f}<extra></extra>',
    text=df_price['sentiment']
))

# Update layout with improved styling
fig.update_layout(
    title={
        'text': 'Stock Price with Sentiment Overlay',
        'y':0.95,
        'x':0.5,
        'xanchor': 'center',
        'yanchor': 'top',
        'font': dict(size=24)
    },
    xaxis_title='Date',
    yaxis_title='Price',
    showlegend=True,
    hovermode='x unified',
    template='plotly_white',
    legend={
        'yanchor':"top",
        'y':0.99,
        'xanchor':"left",
        'x':0.01,
        'bgcolor': 'rgba(255, 255, 255, 0.8)',
        'bordercolor': 'rgba(0, 0, 0, 0.3)',
        'borderwidth': 1
    },
    plot_bgcolor='white',
    paper_bgcolor='white',
    xaxis=dict(
        showgrid=True,
        gridwidth=1,
        gridcolor='rgba(0,0,0,0.1)'
    ),
    yaxis=dict(
        showgrid=True,
        gridwidth=1,
        gridcolor='rgba(0,0,0,0.1)'
    )
)

# Show the figure
fig.show()

# In[32]:


df_price

# In[33]:


df_news.tail()

# In[34]:


df_news

# In[35]:


df_price
