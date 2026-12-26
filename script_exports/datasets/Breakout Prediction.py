#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Breakout Prediction

# You can run the following commands to retrieve data using `sov.data`:
# 
# To fetch the **latest data** for a specific query:
# 
# ```python
# sov.data("query")
# ```
# 
# To fetch the **full historical data** for a specific query:
# 
# ```python
# sov.data("query", full_history=True)
# ```
# 
# To fetch the **full data** multiple **tickers** or identifiers like **cusip** and **openfigi**:
# 
# ```python
# sov.data("query", tickers=["AAPL", "594918104", "BBG001S5N8T1"])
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

# ### Grab the latest predictions

# In[2]:


df_breakout = sov.data("breakout"); df_breakout

# Let's sort the latest data by slope. The score sums up a share's own price history and is close to a ranking by low volatility. `target` and `future_returns` are empty until the outcome is known, 56 trading days later.

# In[3]:


df_breakout.sort_values("slope")

# It is sometimes advised to remove the top and bottom 1% of the data as they could be related to noise or firms with no liquidity. 

# In[4]:


df_breakout = df_breakout[(df_breakout["prediction"] > df_breakout["prediction"].quantile(0.01)) & (df_breakout["prediction"] < df_breakout["prediction"].quantile(0.99))]

# In[5]:


df_breakout

# Let's plot a simple prediction over time.

# Let's also add the band around the score. It is wide: do not read it as a trading signal.

# In[6]:


df_msft = sov.data("breakout", start_date="2025-01-01")

# In[7]:


df_msft = sov.data("breakout", tickers=["MSFT"])

# In[8]:


import sovai as sov

sov.token_auth(token="visit https://sov.ai/profile for your token")
sov.plot("breakout", chart_type="predictions", df=df_msft)

# In[9]:


# This chart is interactive: run the cell to see it.
sov.plot("breakout", chart_type="accuracy", df=df_msft)
