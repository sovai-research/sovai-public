#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Short Data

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
import pandas as pd

sov.token_auth(token="visit https://sov.ai/profile for your token")

df_short_vol_hist = sov.data("short/volume", full_history=True)

# In[2]:


df_short_vol_hist

# ### Short Interest & Overshorted

# In[3]:


df_short = sov.data("short/over_shorted", tickers=["AAPL", "MSFT"])

# In[4]:


df_short.get_latest()

# **Latest Data Full:**

# In[5]:


df_short_all = sov.data("short/over_shorted")

# In[6]:


df_short_all.sort_values("over_shorted")

# ### Short Volume

# In[7]:


df_short_volume = sov.data("short/volume", tickers=["AAPL","AMZN", "META", "MSFT"])

# In[8]:


df_short_volume

# In[9]:


df_short_volume.plot_line("short_volume")
