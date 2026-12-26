#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Financial Ratios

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

# #### Standard Ratios

# In[2]:


df_ratios = sov.data("ratios/normal", tickers=["TSLA", "META","MSFT"], start_date="2024-02-20"); df_ratios.tail()

# In[3]:


df_ratios = sov.data("ratios/relative", tickers=["TSLA", "META","MSFT"], start_date="2024-02-20"); df_ratios.tail()

# In[4]:


df_ratios

# In[5]:


df_summary = sov.data("ratios/relative",  tickers=["AAPL", "TSLA"], purge_cache=True)

# In[6]:


df_summary

# In[7]:


df_summary

# In[8]:


df_summary.filter(["market_cap > 10b", "debt_ratio < 0.5"])

# In[9]:


df_summary

# In[10]:


df_ratios = sov.data("ratios/normal", tickers=["TSLA", "META"]); df_ratios.tail()

# In[11]:


df_ratios.get_latest()

# #### Relative Ratios

# In[12]:


df_percentile = sov.data("ratios/relative", start_date="2018-01-01", tickers=["TSLA", "META"])

# In[13]:


df_summary.head()

# In[14]:


df_summary = sov.data("ratios/relative", frequency="latest")

# #### Vizualising Ratios
# 
# These charts are interactive: run the cells to see them.

# In[15]:


import sovai as sov
sov.plot("ratios", chart_type="benchmark")

# In[16]:


sov.plot("ratios", chart_type="relative")
