#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Insider Trading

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
# Every column is a percentile rank among the companies of the same week.

# In[2]:


df_insider = sov.data("insider/flow_prediction", start_date="2022-01-01")

# In[3]:


df_insider

# In[4]:


df_insider = sov.data("insider/trading", frequency="difference")

# In[5]:


df_insider.sort_values("market_impact")

# In[6]:


df_insider = sov.data("insider/trading"); df_insider.sort_values("flow_prediction")

# In[ ]:


# This chart is interactive: run the cell to see it.
sov.plot("insider", chart_type="prediction")

# This chart is interactive: run the cell to see it. Double click on a line or legend below the plot to isolate a series

# In[ ]:


sov.plot("insider", chart_type="flows")

# Features and Predicted Flow Patterns

# In[7]:


sov.plot("insider", chart_type="percentile", ticker="AAPL")
