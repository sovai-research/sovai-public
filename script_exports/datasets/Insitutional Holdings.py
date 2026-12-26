#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Institutional Holdings

# In[1]:


import sovai as sov

sov.token_auth(token="visit https://sov.ai/profile for your token")

# #### Processed Dataset
# 
# `date` is the end of the quarter. `public_date` is the first day on which anyone could use the row, eight weeks later or more. In a backtest keep the rows whose `public_date` has come.

# In[2]:


df_institute = sov.data("institutional/trading", start_date="2004-04-30", tickers=["MSFT","TSLA", "AAPL","META","NFLX", "DDD"])

# In[3]:


df_known = df_institute[df_institute["public_date"] <= "2026-11-01"]
df_known.tail()

# #### Flow Prediction

# In[4]:


df_prediction = sov.data("institutional/flow_prediction", purge_cache=True)

# In[5]:


df_prediction

# In[6]:


df_prediction.sort_values("flow_prediction")

# In[7]:


df_prediction = sov.data("institutional/flow_prediction", frequency="difference")

# In[8]:


df_prediction.head()

# **Ranking Report:** Sort by Ascending to get low-flow prediction Stocks:

# In[9]:


sov.report("institutional/flow_prediction", report_type="ranking")

# #### Institutional Prediction Plot
# 
# ``Predicted Flows`` over time, by group. For the first round it takes around 2 mins to download and process the data. This chart is interactive: run the cell to see it. 

# In[10]:


sov.plot("institutional", chart_type="prediction")

# ### Advanced Study
# Let's take a look at the ``predicted flows`` and ``actual flows`` over time. For the first round it takes around **``2 mins``** to download and process the data. This chart is interactive: run the cell to see it.

# In[11]:


sov.plot("institutional", chart_type="flows")
