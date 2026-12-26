#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Corporate Risk Analysis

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

# ### **Overall Risk**
# 
# Every score is a place from 0 to 1 among the companies of the same week; high is risky. The combined scores are a summary, not a signal.

# The newest week

# In[2]:


df_risks = sov.data("corprisk/risks"); df_risks

# In[3]:


sov.data("corprisk/risks", tickers="AAPL", purge_cache=True)

# **Ranking Report:** Sort by Ascending to get low-risk Stocks:

# In[4]:


sov.report("corprisk/risks",report_type="ranking")

# In[5]:


sov.report("corprisk/risks",report_type="change")

# In[6]:


# This chart is interactive: run the cell to see it.
sov.plot("corprisk/risks", chart_type="line", df=sov.data("corprisk/risks", tickers=["TSLA", "AAPL", "MSFT", "BA"]))

# ### Component Risks
# **Accounting Risks**

# In[7]:


df_actg_risk = sov.data("corprisk/accounting", start_date="2026-01-01")

# If you loaded the data of all companies, you can still perform post-hoc filtering:

# In[8]:


df_actg_risk.ticker("AAPL")

# In[9]:


sov.report("corprisk/accounting",report_type="ranking")

# In[10]:


sov.report("corprisk/accounting",report_type="change")

# **Event Risks**

# In[11]:


df_events_risk = sov.data("corprisk/events", start_date="2026-01-01")

# In[12]:


sov.report("corprisk/events",report_type="ranking")

# In[13]:


df_events_risk.get_latest()

# **Misstatement Risk**
# 
# How far the numbers of a past quarter differ from what the company first reported. Most of it is ordinary re-reporting, not evidence of a misstatement.

# In[14]:


df_miss_risk = sov.data("corprisk/misstatements")

# In[15]:


df_miss_risk.query("ticker == 'AAPL'")

# **Prinicpal Component Risks**

# In[16]:


import pandas as pd
cols_remove = ["average","industry_adj_avg","seid"]
df_miss_risk = sov.data("corprisk/misstatements", start_date="2026-01-01")

add_all = pd.concat([df_miss_risk.drop(columns=cols_remove), df_events_risk.drop(columns=cols_remove), df_actg_risk.drop(columns=cols_remove)],axis=1).sort_index().groupby("ticker").ffill()


# In[17]:


pca_df = add_all.pca(n_components=4)

# In[18]:


pca_df.query("ticker == 'AAPL'")

# A look at some structural statistical risks.

# In[19]:


pca_df.groupby('date').median().plot()

# In[20]:


last_month_pca = pca_df.loc[pca_df.index.get_level_values('date') == pca_df.index.get_level_values('date').max()]; last_month_pca.head()

# In[21]:


last_month_pca.sort_values("component_3")
