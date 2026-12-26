#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Business, Political, and Market Risk (Turing Risk)

# Each value shows where a series stood that day in its own history up to that day. The figures are mostly today's revised ones. Use the total from January 1992 on, because before that it rests on few inputs.

# **All Risks**

# In[1]:


import sovai as sov
sov.token_auth(token="visit https://sov.ai/profile for your token")

# In[2]:


df_risks = sov.data("risks",  purge_cache=True); df_risks.tail()

# In[3]:


# sov.data("risks/plot/turing_risk_plot", plot=True)

# In[4]:


df_risks = sov.data("risks", start_date="1992-01-01"); df_risks.tail()

# In[5]:


df_risks[["MARKET_RISK","BUSINESS_RISK","POLITICAL_RISK","TURING_RISK"]].tail(15400).plot()

# In[6]:


df_risks[["RECESSION_6","RECESSION_12","RECESSION_24"]].tail(1000).plot()

# **Business Risks**

# In[7]:


df_business = sov.data("risks/business"); df_business.tail()

# **Political Risks**

# In[8]:


df_political = sov.data("risks/politics"); df_political.tail()

# **Market Risks**

# In[9]:


df_market = sov.data("risks/market"); df_market.tail()

# **Computations**

# In[10]:


df_risks_agg = sov.compute('risk-aggregates', df=df_risks); df_risks_agg.tail()

# In[11]:


df_risks_agg.plot_line("MANUFACTURING_SENTIMENT")

# In[12]:


df_risks.plot_line("TURING_RISK")
