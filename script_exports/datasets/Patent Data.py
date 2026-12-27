#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ### Patent Data
# 
# Documents of the US patent office, one row each, matched to companies. `PRIVATE` in place of a ticker means an organisation that we linked to no listed company. `patents/applications` has the published applications and `patents/grants` the granted patents. `date` is the day the office published the application or granted the patent, and the document is public from that day.
# 
# The full text, `description`, is left out because it is most of the data. You get it by naming it in `columns=`.
# 
# Some subsidiaries that a company bought later stand under today's owner for the earlier years too, for example Sprint under T-Mobile. Applications that name no organisation are left out, so count patents over time with `patents/grants`.

# In[1]:


import polars as pl

# In[2]:


import sovai as sov
import pandas as pd

sov.token_auth(token="visit https://sov.ai/profile for your token")

# In[3]:


df_apps = sov.data("patents/applications", tickers=["AMZN"], start_date="2024-03-01", purge_cache=True)

# In[4]:


df_apps

# In[5]:


# Every company: ask for a few weeks at a time, the table is large
df_apps = sov.data("patents/applications",  start_date = "2026-12-01",  purge_cache=True)

# In[6]:


df_apps.head()

# #### Granted patents
# 
# `grant_length` is the term in years that the document states. It is not an expiry date. Only design patents state a term, 14 or 15 years, and it is blank on all others. Until 26 December 2026 the blanks held 20 years, which we had filled in.

# In[7]:


df_grants = sov.data("patents/grants", tickers=["AMZN"], start_date="2024-03-01")

# In[8]:


df_grants

# In[9]:


# How many patents of each type state a term, and how many do not
df_grants.groupby("app_type")["grant_length"].agg(stated="count", blank=lambda x: x.isna().sum())
