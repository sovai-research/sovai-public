#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# In[1]:


# The search needs a program of its own: !pip install 'edgar-tool>=2'

# In[2]:


import sovai as sov

sov.token_auth(token="visit https://sov.ai/profile for your token")

# In[3]:


sov.sec_search("CFO Resignation")

# In[4]:


import glob, os
import pandas as pd

# The newest search that you ran with the Search button above
files = glob.glob("edgar_search_results/*.csv")
if files:
    df = pd.read_csv(max(files, key=os.path.getmtime))

# In[5]:


if files:
    display(df.head())

# Let's explore some filings. The SEC wants to know who downloads them: put in your name and email.

# In[6]:


import os
os.environ["EDGAR_IDENTITY"] = "Your Name your.email@company.com"
nflx_filing = sov.sec_filing("NFLX", "10-Q", "2022-06-06")

# In[7]:


nflx_filing.report

# In[8]:


nflx_filing.balance_sheet

# In[9]:


nflx_filing.income_statement

# In[10]:


nflx_filing.cash_flow_statement

# In[11]:


nflx_filing.sampled_facts

# In[12]:


# This chart is interactive: run the cell to see it.
nflx_filing.plot_facts
