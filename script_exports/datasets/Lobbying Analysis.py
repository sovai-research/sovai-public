#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Lobbying Analysis

# In[1]:


import sovai as sov
sov.token_auth(token="visit https://sov.ai/profile for your token")

# In[2]:


import sovai as sov
import pandas as pd
import numpy as np
import ast
import datetime

sov.token_auth(token="visit https://sov.ai/profile for your token")

# Without a date: the newest day
df_lobbying = sov.data("lobbying",verbose=False)

df_lobbying


# #### Processed Dataset
# 
# One row per report, dated on the day it was posted and became public. `quarter` is the period it covers. `PRIVATE` stands for every client that is not linked to a listed company.

# In[3]:


df_lobbying = sov.data("lobbying", tickers=["PRIVATE"], start_date="2026-10-01", purge_cache=True)

# In[4]:


df_lobbying

# In[5]:


%%time
df_lobbying = sov.data("lobbying", tickers=["WFC","EXPGF","AAPL"], purge_cache=True)

# In[6]:


df_lobbying.sort_values("date")

# #### Adding up amounts
# 
# A plain sum of `spend` counts money twice. An amended report stands next to the one it replaces, and lobbying firms report as income the same fees that the company has in its own report. `counts_until` marks these rows: add only those where it is blank.
# 
# A blank `spend` means "less than $5,000": the filer ticked a box instead of giving an amount. `reported` is the sum of the stated amounts, `at_most` adds $5,000 for each blank. It is still an estimate, because filers round to the nearest $10,000. For a backtest see [How to add up amounts](https://docs.sov.ai/realtime-datasets/equity-datasets/lobbying-data#how-to-add-up-amounts).

# In[7]:


df = sov.data("lobbying", tickers=["WFC", "MSFT", "PFE"], start_date="2023-01-01").reset_index()

df = df[df["counts_until"].isna()]          # leave out what was replaced or is counted elsewhere
spend = df.groupby(["ticker", "quarter"])["spend"].agg(
    reported="sum", blanks=lambda x: x.isna().sum())
spend["at_most"] = spend["reported"] + 5000 * spend["blanks"]
spend.loc[spend.index.get_level_values("quarter") >= "2023-Q1"]  # reports on earlier quarters are not all posted since 2023
