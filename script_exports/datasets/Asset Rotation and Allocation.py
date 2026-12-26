#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Asset Rotation & Allocation

# Monthly weights and scores for five asset classes. The last 96 months are forecasts, which can change a lot from one run to the next. In our test the past weights earned no more than equal weights, once the house prices inside `real_estate` are left out.

# **All Weights and Scores**

# In[1]:


import sovai as sov
sov.token_auth(token="visit https://sov.ai/profile for your token")

## addition

# In[2]:


df_allocate = sov.data("allocation/all"); df_allocate

# In[3]:


df_past = sov.data("allocation/past"); df_past 

# In[4]:


df_future = sov.data("allocation/future"); df_future

# In[5]:


df_returns = sov.data("allocation/returns"); df_returns

# In[6]:


sov.plot("allocation", "line")

# In[7]:


sov.plot("allocation", "stacked")
