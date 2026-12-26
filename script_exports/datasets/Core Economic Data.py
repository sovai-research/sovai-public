#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Core Economic Data

# In[1]:


import sovai as sov
sov.token_auth(token="visit https://sov.ai/profile for your token")

# #### Processed Dataset
# 
# The figures are today's revised ones, not those known in that month. Gaps are filled from earlier months.

# In[2]:


df_macro = sov.data("macro/features")

# In[3]:


df_macro

# In[4]:


df_macro
