#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Segmentation Notebook

# In[1]:


## To check
import sovai as sov
sov.token_auth(token="visit https://sov.ai/profile for your token")

# #### Change Point Detection

# In[2]:


df_accounting = sov.data("accounting/weekly", tickers=["AAPL", "MSFT", "AMZN"], start_date="2020-01-01")

# In[3]:


df_accounting

# In[4]:


df_change = df_accounting.change_point(method='data', feature="book_equity_value"); df_change.tail(10)

# In[5]:


df_change.attrs['stats']

# In[6]:


# This chart is interactive: run the cell to see it.
df_accounting.change_point(method='plot')

# ### Regime Change

# In[7]:


rc_result = df_accounting.regime_change(method="data", ticker="AAPL", feature="total_revenue"); rc_result.tail(10)

# In[8]:


rc_result.attrs['stats']

# In[9]:


# This chart is interactive: run the cell to see it.
df_accounting.regime_change(method="plot", ticker="AAPL", feature="total_revenue")


# ### Comprehensive Regime

# In[10]:


pca_rc_result = df_accounting.pca_regime_change(method="data", ticker="AAPL"); pca_rc_result.tail()

# In[11]:


pca_rc_result.attrs['stats']

# In[12]:


# This chart is interactive: run the cell to see it.
df_accounting.pca_regime_change(method="plot", ticker="AAPL")
