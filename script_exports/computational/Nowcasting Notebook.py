#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Nowcasting Data

# In[1]:


## To check
import sovai as sov
sov.token_auth(token="visit https://sov.ai/profile for your token")

# #### Processed Dataset

# In[2]:


df_accounting = sov.data("accounting/weekly", start_date="2024-01-01").select_stocks("mega")

# In[3]:


df_accounting.tail() 

# **Nowcasting** for a particular stock

# In[4]:


df_accounting.query("ticker == 'AAPL'").nowcast_data("accounts_receivable")

# **Nowcasting** for all stocks. The values for old dates are the model's fit, not forecasts that were made then. The rows after the newest date are forecasts, four years ahead.

# In[5]:


df_accounting.nowcast_data("accounts_receivable")

# In[6]:


# This chart is interactive: run the cell to see it.
df_accounting.nowcast_plot("total_revenue")
