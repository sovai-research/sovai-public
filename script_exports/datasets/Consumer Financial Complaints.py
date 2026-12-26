#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Consumer Financial Complaint

# In[1]:


import sovai as sov

sov.token_auth(token="visit https://sov.ai/profile for your token")

# In[2]:


df_complaints = sov.data("complaints/public", tickers=["WFC"]); df_complaints.tail()

# In[3]:


import pandas as pd
import plotly.express as px

# Assuming your DataFrame is named 'wells_df'
# Convert 'date_received' column to datetime if not already

df_complaints = df_complaints.reset_index()

wells_df = df_complaints[df_complaints["ticker"]=="WFC"].copy()

wells_df['date'] = pd.to_datetime(wells_df['date'])

# Resample the data by month and calculate the mean of 'total_risk_rating' (blank before 2013)
# Each year has its own model, so the level steps on 1 January: compare companies on one date, not one company over the years
monthly_data = wells_df.resample('ME', on='date')['total_risk_rating'].mean().dropna().reset_index()

# Create the line plot using Plotly Express
fig = px.line(monthly_data, x='date', y='total_risk_rating', title='Monthly Mean Total Risk')

# Update the axis labels
fig.update_xaxes(title='Date')
fig.update_yaxes(title='Mean Total Risk')

# Show the plot
fig.show()

# In[4]:


df_complaints = sov.data("complaints/public"); df_complaints.tail()
