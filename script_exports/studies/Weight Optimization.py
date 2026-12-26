#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# In[1]:


# !pip install skfolio

# In[2]:


import sovai as sov

sov.token_auth(token="visit https://sov.ai/profile for your token")

# ### Data Preparation
# Let's prepare our dataset for weight optimization

# In[3]:


# The 100 largest companies in the first week of 2021: today's largest would be the winners
size = sov.data("ratios/normal", columns=["market_cap"], start_date="2021-01-01", end_date="2021-01-08")
largest = size["market_cap"].groupby("ticker").first().nlargest(100).index.tolist()

df_price = sov.data("market/closeadj", tickers=largest, start_date="2021-01-01", end_date="2026-12-18")

# From long to wide format

# In[4]:


df_returns = df_price.calculate_returns().dropna(axis=1,how="any")

# Companies whose prices end before December 2026 are left out

# In[5]:


df_returns.head(3)

# I only want to select the 25 companies that moved least with the others in 2021, the year before the first test day.

# In[6]:


feature_importance = df_returns.loc[:"2021-12-31"].importance()

# In[7]:


feature_importance.head(5)

# In[8]:


df_select = df_returns[feature_importance["feature"].tail(25)]

# ### Weight Optimization

# This step tests four portfolios: hierarchical risk parity (`HRP`), hierarchical equal risk contribution (`HERC`), nested clusters (`NCO`) and equal weights (`EQUAL`). Each is fitted on 252 days and tested on the 90 days after them. The figures show what the module prints. They are no evidence of skill. 

# In[9]:


portfolio = df_select.weight_optimization()

# 
# **Sharpe Ratio Distribution**
# `portfolio.sharpe_plot`
# The spread of the Sharpe ratio when the test days are put together in many ways. In most of them the model is also fitted on days after the test, so read it as a spread and not as a backtest.
# 

# In[10]:


portfolio.sharpe_plot

# 
# **Cumulative Returns Plot**
# `portfolio.return_plot`
# The cumulative return of each portfolio over the test days, not compounded.
# 

# In[11]:


portfolio.return_plot

# 
# **Overall Composition Plot**
# `portfolio.composition_plot`
# Illustrates the asset allocation of all strategies, allowing for a comparison of how different models allocate capital.
# 

# In[12]:


portfolio.composition_plot

# 
# **Best Performing Model**
# `portfolio.best_model`
# The portfolio with the highest Sharpe ratio over the test days. It is known only afterwards.
# 

# In[13]:


portfolio.best_model

# 
# **Performance Summary**
# `portfolio.performance_report`
# Provides a comprehensive summary of key performance metrics for all strategies, including returns, volatility, Sharpe ratio, and more.
# 

# In[14]:


portfolio.performance_report

# ### Best Model Analytics

# In[15]:


best_model = portfolio.best_model; best_model

# 
# **Cumulative Returns**
# `portfolio["model_name"].backtest_plot`
# Each line is one way to put the test days together. For the plain walk-forward test use `portfolio.return_plot`.
# 

# In[16]:


portfolio[best_model].backtest_plot

# 
# **Backtest Report**
# `portfolio["model_name"].backtest_report`
# Detailed performance statistics from the backtesting period for the specific model.
# 

# In[17]:


portfolio[best_model].backtest_report

# 
# **Rolling Sharpe Ratio**
# `portfolio["model_name"].sharpe_rolling_plot`
# Visualizes how the Sharpe ratio of the model changes over time, indicating consistency of performance.
# 

# In[18]:


portfolio[best_model].sharpe_rolling_plot

# 
# `portfolio["model_name"].composition_plot`
# Illustrates the asset allocation for the specific model.
# 

# In[19]:


portfolio[best_model].composition_plot

# 
# **Drawdown Contribution**
# `portfolio["model_name"].drawdown_contribution_plot`
# Shows which assets contribute most to the portfolio's drawdowns, helping identify risk sources.
# 

# In[20]:


portfolio[best_model].drawdown_contribution_plot

# 
# **Sharpe Ratio Contribution**
# `portfolio["model_name"].sharpe_contribution_plot`
# Indicates which assets contribute most to the portfolio's Sharpe ratio, highlighting return drivers.
# 

# In[21]:


portfolio[best_model].sharpe_contribution_plot

# 
# **Correlation Heatmap**
# `portfolio["model_name"].heatmap_plot`
# Displays the correlation structure of assets used in the model (not available for EQUAL).
# 

# In[22]:


portfolio[best_model].heatmap_plot

# 
# **Clustering Dendrogram**
# `portfolio["model_name"].cluster_plot`
# Visualizes the hierarchical clustering of assets used in the model (not available for EQUAL).
# 

# In[23]:


portfolio[best_model].cluster_plot

# 
# **Newest Allocation**
# `portfolio["model_name"].recommended_allocation`
# The model's weights for the next day, fitted on the last 252 days. No advice.
# 

# In[24]:


portfolio[best_model].recommended_allocation

# **Sharpe Ratio Distribution**
# `portfolio["model_name"].sharpe_dist_plot`
# The same spread for one model.
# 

# In[25]:


portfolio[best_model].sharpe_dist_plot

# 
# **Daily Weights**
# `portfolio["model_name"].daily_weights`
# Shows how the model's asset allocation changes day-by-day over the backtesting period.

# In[26]:


portfolio[best_model].daily_weights
