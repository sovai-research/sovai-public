#!/usr/bin/env python
# coding: utf-8

# In[ ]:


!pip install uv && uv pip install sovai['full'] --system > output.log 2>&1

# ## Government Spending
# 
# US federal contracts since 1 October 2007, from USAspending.gov, each linked to the company that received it. Grants and loans are not included.
# 
# - `spending/transactions` has every contract action. Use it for amounts, and keep the negative ones: they are money taken back.
# - `spending/awards` has one row per contract, in its latest state. `potential_total_value_of_award` is a ceiling and not money spent, so do not add it up.
# - `spending/entities` lists the recipients linked to a company, without dates. The other five tables have one row per contract and fiscal year.
# 
# `date` is the day of the contract action, not the day it became public. The Defense Department publishes 90 days late, so the newest three months are too low.
# 
# `owner_basis` says how the company was found: `dated` from a record that it owned the recipient on that day, `name` from the recipient's name alone, so an old row can stand under a later owner, `parent` from the parent that the government reports.
# 
# Ask by ticker: that gives the whole group. `seids=` gives one legal entity.

# In[1]:


import sovai as sov
sov.token_auth(token="visit https://sov.ai/profile for your token")

# #### Processed Dataset

# In[2]:


df_awards = sov.data("spending/awards",  tickers=["MSFT","PFE","TSLA"], full_history=True, purge_cache=True)

# In[3]:


df_awards.head()

# In[4]:


df_contracts = sov.data("spending/contracts", tickers=["AAPL","MSFT","PFE"], start_date="2017-11-20", purge_cache=True)

# In[5]:


df_contracts

# In[6]:


df_transactions = sov.data("spending/transactions", tickers=["MSFT","PFE","TSLA"], full_history=True, purge_cache=True)

# In[7]:


df_transactions

# In[8]:


df_product = sov.data("spending/product", tickers=["MSFT","TSLA"], full_history=True)


# In[9]:


df_product.head()

# In[10]:


df_entities = sov.data("spending/entities", tickers=["MSFT","TSLA"])

# In[11]:


df_entities.tail()

# In[12]:


df_location = sov.data("spending/location", tickers=["MSFT","TSLA"], full_history=True)

# In[13]:


df_location.tail()

# In[14]:


df_competition = sov.data("spending/competition", tickers=["MSFT","TSLA"], full_history=True)


# In[15]:


df_competition.head()

# In[16]:


# Pay of a recipient's five best-paid officers. Few recipients report it. The table has their names too
df_compensation = sov.data("spending/compensation", tickers=["LDOS"], full_history=True,
                           columns=["recipient_name", "highly_compensated_officer_1_amount", "highly_compensated_officer_2_amount", "owner_basis"])

# In[17]:


df_compensation.dropna(subset=["highly_compensated_officer_1_amount"]).tail()

# In[18]:


import pandas as pd
import plotly.express as px
import ipywidgets as widgets
from IPython.display import display, clear_output

def create_interactive_plots(df_filtered):
    # Create a dropdown widget for ticker selection, defaulting to TSLA
    ticker_dropdown = widgets.Dropdown(
        options=df_filtered['ticker'].unique(),
        value='TSLA' if 'TSLA' in df_filtered['ticker'].unique() else df_filtered['ticker'].unique()[0],
        description='Ticker:',
    )

    # Create a dropdown widget for plot selection
    plot_dropdown = widgets.Dropdown(
        options=[
            'Cumulative Obligations',
            'Dynamic Rolling Average per Action'
        ],
        value='Cumulative Obligations',
        description='Select Plot:',
    )

    # Create an output widget for displaying the plot
    output = widgets.Output()

    # Function to update and return the selected plot
    def update_plot(ticker, plot_type):
        # Filter for the selected ticker
        df_ticker = df_filtered[df_filtered['ticker'] == ticker].copy()
        # Ensure 'date' is a datetime
        df_ticker['date'] = pd.to_datetime(df_ticker['date'])

        if plot_type == 'Cumulative Obligations':
            # Resample end-of-month, sum, cumsum, then reset index so Plotly sees the dates
            df_monthly = (
                df_ticker
                .set_index('date')
                .resample('ME')['federal_action_obligation']
                .sum()
                .cumsum()
                .reset_index()
            )
            fig = px.line(
                df_monthly,
                x='date',
                y='federal_action_obligation',
                title='Cumulative Obligations (US dollars)',
                labels={
                    'date': 'Date',
                    'federal_action_obligation': 'Cumulative Obligations'
                },
                markers=True,
            )

        else:  # Dynamic Rolling Average
            # dynamic window: 5% of total points (at least 1)
            window = max(int(len(df_ticker) * 0.05), 1)
            df_ticker['rolling_avg'] = (
                df_ticker['federal_action_obligation']
                .rolling(window=window)
                .mean()
            )
            fig = px.line(
                df_ticker,
                x='date',
                y='rolling_avg',
                title='Dynamic Rolling Average per Action (US dollars)',
                labels={
                    'date': 'Date',
                    'rolling_avg': 'Rolling Average per Action'
                },
                markers=True,
            )

        # Common layout tweaks
        fig.update_traces(showlegend=False)
        fig.update_layout(template='plotly_dark', height=400)
        fig.update_xaxes(title_text='Date')
        return fig

    # Event handler to clear and redraw
    def _on_change(change):
        with output:
            clear_output(wait=True)
            fig = update_plot(ticker_dropdown.value, plot_dropdown.value)
            fig.show()

    # Wire up observers
    ticker_dropdown.observe(_on_change, names='value')
    plot_dropdown.observe(_on_change, names='value')

    # Display controls and initial plot
    display(widgets.HBox([ticker_dropdown, plot_dropdown]), output)
    _on_change(None)


# The amounts of every contract action, from spending/transactions
create_interactive_plots(df_transactions.reset_index())


# In[19]:


# Money committed per US fiscal year, which runs from October to September. Fiscal year 2027 has only begun
df_years = df_transactions.reset_index()
df_years["fiscal_year"] = df_years["date"].dt.year + (df_years["date"].dt.month >= 10)
df_years = df_years.groupby(["fiscal_year", "ticker"], as_index=False)["federal_action_obligation"].sum()

px.bar(df_years, x="fiscal_year", y="federal_action_obligation", color="ticker", barmode="group",
       title="Federal contract obligations per fiscal year",
       labels={"fiscal_year": "Fiscal year", "federal_action_obligation": "US dollars", "ticker": "Ticker"}).show()
