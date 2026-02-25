#!/usr/bin/env python
# coding: utf-8

# **Моделирование и ранжирование условной волатильности доходностей акций нефтегазовых компаний РФ с использованием ARMA-GARCH моделей и сопутствующего эконометрического анализа**

# In[2]:


get_ipython().system('pip install -q statsmodels')
get_ipython().system('pip install -q apimoex')
get_ipython().system('pip install -q ffn')
get_ipython().system('pip install -q mplfinance')
get_ipython().system('pip install -q arch')
get_ipython().system('pip install -q pmdarima')


# In[3]:


import pandas as pd
import numpy as np
import scipy
from scipy.stats import norm
import seaborn as sns
from datetime import date, datetime
import apimoex
import requests
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import linregress
import ffn
import mplfinance
import quantstats as qs
qs.extend_pandas()
import pypfopt
from scipy.stats import t
from pypfopt import risk_models, expected_returns, plotting
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from arch import arch_model
import pmdarima as pm
from pmdarima import auto_arima


# In[4]:


def get_moex_stock(ticker, start='2014-09-01', end=None, session=None):
    if end is None:
        end = datetime.today().strftime('%Y-%m-%d')

    try:
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
    except ValueError:
        raise ValueError("Invalid date format for 'start' or 'end'. Please use 'YYYY-MM-DD'.")

    if start_date > end_date:
        raise ValueError("The start date cannot be after the end date.")

    if session is None:
        session = requests.Session()

    try:
        data = apimoex.get_market_candles(session=session, security=ticker, start=start, end=end)

        df = pd.DataFrame(data)
        if 'begin' in df.columns:
            df['begin'] = pd.to_datetime(df['begin'])
            df.rename({'begin': 'date', 'value': 'value_rub'}, axis='columns', inplace=True)
        else:
            raise KeyError("The expected 'begin' column is missing in the response.")

        df.set_index('date', inplace=True)
        df['log_rtns'] = np.log(df['close']) - np.log(df['close'].shift(1))

        if 'volume' in df.columns:
            df['volume'] = df['volume'].astype('float64')
        else:
            raise KeyError("The expected 'volume' column is missing in the response.")

        return df

    except requests.RequestException as e:
        raise ConnectionError(f"An error occurred while trying to fetch data from the MOEX API: {e}")
    except Exception as e:
        raise RuntimeError(f"An error occurred during data processing: {e}")

def get_moex_index(ticker, start='2023-01-01', end=None):
   
    if end is None:
        end = datetime.today().strftime('%Y-%m-%d')

    try:
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
    except ValueError:
        raise ValueError("Invalid date format for 'start' or 'end'. Please use 'YYYY-MM-DD'.")

    if start_date > end_date:
        raise ValueError("The start date cannot be after the end date.")

    with requests.Session() as session:
        try:
            data = apimoex.get_market_history(
                session=session,
                security=ticker,
                start=start,
                end=end,
                market='index',
                engine='stock'
            )

          
            df = pd.DataFrame(data)
            required_columns = ['TRADEDATE', 'VALUE', 'CLOSE']
            if not all(col in df.columns for col in required_columns):
                raise KeyError("The expected columns are missing in the API response.")

            df['TRADEDATE'] = pd.to_datetime(df['TRADEDATE']).dt.date
            df.rename({'TRADEDATE': 'date', 'VALUE': 'index_value', 'CLOSE': 'close'}, axis='columns', inplace=True)

            df.set_index('date', inplace=True)
            df['log_rtns'] = np.log(df['close']) - np.log(df['close'].shift(1))


        except requests.RequestException as e:
            raise ConnectionError(f"An error occurred while fetching data from MOEX API: {e}")
        except Exception as e:
            raise RuntimeError(f"An error occurred during data processing: {e}")

    return df


# In[5]:


today = date.today()
gazp = get_moex_stock('SIBN', start = '2014-09-01', end = today)
lkoh = get_moex_stock('LKOH', start = '2014-09-01', end = today)
rosn = get_moex_stock('ROSN', start = '2014-09-01', end = today)
sngs = get_moex_stock('SNGS', start = '2014-09-01', end = today)
tatn = get_moex_stock('TATN', start = '2014-09-01', end = today)


# In[6]:


imoex = get_moex_index("IMOEX", start = '2014-09-01', end = today)


# In[7]:


gazp


# In[8]:


imoex


# In[9]:


tickers = {
    'IMOEX': imoex,
    'SIBN': gazp,
    'LKOH': lkoh,
    'ROSN': rosn,
    'SNGS': sngs,
    'TATN': tatn}

plt.figure(figsize=(14, 8))

for name, df in tickers.items():
    normalized = df['close'] / df['close'].iloc[0] * 100
    plt.plot(normalized.index, normalized, label=name, linewidth=2)

plt.title('Нормализованные цены (база = 100)', fontsize=14, fontweight='bold')
plt.xlabel('Дата', fontsize=12)
plt.ylabel('Индекс (начало = 100)', fontsize=12)
plt.legend(loc='best', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# In[10]:


market = tickers['IMOEX']

stocks = {k: v for k, v in tickers.items() if k != 'IMOEX'}

returns = pd.DataFrame({
    name: df['log_rtns']
    for name, df in stocks.items()})


returns = returns.dropna()
returns.head()


# In[11]:


prices = pd.DataFrame({
    name: df['close']
    for name, df in stocks.items()
})

prices = prices.dropna()
prices.head()


# In[12]:


cols = returns.columns
n = len(cols)

fig, ax = plt.subplots(2, 3, figsize=(18,10))
ax = ax.flatten()

for i, col in enumerate(cols):
    
    data = returns[col].dropna().values
    mu, sigma = norm.fit(data)

    ax[i].hist(data, bins=80, density=True, alpha=0.5)
    
    x = np.linspace(data.min(), data.max(), 1000)
    ax[i].plot(x, norm.pdf(x, mu, sigma), linewidth=2)
    
    ax[i].set_title(col)
    ax[i].grid(alpha=0.3)

plt.tight_layout()
plt.show()


# In[13]:


fig, ax = plt.subplots(2, 3, figsize=(18,10))
ax = ax.flatten()

for i, col in enumerate(cols):
    sm.qqplot(returns[col].dropna(), 
              line='s', 
              ax=ax[i])
    ax[i].set_title(col)

plt.tight_layout()
plt.show()


# In[14]:


normtest = pd.DataFrame(index=returns.columns)

normtest['Skew'] = returns.skew()
normtest['Kurtosis'] = returns.kurtosis()
normtest['JB_stat'] = returns.apply(lambda x: scipy.stats.jarque_bera(x)[0])
normtest['p-value'] = returns.apply(lambda x: scipy.stats.jarque_bera(x)[1])

normtest


# In[15]:


adf_results = {}

for col in returns.columns:
    result = adfuller(returns[col])
    adf_results[col] = result[1]

pd.Series(adf_results)


# In[16]:


for col in returns.columns:
    fig, ax = plt.subplots(1,2, figsize=(12,4))
    plot_acf(returns[col], lags=40, ax=ax[0])
    plot_pacf(returns[col], lags=40, ax=ax[1])
    ax[0].set_title(f'ACF {col}')
    ax[1].set_title(f'PACF {col}')
    plt.tight_layout()
    plt.show()


# Анализ ACF и PACF доходностей показал отсутствие выраженной автокорреляционной структуры. Для большинства акций наблюдается значимость первого лага частичной автокорреляции, что свидетельствует в пользу модели AR(1). Окончательный выбор порядка модели осуществлялся на основе информационных критериев AIC и BIC.

# In[ ]:





# In[17]:


result = []
for col in returns.columns:
    test = sm.stats.acorr_ljungbox(returns[col]**2, lags=[40], boxpierce=True)
    test['Column'] = col
    result.append(test)

final_df = pd.concat(result, ignore_index=True)
print(final_df)


# По результатам теста во временном ряде присутствует значимая автокорреляция, что указывает на условную гетероскедатичность в данных. Поэтому можно и нужно применить модель GARCH
# 

# **VAR и ES**

# In[69]:


alpha = 0.05  #уровень значимости
capital = 10**6 #объем располагаемого капитала (1 млн)
q = returns.quantile(alpha)


# In[70]:


q


# In[73]:


var_nonp =  capital * q 
print('Показатель VAR рассчитанный непараметрическим методом:')
round(var_nonp, 2)


# In[76]:


ie_var = returns < q


# In[78]:


es_nonp = np.sum(np.multiply(returns, ie_var)) / np.sum(ie_var) * capital
print('Показатель Expected Shortfall рассчитанный непараметрическим методом:') 
round(es_nonp, 2)


# In[ ]:




