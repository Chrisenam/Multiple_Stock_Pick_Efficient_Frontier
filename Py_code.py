import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

# stock data
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']

data = yf.download(
    tickers,
    start='2015-01-01',
    end='2026-01-01',
    auto_adjust=True,
    progress=False)

# Handle single vs multi index safely
if isinstance(data.columns, pd.MultiIndex):
    prices = data['Close']
else:
    prices = data

# Returns and covariance
returns = prices.pct_change().dropna()

mean_returns = returns.mean() * 252        # annualized
cov_matrix = returns.cov() * 252           # annualized

# Portfolio sim
np.random.seed(42)

num_portfolios = 10000
num_assets = len(tickers)

results = np.zeros((3, num_portfolios))
weights_record = np.zeros((num_portfolios, num_assets))

risk_free_rate = 0.02  # 2% annual RF rate

for i in range(num_portfolios):
    weights = np.random.random(num_assets)
    weights /= np.sum(weights)
    weights_record[i, :] = weights

    portfolio_return = np.dot(weights, mean_returns)
    portfolio_volatility = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights)))

    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility

    results[0, i] = portfolio_return
    results[1, i] = portfolio_volatility
    results[2, i] = sharpe_ratio


# DataFrame
results_df = pd.DataFrame(
    results.T,
    columns=['Return', 'Volatility', 'Sharpe Ratio'])

weights_df = pd.DataFrame(weights_record, columns=tickers)


# Max Sharpe portfolio
max_sharpe_idx = results_df['Sharpe Ratio'].idxmax()

max_sharpe_port = results_df.loc[max_sharpe_idx]
max_sharpe_weights = weights_df.loc[max_sharpe_idx]

print("Portfolio with highest Sharpe Ratio:")
print(max_sharpe_weights)
print("\nStats:")
print(max_sharpe_port)

# 6. Efficient Frontier plot
plt.figure(figsize=(10, 6))
plt.scatter(
    results_df['Volatility'],
    results_df['Return'],
    c=results_df['Sharpe Ratio'],
    cmap='viridis',
    s=10,
    alpha=0.5
)
plt.colorbar(label='Sharpe Ratio')

plt.scatter(
    max_sharpe_port['Volatility'],
    max_sharpe_port['Return'],
    marker='*',
    color='red',
    s=250,
    label='Max Sharpe Ratio'
)

plt.xlabel('Annualized Volatility')
plt.ylabel('Annualized Expected Return')
plt.title('Efficient Frontier (Monte Carlo)')
plt.legend()
plt.show()
