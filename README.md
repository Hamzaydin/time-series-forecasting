# Time series forecasting

Forecasting passenger numbers, stock prices and flight prices with LSTM, RNN, VAR and Prophet.

## Airline passengers

Monthly international passengers from 1949 to 1960, in thousands.

| Notebook | Test period | RMSE |
| --- | --- | ---: |
| [LSTM](airline-passengers/lstm.ipynb) | Second half of the data, one month ahead | 49.4 |
| [Prophet](airline-passengers/prophet.ipynb) | Last 24 months, forecast in one go | 40.1 |

The test periods differ, so the two numbers are not a direct comparison. Both models underestimate the later summer peaks, because the seasonal swings grow over time.

![Prophet forecast](images/airline_prophet.png)

## Google stock price

[simple_rnn](stock-price/simple_rnn.ipynb) predicts the opening price from the 50 previous days. It is trained on 2012 to 2016 and tested on January 2017.

| Method | RMSE (USD) |
| --- | ---: |
| Four-layer simple RNN | 35.28 |
| Simple guess: same price as yesterday | **8.42** |

The RNN follows the shape of the curve but stays too low, and the simple guess is much better. That is a useful lesson: a chart can look convincing while the model adds no value, so always compare with a baseline.

![Real and predicted Google stock price](images/stock_rnn.png)

## Flight prices (synthetic data)

> **Why synthetic?** I built these models on private airline sales data that I cannot share. The data here is invented by [make_synthetic_data.py](flight-prices/make_synthetic_data.py), without using any value from the real data. It only lets the code run, so the results say nothing about real flight prices or about how the models did on the real data.

| Notebook | Method | MAE | R² |
| --- | --- | ---: | ---: |
| [Prophet](flight-prices/prophet.ipynb) | Trend and seasons, whole test period at once | 5.46 EUR | 0.86 |
| [LSTM](flight-prices/lstm.ipynb) | 30-day window, one day ahead | 8.00 EUR | 0.69 |
| [VAR](flight-prices/var.ipynb) | Price and booking lead time together, whole test period at once | 28.62 EUR | -2.79 |

All three are tested on the last 20% of days, which they never saw in training. VAR fails here for a clear reason: it only looks back 20 days, so it cannot know that prices fall after the summer. Prophet does well partly because the invented data follows a regular yearly pattern.

## Run it

```bash
pip install -r requirements.txt
jupyter lab
```

All data is included. Everything runs on a normal computer without a GPU.

## Credits

The airline LSTM and stock notebooks follow common public tutorial exercises. The passenger data is the classic Box and Jenkins airline series.
