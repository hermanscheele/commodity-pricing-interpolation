import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, 'data')

n = int(os.environ.get('N_POINTS', 36))  # run_all_figures.py overrides via N_POINTS
data_shift = 0
t = np.linspace(1, n, n)


# --------- data <- wti_prices.csv --------- #
df_wti_historical = pd.read_csv(os.path.join(DATA_DIR, 'wti_prices.csv'))
y_high = df_wti_historical['high'][data_shift : n + data_shift]
y_avg = df_wti_historical['average'][data_shift : n + data_shift] # n open prices
y_low = df_wti_historical['low'][data_shift : n + data_shift]
y_mid = (y_high + y_low) / 2 
y_mid_volume = df_wti_historical['volume'][data_shift : n + data_shift]
dates = df_wti_historical['date'][data_shift : n + data_shift]
date_labels = pd.to_datetime(dates).dt.strftime('%d %b %y')

# --------- plot wti_prices.csv ---------- #
# plt.plot(t, y_high, 'o', label='high points')
# plt.plot(t, y_mid, 'o', color="green", label='mid points')
# plt.plot(t, y_low, 'o', color="red", label='low points')
# plt.vlines(t, y_low, y_high, color='gray', alpha=0.5, label='Daily Range (I_n)')
# plt.xlabel('t')
# plt.ylabel('price')
# plt.legend()
# plt.show()


# --------- data <- CME_WTI_crude_oil_futures_2026-10-30.csv --------- #
df_wti_present = pd.read_csv(os.path.join(DATA_DIR, 'CME_WTI_crude_oil_futures_2026-10-30.csv'))
months = df_wti_present['Month'][data_shift : n + data_shift]
y_last = df_wti_present['Last (USD/bbl)'][data_shift : n + data_shift]
y_last_high = df_wti_present['High (USD/bbl)'][data_shift : n + data_shift]
y_last_low = df_wti_present['Low (USD/bbl)'][data_shift : n + data_shift]
y_last_volume = df_wti_present['Volume (contracts)'][data_shift : n + data_shift]
month_labels = pd.to_datetime(months).dt.strftime('%b %y')

# --------- plot CME_WTI_crude_oil_futures_2026-10-30.csv ---------- #
# plt.plot(t, y_last, 'o', label='LAST prices')
# plt.xticks(t, month_labels, rotation=90)
# plt.xlabel('contract month')
# plt.ylabel('price')
# plt.legend()
# plt.show()

