import numpy as np
import pandas as pd

# Dados fornecidos
vendas_reais = np.array([150, 200, 250, 300, 350, 400, 450, 500, 550, 600])
arima_pred = np.array([160, 210, 245, 310, 340, 395, 460, 490, 560, 610])
hw_pred = np.array([155, 205, 260, 290, 360, 410, 445, 505, 545, 590])

# Erros
arima_errors = vendas_reais - arima_pred
hw_errors = vendas_reais - hw_pred

# MAE
mae_arima = np.mean(np.abs(arima_errors))
mae_hw = np.mean(np.abs(hw_errors))

# MSE
mse_arima = np.mean(arima_errors**2)
mse_hw = np.mean(hw_errors**2)

# RMSE
rmse_arima = np.sqrt(mse_arima)
rmse_hw = np.sqrt(mse_hw)

# MAPE
mape_arima = np.mean(np.abs(arima_errors) / vendas_reais) * 100
mape_hw = np.mean(np.abs(hw_errors) / vendas_reais) * 100

# MASE
naive_errors = np.abs(vendas_reais[1:] - vendas_reais[:-1])
naive_mae = np.mean(naive_errors)

mase_arima = mae_arima / naive_mae
mase_hw = mae_hw / naive_mae

# Organizar em DataFrame
metrics = pd.DataFrame({
    "Modelo": ["ARIMA", "Holt-Winters"],
    "MAE": [mae_arima, mae_hw],
    "MSE": [mse_arima, mse_hw],
    "RMSE": [rmse_arima, rmse_hw],
    "MAPE (%)": [mape_arima, mape_hw],
    "MASE": [mase_arima, mase_hw]
})

import caas_jupyter_tools
caas_jupyter_tools.display_dataframe_to_user("Comparação de Modelos", metrics)
