from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler  # <--- Importante
import pandas as pd
import numpy as np

def get_ori_data(
        input_window=90,
        forecast_horizon=30,
        stride=1,
        shuffle_train=True,
        seed=42,
        ori_data_filename='dataset_ia_ready.xlsx',
        val_ratio=0.2,
        scaling_method='robust',  # <--- Cambiado por defecto
        use_log=False
):
    np.random.seed(seed)

    print(f"\n--- CARGANDO DATOS: {ori_data_filename} ---")
    df = pd.read_excel(ori_data_filename, engine='openpyxl')

    # Construir fecha
    df['Fecha'] = pd.to_datetime(
        df[['Anio', 'Mes', 'Dia_Mes']].rename(columns={'Anio': 'year', 'Mes': 'month', 'Dia_Mes': 'day'})
    )

    # Pivotar
    df_grouped = df.groupby(['Fecha', 'Cuenta_Agrupada'])[['Debe', 'Haber']].sum().reset_index()
    df_pivot = df_grouped.pivot(index='Fecha', columns='Cuenta_Agrupada', values=['Debe', 'Haber']).fillna(0)
    df_pivot.columns = [f"{col[0]}_{col[1]}" for col in df_pivot.columns]

    data_values = df_pivot.values.astype(float)

    if use_log:
        print("--> [PROCESO] Aplicando Log1p...")
        data_values = np.log1p(data_values)
    else:
        print("--> [PROCESO] DATOS CRUDOS (Sin Logaritmo).")

    # División Train / Val
    n_total = len(data_values)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    data_train_RAW = data_values[:n_train]
    # Solapamiento corregido
    data_val_RAW = data_values[n_train - input_window:]

    # --- ESCALADO ROBUSTO ---
    print(f"--> Escalado: {scaling_method.upper()}")

    if scaling_method == 'minmax':
        scaler = MinMaxScaler(feature_range=(-1, 1))  # Ojo: -1 a 1 es mejor para tanh
    elif scaling_method == 'standard':
        scaler = StandardScaler()
    else:
        # RobustScaler es el mejor para datos financieros con outliers
        scaler = RobustScaler(quantile_range=(25.0, 75.0))

    scaler.fit(data_train_RAW)

    data_train_SCALED = scaler.transform(data_train_RAW)
    data_val_SCALED = scaler.transform(data_val_RAW)

    # --- VENTANAS ---
    def create_windows(data, in_win, out_win, stride):
        X, Y = [], []
        limit = len(data) - in_win - out_win + 1
        for i in range(0, limit, stride):
            x_window = data[i: i + in_win]
            y_window = data[i + in_win: i + in_win + out_win]
            X.append(x_window)
            Y.append(y_window)
        return np.array(X), np.array(Y)

    X_train, Y_train = create_windows(data_train_SCALED, input_window, forecast_horizon, stride)
    X_val, Y_val = create_windows(data_val_SCALED, input_window, forecast_horizon, stride=1)

    if shuffle_train:
        indices = np.arange(len(X_train))
        np.random.shuffle(indices)
        X_train = X_train[indices]
        Y_train = Y_train[indices]

    print(f"Dimensiones finales -> X_train: {X_train.shape}, Y_val: {Y_val.shape}")

    return X_train, Y_train, X_val, Y_val, data_values.shape[1], scaler