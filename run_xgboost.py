import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import os
import json
from tqdm import tqdm

# --- CONFIGURACIÓN "MODO DIOS" ---
INPUT_FILE = 'dataset_ia_ready.xlsx'
INPUT_WINDOW = 30
FORECAST_HORIZON = 7
TEST_DAYS = 30

# Hiperparámetros Agresivos para cazar PICOS
XGB_PARAMS = {
    'n_estimators': 1000,
    'max_depth': 10,
    'learning_rate': 0.05,
    'subsample': 0.9,
    'colsample_bytree': 0.9,
    'objective': 'reg:absoluteerror',
    'n_jobs': 1,
    'tree_method': 'hist',
    'min_child_weight': 1
}


def prepare_data(filename):
    print(f"--- Cargando dataset (SIN JERARQUÍA): {filename} ---")
    df = pd.read_excel(filename, engine='openpyxl')

    df['Fecha'] = pd.to_datetime(
        df[['Anio', 'Mes', 'Dia_Mes']].rename(columns={'Anio': 'year', 'Mes': 'month', 'Dia_Mes': 'day'}))

    # 1. Pivotar BASE (Solo cuentas hoja)
    df_grouped = df.groupby(['Fecha', 'Cuenta_Agrupada'])[['Debe', 'Haber']].sum().reset_index()
    df_pivot = df_grouped.pivot(index='Fecha', columns='Cuenta_Agrupada', values=['Debe', 'Haber']).fillna(0)
    df_pivot.columns = [f"{col[1]}_{col[0]}" for col in df_pivot.columns]  # Ej: 430001_Debe

    # --- NO CREAMOS JERARQUÍA (Eliminado bucle de padres) ---

    base_cols = df_pivot.columns.tolist()
    print(f"Dataset cargado: {len(base_cols)} columnas activas.")

    # Ingeniería de tiempo
    dates = df_pivot.index
    time_features = np.column_stack([
        dates.month, dates.day, dates.dayofweek,
        (dates.is_month_end).astype(int),
        (dates.day == 1).astype(int),
        (dates.day == 15).astype(int)
    ])

    return df_pivot.values, time_features, df_pivot.columns.tolist()


def create_dataset(data, time_data, input_win, out_win):
    X, Y = [], []
    limit = len(data) - input_win - out_win + 1
    for i in range(limit):
        past_vals = data[i: i + input_win].flatten()
        target_time = time_data[i + input_win]
        x_seq = np.concatenate([past_vals, target_time])
        y_seq = data[i + input_win: i + input_win + out_win].flatten()
        X.append(x_seq)
        Y.append(y_seq)
    return np.array(X), np.array(Y)


def train_and_evaluate():
    # 1. Carga TOTAL (Sin Hierarchy map)
    data_values, time_features, all_names = prepare_data(INPUT_FILE)

    print(f"¡MODO DIOS (RAW)! Entrenando sobre {data_values.shape[1]} columnas.")

    # 2. Dataset
    X, Y = create_dataset(data_values, time_features, INPUT_WINDOW, FORECAST_HORIZON)

    n_train = len(X) - TEST_DAYS
    X_train, Y_train = X[:n_train], Y[:n_train]
    X_test, Y_test = X[n_train:], Y[n_train:]

    # 3. Entrenamiento
    n_targets = Y_train.shape[1]
    models = []

    CHECKPOINT_DIR = "xgboost_checkpoints_raw"  # Carpeta distinta para no mezclar
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"\n--- ENTRENANDO {n_targets} MODELOS (Con Auto-Guardado) ---")
    print(f"Guardando checkpoints en '{CHECKPOINT_DIR}'...")

    for i in tqdm(range(n_targets), desc="Entrenando"):

        col_name = all_names[i]
        safe_name = col_name.replace("/", "-").replace(":", "").replace(" ", "_")
        safe_name = safe_name[:100]
        model_path = os.path.join(CHECKPOINT_DIR, f"model_{i}_{safe_name}.json")

        model = xgb.XGBRegressor(**XGB_PARAMS)

        if os.path.exists(model_path):
            # Cargar estado
            model.load_model(model_path)
        else:
            if np.sum(np.abs(Y_train[:, i])) == 0:
                model.set_params(n_estimators=1)
                model.fit(X_train, Y_train[:, i])
            else:
                model.fit(X_train, Y_train[:, i])

            # GUARDADO SEGURO (Fix del error anterior)
            model.get_booster().save_model(model_path)

        models.append(model)

    print("\n¡Modelos listos!")

    # 4. Predicción RAW
    print("Prediciendo futuro...")
    preds_raw = []
    for i in range(n_targets):
        preds_raw.append(models[i].predict(X_test))
    preds_raw = np.array(preds_raw).T

    # --- SIN RECONCILIACIÓN ---

    # 5. Visualización
    output_dir = "xgboost_RAW_results"
    os.makedirs(output_dir, exist_ok=True)

    num_feats = data_values.shape[1]
    Y_test_3d = Y_test.reshape(-1, FORECAST_HORIZON, num_feats)
    # Usamos preds_raw directamente
    Pred_3d = preds_raw.reshape(-1, FORECAST_HORIZON, num_feats)

    print(f"Generando reporte visual en '{output_dir}'...")
    count_plots = 0

    for sample_i in range(len(X_test)):

        real_week = Y_test_3d[sample_i]
        week_activity_per_col = np.sum(np.abs(real_week), axis=0)
        active_indices = np.where(week_activity_per_col > 10)[0]
        sorted_indices = active_indices[np.argsort(week_activity_per_col[active_indices])[::-1]]

        for feat_idx in sorted_indices[:5]:
            col_name = all_names[feat_idx]
            abs_idx = n_train + sample_i

            hist_y = data_values[abs_idx: abs_idx + INPUT_WINDOW, feat_idx]
            hist_x = np.arange(0, INPUT_WINDOW)
            real_y = Y_test_3d[sample_i, :, feat_idx]
            fut_x = np.arange(INPUT_WINDOW, INPUT_WINDOW + FORECAST_HORIZON)
            pred_y = Pred_3d[sample_i, :, feat_idx]

            plt.figure(figsize=(14, 7))

            # Historia
            plt.plot(hist_x, hist_y, color='#95a5a6', alpha=0.5, label='Pasado')
            plt.plot([hist_x[-1], fut_x[0]], [hist_y[-1], real_y[0]], color='#2ecc71', linestyle=':', alpha=0.5)

            # Futuro
            plt.plot(fut_x, real_y, color='#2ecc71', marker='o', linewidth=3, label='REALIDAD')
            plt.plot(fut_x, pred_y, color='#9b59b6', marker='v', linestyle='--', linewidth=2, label='IA (RAW)')

            plt.fill_between(fut_x, real_y, pred_y, color='purple', alpha=0.1)

            plt.axvline(x=INPUT_WINDOW - 0.5, color='black')
            plt.title(f"RAW PREDICTION | Cuenta: {col_name} | Test Día {sample_i}", fontsize=14)
            plt.legend()
            plt.grid(True, alpha=0.3)

            safe_name = col_name.replace("/", "-").replace(":", "")
            plt.savefig(f"{output_dir}/d{sample_i}_{safe_name}.png")
            plt.close()

            count_plots += 1

    print(f"¡Terminado! {count_plots} gráficos en '{output_dir}'.")


if __name__ == "__main__":
    train_and_evaluate()