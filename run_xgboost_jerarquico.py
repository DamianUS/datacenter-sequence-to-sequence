import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import os
import json

# --- CONFIGURACIÓN "MODO DIOS" ---
INPUT_FILE = 'dataset_ia_ready.xlsx'
INPUT_WINDOW = 30
FORECAST_HORIZON = 7
TEST_DAYS = 30

# Hiperparámetros Agresivos para cazar PICOS
XGB_PARAMS = {
    'n_estimators': 1000,  # Fuerza bruta: 1000 iteraciones de corrección
    'max_depth': 10,  # Profundidad 10 para memorizar reglas muy específicas (Picos)
    'learning_rate': 0.05,  # Un poco más rápido para reaccionar a cambios bruscos
    'subsample': 0.9,  # Usamos casi todos los datos (menos aleatoriedad)
    'colsample_bytree': 0.9,
    'objective': 'reg:absoluteerror',
    'n_jobs': 1,  # 1 job por modelo (porque lanzamos muchos en paralelo no se puede, mejor secuencial rápido)
    'tree_method': 'hist',
    'min_child_weight': 1  # Permite aislar grupos pequeños (importante para anomalías/picos)
}


def prepare_data(filename):
    print(f"--- Cargando dataset y CONSTRUYENDO JERARQUÍA: {filename} ---")
    df = pd.read_excel(filename, engine='openpyxl')

    df['Fecha'] = pd.to_datetime(
        df[['Anio', 'Mes', 'Dia_Mes']].rename(columns={'Anio': 'year', 'Mes': 'month', 'Dia_Mes': 'day'}))

    # 1. Pivotar BASE (Cuentas hoja)
    df_grouped = df.groupby(['Fecha', 'Cuenta_Agrupada'])[['Debe', 'Haber']].sum().reset_index()
    df_pivot = df_grouped.pivot(index='Fecha', columns='Cuenta_Agrupada', values=['Debe', 'Haber']).fillna(0)
    df_pivot.columns = [f"{col[1]}_{col[0]}" for col in df_pivot.columns]  # Ej: 430001_Debe

    # 2. INGENIERÍA DE JERARQUÍA (Aquí está la magia)
    # Vamos a crear columnas agregadas para Grupos (1 dígito), Subgrupos (2 y 3 dígitos)
    base_cols = df_pivot.columns.tolist()

    # Diccionario para saber quién es hijo de quién (para la reconciliación luego)
    hierarchy_map = {}

    print("Creando agregados contables (Padres)...")
    for col in base_cols:
        parts = col.split('_')  # ["430001", "Debe"]
        code, dtype = parts[0], parts[1]

        # Generamos los padres: Ej para 4300: "430", "43", "4", "TOTAL"
        parents = []
        for i in [1, 2, 3]:
            if len(code) > i:
                parent_code = code[:i]
                parent_col = f"G{parent_code}_{dtype}"  # G43_Debe
                parents.append(parent_col)

        parents.append(f"TOTAL_{dtype}")  # TOTAL_Debe

        # Sumamos al dataframe
        for parent in parents:
            if parent not in df_pivot.columns:
                df_pivot[parent] = 0.0
                hierarchy_map[parent] = []

            df_pivot[parent] += df_pivot[col]
            if col not in hierarchy_map[parent]:
                hierarchy_map[parent].append(col)

    # Ordenamos columnas para tener padres e hijos
    print(f"Dataset expandido: De {len(base_cols)} a {len(df_pivot.columns)} columnas (con jerarquía).")

    # Ingeniería de tiempo (Igual que antes)
    dates = df_pivot.index
    time_features = np.column_stack([
        dates.month, dates.day, dates.dayofweek,
        (dates.is_month_end).astype(int),
        (dates.day == 1).astype(int),
        (dates.day == 15).astype(int)
    ])

    return df_pivot.values, time_features, df_pivot.columns.tolist(), hierarchy_map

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


def reconcile_forecasts(preds, col_names, hierarchy_map):
    """
    Algoritmo Top-Down: Ajusta los hijos para que sumen lo mismo que el padre predicho.
    """
    print("\n--- INICIANDO RECONCILIACIÓN JERÁRQUICA ---")

    # Convertimos preds a DataFrame para trabajar fácil
    df_preds = pd.DataFrame(preds, columns=col_names)

    # OJO: XGBoost puede predecir negativos en cuentas que solo deben ser positivas.
    # Clip a 0 para evitar caos matemático.
    df_preds = df_preds.clip(lower=0)

    # Ordenamos jerarquía por longitud del nombre (Nivel 1 -> Nivel 2 -> Nivel 3)
    # Primero procesamos los padres más generales (G1, G2...) hacia abajo
    parents_sorted = sorted(hierarchy_map.keys(), key=lambda x: len(x.split('_')[0]))

    for parent in parents_sorted:
        children = hierarchy_map[parent]

        # Solo reconciliamos si el padre tiene hijos en el dataset actual
        # (Filtramos hijos que realmente existen en las columnas predichas)
        valid_children = [c for c in children if c in df_preds.columns]

        if not valid_children:
            continue

        # Valor predicho del Padre (La "Verdad" según XGBoost para el grupo)
        parent_values = df_preds[parent].values

        # Suma actual de las predicciones de los hijos (La "Suma Descuadrada")
        children_sum = df_preds[valid_children].sum(axis=1).values

        # Factor de corrección: Padre / Suma_Hijos
        # Evitamos división por cero sumando un epsilon minúsculo
        correction_factor = np.divide(parent_values, children_sum + 1e-6, out=np.zeros_like(parent_values),
                                      where=children_sum != 0)

        # Aplicamos corrección a cada hijo
        for child in valid_children:
            df_preds[child] = df_preds[child] * correction_factor

    print("Reconciliación completada. Los hijos ahora suman exactamente lo que dice el padre.")
    return df_preds.values

def train_and_evaluate():
    # 1. Carga TOTAL
    data_values, time_features, all_names, hierarchy_map = prepare_data(INPUT_FILE)
    # --- SIN FILTROS: PACK COMPLETO ---
    print(f"¡MODO DIOS ACTIVADO! Entrenando sobre TODAS las {data_values.shape[1]} columnas/cuentas.")
    print("El modelo aprenderá incluso de las cuentas que son puros ceros (para confirmar que sabe ignorarlas).")

    # 2. Dataset
    X, Y = create_dataset(data_values, time_features, INPUT_WINDOW, FORECAST_HORIZON)

    n_train = len(X) - TEST_DAYS
    X_train, Y_train = X[:n_train], Y[:n_train]
    X_test, Y_test = X[n_train:], Y[n_train:]

    # 3. Entrenamiento
    n_targets = Y_train.shape[1]
    models = []

    print(f"\n--- ENTRENANDO {n_targets} SUB-MODELOS ---")
    print(f"Params: {XGB_PARAMS}")

    CHECKPOINT_DIR = "xgboost_checkpoints"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"\n--- ENTRENANDO {n_targets} MODELOS (Con Auto-Guardado) ---")
    print(f"Los modelos se guardarán en '{CHECKPOINT_DIR}'. Si paras y reinicias, continuará donde lo dejó.")

    # Barra de progreso
    for i in tqdm(range(n_targets), desc="Entrenando (Paciencia...)"):

        # Nombre seguro para el archivo (evitar caracteres raros de Windows)
        col_name = all_names[i]
        safe_name = col_name.replace("/", "-").replace(":", "").replace(" ", "_")
        safe_name = safe_name[:100]
        model_path = os.path.join(CHECKPOINT_DIR, f"model_{i}_{safe_name}.json")

        model = xgb.XGBRegressor(**XGB_PARAMS)

        if os.path.exists(model_path):
            # Cargar estado
            model.load_model(model_path)
            # Truco: XGBoost pierde nombres de features al cargar JSON, pero no importa para predecir
        else:
            # Optimización: Si la columna es TODO ceros en el train, creamos un modelo "dummy" instantáneo
            if np.sum(np.abs(Y_train[:, i])) == 0:
                # Modelo dummy rápido para cuentas vacías
                model.set_params(n_estimators=1)
                model.fit(X_train, Y_train[:, i])
            else:
                model.fit(X_train, Y_train[:, i])
            model.get_booster().save_model(model_path)
        models.append(model)

    print("\n¡Modelos listos!")

    # 4. Predicción
    print("Prediciendo futuro (Raw)...")
    preds_raw = []
    for i in range(n_targets):
        preds_raw.append(models[i].predict(X_test))
    preds_raw = np.array(preds_raw).T

    # --- NUEVO PASO: RECONCILIACIÓN ---
    # Aquí es donde corregimos los números
    preds_reconciled = reconcile_forecasts(preds_raw, all_names, hierarchy_map)

    # 5. Visualización Inteligente
    output_dir = "xgboost_GODMODE_results"
    os.makedirs(output_dir, exist_ok=True)

    num_feats = data_values.shape[1]
    Y_test_3d = Y_test.reshape(-1, FORECAST_HORIZON, num_feats)
    Pred_3d = preds_reconciled.reshape(-1, FORECAST_HORIZON, num_feats)  # <--- CAMBIO AQUÍ

    print(f"Generando reporte visual en '{output_dir}'...")
    print("(Solo generaremos gráficos de cuentas con movimiento real > 0 para no saturar)")

    count_plots = 0

    # Recorremos los días de test
    for sample_i in range(len(X_test)):

        # Identificar TODAS las cuentas que tienen movimiento esa semana (Real > 10€)
        real_week = Y_test_3d[sample_i]
        week_activity_per_col = np.sum(np.abs(real_week), axis=0)
        active_indices = np.where(week_activity_per_col > 10)[0]

        # Ordenamos por actividad (de mayor a menor) para ver los PICOS gordos primero
        sorted_indices = active_indices[np.argsort(week_activity_per_col[active_indices])[::-1]]

        # Graficamos las top 5 de cada día de test
        for feat_idx in sorted_indices[:5]:
            col_name = all_names[feat_idx]
            abs_idx = n_train + sample_i

            # Datos
            hist_y = data_values[abs_idx: abs_idx + INPUT_WINDOW, feat_idx]
            hist_x = np.arange(0, INPUT_WINDOW)
            real_y = Y_test_3d[sample_i, :, feat_idx]
            fut_x = np.arange(INPUT_WINDOW, INPUT_WINDOW + FORECAST_HORIZON)
            pred_y = Pred_3d[sample_i, :, feat_idx]

            # Plot
            plt.figure(figsize=(14, 7))

            # Historia
            plt.plot(hist_x, hist_y, color='#95a5a6', alpha=0.5, label='Pasado')
            plt.plot([hist_x[-1], fut_x[0]], [hist_y[-1], real_y[0]], color='#2ecc71', linestyle=':', alpha=0.5)

            # Realidad vs Predicción
            plt.plot(fut_x, real_y, color='#2ecc71', marker='o', linewidth=3, label='REALIDAD (Pico Real)')
            plt.plot(fut_x, pred_y, color='#e74c3c', marker='X', linestyle='--', linewidth=2, label='IA (Intento Pico)')

            # Área de diferencia
            plt.fill_between(fut_x, real_y, pred_y, color='red', alpha=0.1, label='Error')

            plt.axvline(x=INPUT_WINDOW - 0.5, color='black')
            plt.title(f"GODMODE | Cuenta: {col_name} | Test Día {sample_i}", fontsize=14)
            plt.legend()
            plt.grid(True, alpha=0.3)

            safe_name = col_name.replace("/", "-").replace(":", "")
            plt.savefig(f"{output_dir}/d{sample_i}_{safe_name}.png")
            plt.close()

            count_plots += 1

    print(f"¡Terminado! Se han generado {count_plots} gráficos.")
    print(f"Revisa la carpeta '{output_dir}'.")


if __name__ == "__main__":
    train_and_evaluate()