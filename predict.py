import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# Imports locales
from data_load import get_ori_data
from models.Transformer import Transformer
from models.EncoderDecoder import create_encoder_decoder_model
from models.TCN import TemporalConvNet


def prepare_model(checkpoint, n_features, device):
    print("   -> [DEBUG] Reconstruyendo arquitectura del modelo...")
    ctx = checkpoint['model_params']
    model_type = ctx.get('encoder_decoder_model', 'EncoderDecoder')

    if model_type == 'Transformer':
        model = Transformer(
            n_features=n_features,
            hidden_dim=ctx['hidden_dim'],
            seq_len=ctx['input_window'],
            output_len=ctx['forecast_horizon'],
            narrow_attn_heads=ctx['narrow_attn_heads'],
            num_layers=ctx['num_layers'],
            dropout=ctx['dropout']
        )
    elif model_type == 'EncoderDecoder':
        # --- CORRECCIÓN AQUÍ ---
        # Añadimos input_len y output_len que ahora son obligatorios
        model = create_encoder_decoder_model(
            n_features=n_features,
            hidden_dim=ctx['hidden_dim'],
            num_layers=ctx['num_layers'],
            rnn_module=ctx['rnn_module'],
            input_len=ctx['input_window'],  # <--- NUEVO
            output_len=ctx['forecast_horizon'],  # <--- NUEVO
            dropout=ctx['dropout'],
            teacher_forcing_ratio=ctx['teacher_forcing'],
            normalization=ctx['normalization'],
            narrow_attn_heads=ctx['narrow_attn_heads'],
            device=device
        )
        # -----------------------
    elif model_type == 'TCN':
        model = TemporalConvNet(
            num_inputs=n_features,
            num_channels=[ctx['num_channels']] * ctx['num_layers'],
            kernel_size=ctx['kernel_size'],
            dropout=ctx['dropout']
        )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print("   -> [DEBUG] Modelo cargado en memoria.")
    return model, ctx


def plot_prediction(y_real, y_pred, feature_idx, save_path, sample_idx):
    plt.figure(figsize=(12, 6))
    real_series = y_real[:, feature_idx]
    pred_series = y_pred[:, feature_idx]
    mae = np.mean(np.abs(real_series - pred_series))

    plt.plot(real_series, label='Realidad', color='blue', marker='o', linewidth=2)
    plt.plot(pred_series, label='Predicción IA', color='red', linestyle='--', marker='x', linewidth=2)
    plt.title(f"Muestra {sample_idx} - Feature {feature_idx}\nError Medio (MAE): {mae:.2f} €")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def predict_process(args):
    print("--- [DEBUG] INICIO DEL SCRIPT ---")
    device = args.device

    if not os.path.exists(args.checkpoint_path):
        print(f"ERROR FATAL: No existe el archivo {args.checkpoint_path}")
        return

    print(f"1. Cargando checkpoint: {args.checkpoint_path}")

    # Carga segura para PyTorch 2.6+
    try:
        checkpoint = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.checkpoint_path, map_location=device)

    ctx = checkpoint['model_params']

    if args.input_dataset:
        target_file = args.input_dataset
    else:
        target_file = ctx.get('input_dataset', 'dataset_ia_ready.xlsx')

    print(f"2. Cargando datos desde: {target_file}")

    try:
        _, _, X_val, Y_val, n_features, scaler = get_ori_data(
            input_window=ctx['input_window'],
            forecast_horizon=ctx['forecast_horizon'],
            ori_data_filename=target_file,
            shuffle_train=False,
            scaling_method=ctx['scaling_method']
        )
        print(f"   -> Datos cargados. Val Shape: {X_val.shape}")
    except Exception as e:
        print(f"ERROR EN DATA LOAD: {e}")
        return

    X_val_tensor = torch.from_numpy(X_val).float().to(device)
    Y_val_tensor = torch.from_numpy(Y_val).float().to(device)

    print("3. Preparando modelo...")
    model, _ = prepare_model(checkpoint, n_features, device)

    print("4. Iniciando inferencia (forward)...")
    with torch.no_grad():
        predictions = model(X_val_tensor)
    print("   -> Inferencia completada.")

    # --- DES-ESCALADO ---
    print("5. Des-escalando datos (Log -> Euros)...")
    num_samples = predictions.shape[0]
    horizon = predictions.shape[1]

    pred_flat = predictions.cpu().numpy().reshape(-1, n_features)
    real_flat = Y_val_tensor.cpu().numpy().reshape(-1, n_features)

    # Inversa Scaler (MinMax -> Log Original)
    pred_log = scaler.inverse_transform(pred_flat)
    real_log = scaler.inverse_transform(real_flat)

    # Inversa Log (Log -> Euros)
    # Usamos expm1 porque entrenamos con log1p
    pred_final_flat = np.expm1(pred_log)
    real_final_flat = np.expm1(real_log)

    pred_final = pred_final_flat.reshape(num_samples, horizon, n_features)
    real_final = real_final_flat.reshape(num_samples, horizon, n_features)

    # --- GRÁFICOS ---
    output_dir = os.path.join(os.path.dirname(args.checkpoint_path), "predictions_plots")
    os.makedirs(output_dir, exist_ok=True)

    print(f"6. Generando gráficos en: {output_dir}")

    samples_to_plot = min(args.n_samples, num_samples)
    print(f"   -> Se dibujarán {samples_to_plot} muestras.")

    count_generated = 0
    for i in range(samples_to_plot):
        # Filtro de actividad: Solo dibujamos features que tengan algo de movimiento (> 10€)
        activity_mask = np.sum(np.abs(real_final[i]), axis=0) > 10
        active_features = np.where(activity_mask)[0]

        if len(active_features) == 0:
            plots_to_make = [0, 1, 2]  # Fallback si todo es plano
        else:
            plots_to_make = active_features[:5]  # Top 5 activas

        for feat_idx in plots_to_make:
            save_path = f"{output_dir}/sample_{i}_feat{feat_idx}.png"
            plot_prediction(real_final[i], pred_final[i], feat_idx, save_path, i)
            count_generated += 1
            if count_generated % 5 == 0:
                print(f"      ... {count_generated} gráficos generados ...")

    print(f"¡HECHO! Total gráficos: {count_generated}")
    print(f"Busca en la carpeta: {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Ruta al archivo .pth')
    parser.add_argument('--input_dataset', type=str, default=None, help='(Opcional) Sobrescribir datos')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--n_samples', type=int, default=10, help='Cuántas muestras de validación dibujar')

    args = parser.parse_args()
    predict_process(args)