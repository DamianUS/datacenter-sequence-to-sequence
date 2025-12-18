import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import pandas as pd
import shutil
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# Imports locales
from data_load import get_ori_data
from trainer import StepByStep
from models.EncoderDecoder import create_encoder_decoder_model
from models.TCN import TemporalConvNet
from models.Transformer import Transformer


# ==============================================================================
# 1. GESTIÓN DE RUTAS Y NOMBRES DE EXPERIMENTOS
# ==============================================================================
def get_experiment_paths(args):
    """Genera el nombre único del experimento y sus rutas."""
    # Parámetros comunes
    base_params = (f"layers-{args.num_layers}_hidden-{args.hidden_dim}_"
                   f"dropout-{args.dropout}_lr-{args.lr}_batch-{args.batch_size}_"
                   f"in-{args.input_window}_out-{args.forecast_horizon}_"
                   f"scale-{args.scaling_method}")

    # Prefijo específico del modelo
    if args.encoder_decoder_model == "EncoderDecoder":
        model_specific = f"{args.rnn_module}_norm-{args.normalization}_attn-{args.narrow_attn_heads}"
    elif args.encoder_decoder_model == 'TCN':
        model_specific = f"channels-{args.num_channels}_kernel-{args.kernel_size}"
    elif args.encoder_decoder_model == "Transformer":
        model_specific = f"attn-{args.narrow_attn_heads}"
    else:
        model_specific = ""

    exp_name = f"model-{args.encoder_decoder_model}_{model_specific}_{base_params}"

    root_dir = os.path.join(args.experiment_save_dir, exp_name)
    checkpoints_dir = os.path.join(root_dir, 'checkpoints')

    return root_dir, checkpoints_dir, exp_name


# ==============================================================================
# 2. GESTIÓN DE DATOS (CACHÉ VS NUEVO)
# ==============================================================================
def load_cached_data(root_dir, force_reload=False):
    """Intenta cargar tensores previamente procesados."""
    if force_reload:
        print("--> [INFO] Forzando regeneración de datos (ignorando caché).")
        return None

    try:
        with open(f'{root_dir}/scaler.pickle', "rb") as f:
            scaler = pickle.load(f)
        with open(f'{root_dir}/x_train.pkl', "rb") as f:
            x_train = pickle.load(f)
        with open(f'{root_dir}/y_train.pkl', "rb") as f:
            y_train = pickle.load(f)
        with open(f'{root_dir}/x_val.pkl', "rb") as f:
            x_val = pickle.load(f)
        with open(f'{root_dir}/y_val.pkl', "rb") as f:
            y_val = pickle.load(f)
        print("--> [INFO] Datos cargados desde caché (Pickles existentes).")
        return x_train, y_train, x_val, y_val, scaler
    except FileNotFoundError:
        print("--> [INFO] No se encontró caché. Se generarán datos nuevos.")
        return None


def generate_and_cache_data(args, root_dir):
    # AÑADIDO args.use_log
    X_train, Y_train, X_val, Y_val, n_features, scaler = get_ori_data(
        input_window=args.input_window,
        forecast_horizon=args.forecast_horizon,
        stride=1,
        shuffle_train=True,
        seed=42,
        ori_data_filename=args.input_dataset,
        val_ratio=0.2,
        scaling_method=args.scaling_method,
        use_log=args.use_log  # <--- PASAMOS EL ARGUMENTO
    )

    # Convertir a Tensores
    x_train = torch.as_tensor(X_train).float()
    y_train = torch.as_tensor(Y_train).float()
    x_val = torch.as_tensor(X_val).float()
    y_val = torch.as_tensor(Y_val).float()

    # Guardar caché
    os.makedirs(root_dir, exist_ok=True)
    with open(f"{root_dir}/scaler.pickle", "wb") as f:
        pickle.dump(scaler, f)
    with open(f"{root_dir}/x_train.pkl", "wb") as f:
        pickle.dump(x_train, f)
    with open(f"{root_dir}/y_train.pkl", "wb") as f:
        pickle.dump(y_train, f)
    with open(f"{root_dir}/x_val.pkl", "wb") as f:
        pickle.dump(x_val, f)
    with open(f"{root_dir}/y_val.pkl", "wb") as f:
        pickle.dump(y_val, f)

    print(f"--> Datos guardados en caché: {root_dir}")
    return x_train, y_train, x_val, y_val, scaler


# ==============================================================================
# 3. CONSTRUCCIÓN DEL MODELO
# ==============================================================================
def build_model(args, n_features, device):
    """Instancia el modelo seleccionado."""
    model = None
    if args.encoder_decoder_model == "EncoderDecoder":
        print(f"--> [INFO] Inicializando Encoder-Decoder ({args.rnn_module})...")
        model = create_encoder_decoder_model(
            n_features=n_features,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            rnn_module=args.rnn_module,        # GRU, LSTM, etc.
            input_len=args.input_window,       # 90 días
            output_len=args.forecast_horizon,  # 30 días
            dropout=args.dropout,
            teacher_forcing_ratio=args.teacher_forcing,
            normalization=args.normalization,
            narrow_attn_heads=args.narrow_attn_heads,
            device=device
        )
    elif args.encoder_decoder_model == 'TCN':
        model = TemporalConvNet(
            num_inputs=n_features,
            num_channels=[args.num_channels] * args.num_layers,
            kernel_size=args.kernel_size,
            dropout=args.dropout
        )
    elif args.encoder_decoder_model == "Transformer":
        model = Transformer(
            n_features=n_features,
            hidden_dim=args.hidden_dim,
            seq_len=args.input_window,
            output_len=args.forecast_horizon,
            narrow_attn_heads=args.narrow_attn_heads,
            num_layers=args.num_layers,
            dropout=args.dropout
        )

    return model


# ==============================================================================
# MAIN
# ==============================================================================
def main(args):
    device = args.device
    print(f"Usando dispositivo: {device}")

    # 1. Preparar directorios
    root_dir, checkpoints_dir, exp_name = get_experiment_paths(args)
    print(f"Experimento: {exp_name}")

    # 2. Cargar o Generar Datos
    data = load_cached_data(root_dir, force_reload=args.force_data)

    if data is None:
        x_train, y_train, x_val, y_val, scaler = generate_and_cache_data(args, root_dir)
    else:
        x_train, y_train, x_val, y_val, scaler = data

    # Pasar a dispositivo
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)

    # 3. Preparar Modelo y Entrenamiento
    model = build_model(args, n_features=x_train.shape[2], device=device)
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()

    # Scheduler opcional
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    # Instanciar Trainer (CORREGIDO)
    # ------------------------------------------------------------------
    trainer = StepByStep(
        model,
        loss_fn,
        optimizer,
        save_checkpoints=True,
        checkpoints_directory=checkpoints_dir + "/",
        checkpoint_context=vars(args),
        device=device
    )
    # Asignamos el scheduler manualmente porque el __init__ no lo acepta
    trainer.scheduler = scheduler
    # ------------------------------------------------------------------

    # DataLoaders
    train_data = TensorDataset(x_train, y_train)
    val_data = TensorDataset(x_val, y_val)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    trainer.set_loaders(train_loader, val_loader)

    print("Iniciando entrenamiento...")
    trainer.train(args.epochs)
    guardar_losses(trainer, root_dir)


def guardar_losses(trainer, root_dir):
    df_losses = pd.DataFrame({
        'epoch': range(1, len(trainer.losses) + 1),
        'train_loss': trainer.losses,
        'val_loss': trainer.val_losses
    })
    csv_path = os.path.join(root_dir, 'losses.csv')
    df_losses.to_csv(csv_path, index=False)
    print(f"--> [INFO] Historial de pérdidas guardado en: {csv_path}")

    # B) Guardar Gráfica
    plt.figure(figsize=(10, 6))
    plt.plot(trainer.losses, label='Train Loss', color='blue')
    plt.plot(trainer.val_losses, label='Val Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Curva de Entrenamiento')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plot_path = os.path.join(root_dir, 'loss_curve.png')
    plt.savefig(plot_path)
    print(f"--> [INFO] Gráfico de pérdidas guardado en: {plot_path}")

    print("Entrenamiento finalizado correctamente.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Datos
    parser.add_argument('--input_dataset', default='dataset_ia_ready.xlsx', type=str)
    parser.add_argument('--input_window', default=90, type=int)
    parser.add_argument('--forecast_horizon', default=30, type=int)
    parser.add_argument('--scaling_method', default='minmax', type=str) # Recomendado minmax para log
    parser.add_argument('--force_data', action='store_true')
    parser.add_argument('--use_log', action='store_true', help='Usar logaritmo en preprocesado')
    # Modelo
    parser.add_argument('--encoder_decoder_model', choices=['EncoderDecoder', 'TCN', 'Transformer'], default='EncoderDecoder')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    parser.add_argument('--epochs', default=150, type=int)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--dropout', default=0.0, type=float)
    parser.add_argument('--hidden_dim', default=64, type=int)
    parser.add_argument('--num_layers', default=1, type=int)
    parser.add_argument('--experiment_save_dir', default='./experiments', type=str)

    # Específicos
    parser.add_argument('--rnn_module', choices=['RNN', 'GRU', 'LSTM'], default='GRU')
    parser.add_argument('--teacher_forcing', default=0, type=float) # 0 para forzar al modelo a ser autónomo
    parser.add_argument('--normalization', default=None, type=str)
    parser.add_argument('--kernel_size', default=7, type=int)
    parser.add_argument('--num_channels', default=25, type=int)
    parser.add_argument('--narrow_attn_heads', default=0, type=int)

    args = parser.parse_args()
    main(args)