import torch
import torch.nn as nn
import numpy as np
import math


class PositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Término divisor para las frecuencias senoidales
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x: (Batch, Seq_Len, Hidden_Dim)
        # Sumamos la codificación posicional al embedding
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class Transformer(nn.Module):
    def __init__(self, n_features, hidden_dim=128, seq_len=90, output_len=30, narrow_attn_heads=4, num_layers=4,
                 dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.output_len = output_len
        self.n_features = n_features
        self.hidden_dim = hidden_dim

        # 1. Proyección de Entrada: Convierte tus Features (ej. 12) a Hidden Dim (ej. 128)
        self.input_proj = nn.Linear(n_features, hidden_dim)

        # 2. Positional Encoding: Para que el modelo sepa el orden de los días
        self.pos_encoder = PositionalEncoding(max_len=seq_len, d_model=hidden_dim, dropout=dropout)

        # 3. Transformer Encoder: El cerebro que procesa la historia
        # batch_first=True es vital porque tus datos vienen como (Batch, Tiempo, Features)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=narrow_attn_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # 4. Proyección de Salida (Decoder simple):
        # Toma el vector de contexto y predice TODOS los días futuros de golpe.
        # Salida esperada: output_len * n_features
        self.output_proj = nn.Linear(hidden_dim, output_len * n_features)

    def forward(self, x):
        # x shape original: (Batch, 90, n_features)

        # A. Proyectar a espacio latente
        x = self.input_proj(x)  # -> (Batch, 90, hidden_dim)

        # B. Agregar información de posición
        x = self.pos_encoder(x)

        # C. Pasar por el Transformer (Atención)
        x = self.transformer_encoder(x)  # -> (Batch, 90, hidden_dim)

        # D. Obtener el "Vector Resumen"
        # Tomamos el último paso de tiempo (t=90) que ya ha "visto" a todos los anteriores gracias a la atención.
        last_step_representation = x[:, -1, :]  # -> (Batch, hidden_dim)

        # E. Proyectar al futuro
        prediction = self.output_proj(last_step_representation)  # -> (Batch, 30 * n_features)

        # F. Reordenar para que coincida con Y_train (Batch, 30, n_features)
        prediction = prediction.view(-1, self.output_len, self.n_features)

        return prediction