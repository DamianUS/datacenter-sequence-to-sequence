import torch
import torch.nn as nn


def create_encoder_decoder_model(n_features, hidden_dim, rnn_module, num_layers, input_len, output_len,
                                 teacher_forcing_ratio, dropout=0, normalization=None, narrow_attn_heads=0,
                                 device='cuda'):
    """
    Crea el modelo Encoder-Decoder correctamente configurado para longitudes de entrada/salida distintas.
    """

    # Selección del módulo RNN
    if rnn_module == 'GRU':
        rnn_layer = nn.GRU
    elif rnn_module == 'LSTM':
        rnn_layer = nn.LSTM
    else:
        rnn_layer = nn.RNN

    encoder = Encoder(n_features=n_features, hidden_dim=hidden_dim, rnn_layer=rnn_layer,
                      num_rnn_layers=num_layers, dropout=dropout, normalization=normalization)

    decoder = Decoder(n_features=n_features, hidden_dim=hidden_dim, rnn_layer=rnn_layer,
                      num_rnn_layers=num_layers, dropout=dropout, normalization=normalization,
                      narrow_attn_heads=narrow_attn_heads)

    # AQUÍ ESTABA EL ERROR: Pasamos output_len explícitamente
    model = EncoderDecoder(encoder=encoder, decoder=decoder, input_len=input_len, target_len=output_len,
                           teacher_forcing_prob=teacher_forcing_ratio, device=device)

    return model


class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, input_len, target_len, teacher_forcing_prob=0.5, device='cuda'):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.input_len = input_len
        self.target_len = target_len  # Longitud de predicción (30)
        self.teacher_forcing_prob = teacher_forcing_prob
        self.device = device

    def forward(self, source, target=None):
        # source shape: (batch, input_len, features)
        batch_size = source.shape[0]

        # 1. ENCODER
        # El encoder procesa toda la secuencia histórica
        encoder_output, encoder_hidden = self.encoder(source)

        # 2. DECODER
        # El decoder necesita un estado inicial.
        # Preparamos el input inicial del decoder (último paso del encoder)
        decoder_input = source[:, -1:, :]
        decoder_hidden = encoder_hidden

        outputs = []

        # Generamos paso a paso los 30 días futuros
        for i in range(self.target_len):
            # Paso del decoder
            decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden, encoder_output)
            outputs.append(decoder_output)

            # Decidir el siguiente input (Teacher Forcing vs Autoregresivo)
            # Si estamos entrenando y hay target, a veces usamos el dato real
            if self.training and target is not None and torch.rand(1).item() < self.teacher_forcing_prob:
                decoder_input = target[:, i:i + 1, :]
            else:
                # Si no, usamos nuestra propia predicción como input del siguiente paso
                decoder_input = decoder_output.detach()  # Detach para evitar backprop infinito en autoregresión pura si fuera necesario, aunque aquí solemos querer gradientes.
                # Nota: En PyTorch standard seq2seq a veces se deja el gradiente.
                decoder_input = decoder_output

                # Concatenamos todos los pasos: (Batch, Target_Len, Features)
        outputs = torch.cat(outputs, dim=1)
        return outputs


class Encoder(nn.Module):
    def __init__(self, n_features, hidden_dim, rnn_layer, num_rnn_layers=1, dropout=0, normalization=None):
        super().__init__()
        self.rnn = rnn_layer(input_size=n_features, hidden_size=hidden_dim,
                             num_layers=num_rnn_layers, batch_first=True, dropout=dropout if num_rnn_layers > 1 else 0)
        self.normalization = normalization

    def forward(self, x):
        # x: (batch, seq, features)
        output, hidden = self.rnn(x)
        return output, hidden


class Decoder(nn.Module):
    def __init__(self, n_features, hidden_dim, rnn_layer, num_rnn_layers=1, dropout=0, normalization=None,
                 narrow_attn_heads=0):
        super().__init__()
        self.rnn = rnn_layer(input_size=n_features, hidden_size=hidden_dim,
                             num_layers=num_rnn_layers, batch_first=True, dropout=dropout if num_rnn_layers > 1 else 0)

        # Capa final para convertir estado oculto -> predicción de features
        self.regression = nn.Linear(hidden_dim, n_features)

    def forward(self, x, hidden, encoder_output=None):
        # x: (batch, 1, features) -> Un solo paso de tiempo
        output, hidden = self.rnn(x, hidden)

        # Proyección lineal para obtener los valores de las cuentas
        prediction = self.regression(output)

        return prediction, hidden