"""Conditional GAN for single ECG beats, following Delaney et al. (2019).

Generator   : two BiLSTM layers (50 hidden units; forward and backward outputs
              summed at every time step) + a fully connected layer applied per
              time step. Input is a noise sequence z in R^T drawn from N(0, 1).
Discriminator: stacked Conv-ReLU-MaxPool blocks (4 for ECG, as in the paper's
              "4CNN" discriminator), an optional minibatch-discrimination layer
              (Salimans et al. 2016) and a fully connected output.

Deviation from the paper (see proposal): both networks are *class-conditional*
(cGAN, Mirza & Osindero 2014). The generator receives a learned label embedding
concatenated to the noise at every time step; the discriminator receives the
label as one-hot channels concatenated to the signal.
"""

from __future__ import annotations

import torch
from torch import nn

# Paper Table 2 (4CNN discriminator): (out_channels, conv_k, conv_s, pool_k, pool_s)
PAPER_4CNN = ((3, 3, 1, 3, 1), (5, 3, 1, 3, 2), (8, 3, 2, 3, 2), (12, 5, 2, 5, 2))
# Paper Table 1 (2CNN discriminator used for sine waves); 1CNN = its first block
PAPER_2CNN = ((10, 3, 1, 3, 2), (5, 3, 1, 3, 2))
PAPER_1CNN = PAPER_2CNN[:1]
DISC_LAYERS = {"paper_4cnn": PAPER_4CNN, "paper_2cnn": PAPER_2CNN, "paper_1cnn": PAPER_1CNN}


def build_gan(seq_len: int, model_cfg: dict, n_classes: int = 3):
    """Create (generator, discriminator) from the ``gan.model`` config section."""
    G = BiLSTMGenerator(seq_len, n_classes, model_cfg["noise_dim"], model_cfg["embed_dim"],
                        model_cfg["hidden"], model_cfg["num_layers"])
    D = CNNDiscriminator(seq_len, n_classes, DISC_LAYERS[model_cfg["disc_layers"]],
                         model_cfg["minibatch_kernels"], model_cfg["minibatch_kernel_dim"])
    return G, D


def load_generator(path, map_location="cpu") -> "BiLSTMGenerator":
    """Rebuild a trained generator from a checkpoint written by GANTrainer.save."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    G, _ = build_gan(ckpt["seq_len"], ckpt["model_config"], ckpt["n_classes"])
    G.load_state_dict(ckpt["G"])
    return G.eval()


class BiLSTMGenerator(nn.Module):
    def __init__(self, seq_len: int, n_classes: int = 3, noise_dim: int = 1,
                 embed_dim: int = 8, hidden: int = 50, num_layers: int = 2,
                 output_activation: str = "tanh"):
        super().__init__()
        self.seq_len, self.noise_dim, self.hidden = seq_len, noise_dim, hidden
        self.n_classes = n_classes
        self.embed = nn.Embedding(n_classes, embed_dim)
        self.lstms = nn.ModuleList(
            nn.LSTM(noise_dim + embed_dim if i == 0 else hidden, hidden,
                    batch_first=True, bidirectional=True)
            for i in range(num_layers)
        )
        self.fc = nn.Linear(hidden, 1)
        self.out_act = nn.Tanh() if output_activation == "tanh" else nn.Identity()

    def sample_noise(self, n: int, device=None) -> torch.Tensor:
        return torch.randn(n, self.seq_len, self.noise_dim, device=device)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """z: (B, T, noise_dim), labels: (B,) -> beats (B, T)."""
        cond = self.embed(labels).unsqueeze(1).expand(-1, z.size(1), -1)
        h = torch.cat([z, cond], dim=-1)
        for lstm in self.lstms:
            out, _ = lstm(h)
            h = out[..., :self.hidden] + out[..., self.hidden:]  # sum directions
        return self.out_act(self.fc(h).squeeze(-1))

    @torch.no_grad()
    def generate(self, labels: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
        """Generate one beat per label (eval mode, chunked)."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        outs = []
        for i in range(0, len(labels), batch_size):
            lb = labels[i:i + batch_size].to(device)
            outs.append(self(self.sample_noise(len(lb), device), lb).cpu())
        self.train(was_training)
        return torch.cat(outs) if outs else torch.empty(0, self.seq_len)


class MinibatchDiscrimination(nn.Module):
    """o(x_i)_b = sum_{j != i} exp(-||M_i,b - M_j,b||_L1), concatenated to the input.

    T is initialised from N(0, 1) as in the paper.
    """

    def __init__(self, in_features: int, n_kernels: int, kernel_dim: int = 3):
        super().__init__()
        self.n_kernels, self.kernel_dim = n_kernels, kernel_dim
        self.T = nn.Parameter(torch.randn(in_features, n_kernels * kernel_dim))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        M = (f @ self.T).view(-1, self.n_kernels, self.kernel_dim)           # (N, B, C)
        l1 = (M.unsqueeze(0) - M.unsqueeze(1)).abs().sum(-1)                  # (N, N, B)
        o = torch.exp(-l1).sum(1) - 1.0                                       # drop self-term
        return torch.cat([f, o], dim=1)


class CNNDiscriminator(nn.Module):
    def __init__(self, seq_len: int, n_classes: int = 3, layers=PAPER_4CNN,
                 minibatch_kernels: int = 0, minibatch_kernel_dim: int = 3):
        super().__init__()
        self.n_classes = n_classes
        blocks, c_in = [], 1 + n_classes
        for c_out, ck, cs, pk, ps in layers:
            blocks += [nn.Conv1d(c_in, c_out, ck, stride=cs), nn.ReLU(inplace=True),
                       nn.MaxPool1d(pk, stride=ps)]
            c_in = c_out
        self.features = nn.Sequential(*blocks, nn.Flatten())
        with torch.no_grad():
            n_feat = self.features(torch.zeros(1, 1 + n_classes, seq_len)).shape[1]
        self.n_features = n_feat
        self.mbd = (MinibatchDiscrimination(n_feat, minibatch_kernels, minibatch_kernel_dim)
                    if minibatch_kernels > 0 else None)
        self.fc = nn.Linear(n_feat + max(minibatch_kernels, 0), 1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """x: (B, T) or (B, 1, T); returns raw logits/critic scores of shape (B,)."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        onehot = nn.functional.one_hot(labels, self.n_classes).to(x.dtype)
        h = torch.cat([x, onehot.unsqueeze(-1).expand(-1, -1, x.size(-1))], dim=1)
        f = self.features(h)
        if self.mbd is not None:
            f = self.mbd(f)
        return self.fc(f).squeeze(-1)
