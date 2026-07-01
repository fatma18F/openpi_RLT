import torch
import torch.nn as nn


class RLTEncoderLayerWithAttn(nn.Module):
    def __init__(self, d_model, n_heads, ff, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None, return_attn=False):
        """
        x: [B, M+1, D]
        key_padding_mask: [B, M+1], True = ignore
        """
        x_norm = self.norm1(x)

        attn_out, attn_weights = self.self_attn(
            query=x_norm,
            key=x_norm,
            value=x_norm,
            key_padding_mask=key_padding_mask,
            need_weights=return_attn,
            average_attn_weights=False,
        )
        # attn_weights: [B, heads, M+1, M+1]

        x = x + self.dropout1(attn_out)
        x = x + self.dropout2(self.ff(self.norm2(x)))

        if return_attn:
            return x, attn_weights

        return x, None
    

class RLTokenAutoencoder(nn.Module):
    def __init__(
        self,
        d_model: int = 2048,
        d_rl: int = 256,
        n_enc_layers: int = 2,
        n_dec_layers: int = 2,
        n_heads: int = 8,
        ff: int = 2048,
        dropout: float = 0.0,
        autoregressive: bool = True,
        max_len: int = 1024,   # should be >= max prefix length
    ):
        super().__init__()
        self.d_model = d_model
        self.d_rl = d_rl
        self.autoregressive = autoregressive
        self.max_len = max_len

        self.e_rl = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.encoder = nn.ModuleList([
            RLTEncoderLayerWithAttn(
                d_model=d_model,
                n_heads=n_heads,
                ff=ff,
                dropout=dropout,
            )
            for _ in range(n_enc_layers)
        ])

        self.to_rl = nn.Linear(d_model, d_rl)

        self.from_rl = nn.Linear(d_rl, d_model)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(dec_layer, n_dec_layers)
        self.head = nn.Linear(d_model, d_model)

        self.bos = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Needed for parallel reconstruction.
        self.query_pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def encode(
        self,
        z: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        z: [B, M, d_model]
        key_padding_mask: [B, M], True = ignore

        Returns:
            z_rl: [B, d_rl]
            rl_to_prefix_attn: [B, heads, M] if return_attn=True
        """
        B, M, _ = z.shape

        e = self.e_rl.expand(B, -1, -1)
        seq = torch.cat([z, e], dim=1)  # [B, M+1, D]

        if key_padding_mask is not None:
            rl_valid = torch.zeros(B, 1, dtype=torch.bool, device=z.device)
            kpm = torch.cat([key_padding_mask, rl_valid], dim=1)
        else:
            kpm = None

        last_attn = None
        for layer in self.encoder:
            seq, attn = layer(
                seq,
                key_padding_mask=kpm,
                return_attn=return_attn,
            )
            if attn is not None:
                last_attn = attn

        z_rl = self.to_rl(seq[:, -1])

        if return_attn:
            # last_attn: [B, heads, M+1, M+1]
            # take query = <rl> position, keys = prefix positions only
            rl_to_prefix_attn = last_attn[:, :, -1, :M]  # [B, heads, M]
            return z_rl, rl_to_prefix_attn

        return z_rl, None

    def decode(self, z_rl: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
        B, M, _ = z_target.shape
        memory = self.from_rl(z_rl).unsqueeze(1)  # [B, 1, D]

        if self.autoregressive:
            bos = self.bos.expand(B, -1, -1)
            dec_in = torch.cat([bos, z_target[:, :-1]], dim=1)
            causal = nn.Transformer.generate_square_subsequent_mask(
                M,
                device=z_rl.device,
            )
            out = self.decoder(
                tgt=dec_in,
                memory=memory,
                tgt_mask=causal,
            )
        else:
            if M > self.max_len:
                raise ValueError(f"M={M} exceeds max_len={self.max_len}")

            queries = self.bos.expand(B, M, -1) + self.query_pos[:, :M]
            out = self.decoder(
                tgt=queries,
                memory=memory,
            )

        return self.head(out)

    def reconstruction_loss(self, recon, z, pad_mask=None):
        """
        recon: [B, M, D]
        z: [B, M, D]
        pad_mask: [B, M], True = valid
        """
        # I recommend per-dimension MSE so loss is O(1), not O(2048).
        per_token_mse = ((recon.float() - z.float()) ** 2).mean(dim=-1)  # [B, M]

        if pad_mask is not None:
            m = pad_mask.float()
            per_token_mse = per_token_mse * m
            loss_per_sample = per_token_mse.sum(dim=1) / m.sum(dim=1).clamp(min=1)
            return loss_per_sample.mean()

        return per_token_mse.mean()

    def forward(
        self,
        z: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        z = z.detach()

        key_padding = (~pad_mask.bool()) if pad_mask is not None else None

        z_rl, rl_to_prefix_attn = self.encode(
            z,
            key_padding_mask=key_padding,
            return_attn=return_attn,
        )

        recon = self.decode(z_rl, z)
        loss = self.reconstruction_loss(recon, z, pad_mask)

        if return_attn:
            aux = {
                "rl_to_prefix_attn": rl_to_prefix_attn,
            }
            return z_rl, recon, loss, aux

        return z_rl, recon, loss