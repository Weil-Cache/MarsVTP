import torch
import torch.nn as nn
import torch.nn.functional as F


def _window_partition(x, window_size):
    batch, height, width, channels = x.shape
    x = x.view(
        batch,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size * window_size, channels)


def _window_reverse(windows, window_size, height, width, batch):
    channels = windows.shape[-1]
    x = windows.view(
        batch,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        channels,
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(batch, height, width, channels)


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, dropout=0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"hidden_dim={dim} must be divisible by swin_num_heads={num_heads}")
        self.dim = int(dim)
        self.window_size = int(window_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        table_size = (2 * self.window_size - 1) * (2 * self.window_size - 1)
        self.relative_position_bias_table = nn.Parameter(torch.zeros(table_size, self.num_heads))

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(self.window_size),
                torch.arange(self.window_size),
            )
        )
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index, persistent=False)

        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        nn.init.normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask=None):
        batch_windows, token_count, channels = x.shape
        qkv = self.qkv(x).reshape(batch_windows, token_count, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        relative_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(token_count, token_count, -1)
        relative_bias = relative_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_bias.unsqueeze(0)

        if mask is not None:
            num_windows = mask.shape[0]
            attn = attn.view(batch_windows // num_windows, num_windows, self.num_heads, token_count, token_count)
            attn = attn + mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(-1, self.num_heads, token_count, token_count)

        attn = self.attn_drop(F.softmax(attn, dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(batch_windows, token_count, channels)
        return self.proj_drop(self.proj(x))


class SwinBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=5, shift_size=0, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        if shift_size >= window_size:
            raise ValueError("shift_size must be smaller than window_size")
        self.dim = int(dim)
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dropout=dropout)

    def _build_shift_mask(self, height, width, device):
        if self.shift_size == 0:
            return None

        img_mask = torch.zeros((1, height, width, 1), device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        count = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                img_mask[:, h_slice, w_slice, :] = count
                count += 1
        mask_windows = _window_partition(img_mask, self.window_size).squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x):
        batch, height, width, channels = x.shape
        shortcut = x
        x = self.norm1(x)

        pad_h = (self.window_size - height % self.window_size) % self.window_size
        pad_w = (self.window_size - width % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        padded_h, padded_w = height + pad_h, width + pad_w

        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self._build_shift_mask(padded_h, padded_w, x.device)
        else:
            shifted = x
            attn_mask = None

        windows = _window_partition(shifted, self.window_size)
        windows = self.attn(windows, mask=attn_mask)
        shifted = _window_reverse(windows, self.window_size, padded_h, padded_w, batch)

        if self.shift_size > 0:
            x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted
        x = x[:, :height, :width, :]

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class HSIVisualEncoder(nn.Module):
    def __init__(
        self,
        num_bands,
        embedding_dim=128,
        hidden_dim=64,
        depth=4,
        num_heads=4,
        window_size=5,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        self.num_bands = int(num_bands)
        self.hidden_dim = int(hidden_dim)
        self.spectral_embed = nn.Sequential(
            nn.Linear(self.num_bands, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                SwinBlock(
                    dim=self.hidden_dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if block_idx % 2 == 0 else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for block_idx in range(int(depth))
            ]
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.proj = nn.Sequential(
            nn.Linear(self.hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, x):
        x = x.permute(0, 2, 3, 1).contiguous()
        feat = self.spectral_embed(x)
        for block in self.blocks:
            feat = block(feat)
        feat = self.norm(feat).mean(dim=(1, 2))
        return F.normalize(self.proj(feat), dim=-1)
