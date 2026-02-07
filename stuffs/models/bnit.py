import torch
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import Tensor, einsum, nn

if __name__ != "__main__":
    from config import cfg


def pair(t):
    return t if isinstance(t, tuple) else (t, t)


def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


class PreNorm(nn.Module):
    def __init__(self, num_tokens, dim, fn):
        super().__init__()
        self.dim = dim
        self.num_tokens = num_tokens
        self.norm = nn.BatchNorm1d(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(torch.transpose(self.norm(torch.transpose(x, 1, 2)), 1, 2), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, num_patches, hidden_dim, dropout=0.0):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_patches = num_patches

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, num_patches, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.num_patches = num_patches
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dim = dim
        self.inner_dim = inner_dim
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(self.dim, self.inner_dim * 3, bias=False)
        init_weights(self.to_qkv)
        self.to_out = (
            nn.Sequential(
                nn.Linear(self.inner_dim, self.dim),
                nn.Dropout(dropout),
            )
            if project_out
            else nn.Identity()
        )

    def forward(self, x):
        b, n, _ = x.shape
        h = self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), qkv)

        dots = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale

        attn = self.attend(dots)
        out = einsum("b h i j, b h j d -> b h i d", attn, v)

        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)

    def flops(self):
        flops = 0
        if not self.is_coord:
            flops += self.dim * self.inner_dim * 3 * (self.num_patches + 1)
        else:
            flops += (self.dim + 2) * self.inner_dim * 3 * self.num_patches
            flops += self.dim * self.inner_dim * 3


class ViTLayer(nn.Module):
    def __init__(self, num_patches, dim, heads, dim_head, mlp_dim_ratio, dropout):
        super().__init__()
        self.attn = PreNorm(
            num_patches,
            dim,
            Attention(dim, num_patches, heads=heads, dim_head=dim_head, dropout=dropout),
        )
        self.ff = PreNorm(
            num_patches,
            dim,
            FeedForward(dim, num_patches, dim * mlp_dim_ratio, dropout=dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.attn(x) + x
        x = self.ff(x) + x
        return x


class ViTBN(nn.Module):
    def __init__(
        self,
        *,
        img_size,
        patch_size,
        num_classes,
        dim,
        depth,
        heads,
        mlp_dim_ratio,
        channels,
        dim_head,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        image_height, image_width = pair(img_size)
        patch_height, patch_width = pair(patch_size)
        self.num_patches = (image_height // patch_height) * (image_width // patch_width)
        self.patch_dim = channels * patch_height * patch_width
        self.dim = dim
        self.num_classes = num_classes
        self.to_patch_embedding = nn.Sequential(
            Rearrange(
                "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                p1=patch_height,
                p2=patch_width,
            ),
            nn.Linear(self.patch_dim, self.dim),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, self.dim))

        self.cls_token = nn.Parameter(torch.randn(1, 1, self.dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.stage_info = (depth // 3,) * 3

        def _get_stage(stage_len: int):
            return nn.Sequential(
                *[ViTLayer(self.num_patches, dim, heads, dim_head, mlp_dim_ratio, dropout) for _ in range(stage_len)]
            )

        self.stage1 = _get_stage(self.stage_info[0])
        self.stage2 = _get_stage(self.stage_info[1])
        self.stage3 = _get_stage(self.stage_info[2])

        self.mlp_head = nn.Sequential(nn.BatchNorm1d(self.dim), nn.Linear(self.dim, self.num_classes))

        self.apply(init_weights)

    def forward(self, img):
        x = self.to_patch_embedding(img)

        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, "() n d -> b n d", b=b)

        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, : (n + 1)]
        x = self.dropout(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        return self.mlp_head(x[:, 0])


__all__ = ["bnit_old"]


def bnit_old(**kwargs):
    img_size = cfg.img_size
    patch_size = 4 if img_size == 32 else 8
    return ViTBN(
        img_size=img_size,
        patch_size=patch_size,
        num_classes=cfg.num_classes,
        dim=192,
        depth=9,
        heads=12,
        mlp_dim_ratio=2,
        channels=3,
        dim_head=16,
    )


if __name__ == "__main__":
    pass
