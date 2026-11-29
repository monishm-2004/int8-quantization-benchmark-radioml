import torch, torch.nn as nn, torch.nn.functional as F

class CNN(nn.Module):
    def __init__(s, c=64, n=11):
        super().__init__()
        ch = [2, c, c, 2*c, 2*c]
        s.convs = nn.ModuleList([nn.Sequential(nn.Conv1d(ch[i], ch[i+1], 5, padding=2),
                    nn.BatchNorm1d(ch[i+1]), nn.ReLU()) for i in range(4)])
        s.fc = nn.Linear(2*c, n)
    def forward(s, x):
        for i, cv in enumerate(s.convs):
            x = cv(x)
            if i < 3: x = F.max_pool1d(x, 2)
        return s.fc(x.mean(-1))

class Block(nn.Module):
    def __init__(s, d, h, ff, p=0.1):
        super().__init__()
        s.h = h
        s.n1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3*d); s.proj = nn.Linear(d, d)
        s.n2 = nn.LayerNorm(d); s.f1 = nn.Linear(d, ff); s.f2 = nn.Linear(ff, d)
        s.drop = nn.Dropout(p)
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + s.drop(s.proj(a))
        return x + s.drop(s.f2(F.gelu(s.f1(s.n2(x)))))

class TF(nn.Module):
    def __init__(s, d=64, h=4, L=4, ff=128, patch=8, n=11):
        super().__init__()
        s.embed = nn.Conv1d(2, d, patch, stride=patch)
        s.pos = nn.Parameter(torch.zeros(1, 128 // patch, d)); nn.init.normal_(s.pos, std=0.02)
        s.blocks = nn.ModuleList([Block(d, h, ff) for _ in range(L)])
        s.norm = nn.LayerNorm(d); s.fc = nn.Linear(d, n)
    def forward(s, x):
        x = s.embed(x).transpose(1, 2) + s.pos
        for b in s.blocks: x = b(x)
        return s.fc(s.norm(x).mean(1))
