

# import torch
# import torch.nn as nn
# import os
# import pickle

# # 🔥 device
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Using device:", device)

# # paths
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# data_path = os.path.join(BASE_DIR, "..", "data", "processed.txt")

# # load data
# with open(data_path, "r", encoding="utf-8") as f:
#     text = f.read()

# # vocab
# chars = sorted(list(set(text)))
# stoi = {ch: i for i, ch in enumerate(chars)}
# itos = {i: ch for i, ch in enumerate(chars)}

# # save vocab
# vocab_path = os.path.join(BASE_DIR, "..", "model", "vocab.pkl")
# with open(vocab_path, "wb") as f:
#     pickle.dump((chars, stoi, itos), f)

# data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

# # hyperparams
# vocab_size = len(chars)
# block_size = 128
# batch_size = 64
# embed_size = 256
# num_heads = 8
# epochs = 8

# # batch
# def get_batch():
#     ix = torch.randint(len(data) - block_size, (batch_size,))
#     x = torch.stack([data[i:i+block_size] for i in ix])
#     y = torch.stack([data[i+1:i+block_size+1] for i in ix])
#     return x.to(device), y.to(device)

# # 🔥 transformer block
# class TransformerModel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.embed = nn.Embedding(vocab_size, embed_size)
#         self.pos_embed = nn.Embedding(block_size, embed_size)

#         self.attn = nn.MultiheadAttention(embed_size, num_heads, batch_first=True)
#         self.ln1 = nn.LayerNorm(embed_size)

#         self.ff = nn.Sequential(
#             nn.Linear(embed_size, embed_size * 2),
#             nn.ReLU(),
#             nn.Linear(embed_size * 2, embed_size)
#         )
#         self.ln2 = nn.LayerNorm(embed_size)

#         self.fc = nn.Linear(embed_size, vocab_size)

#     def forward(self, x):
#         B, T = x.shape

#         tok = self.embed(x)
#         pos = self.pos_embed(torch.arange(T, device=device))

#         x = tok + pos

#         # causal mask
#         mask = torch.triu(torch.ones(T, T), diagonal=1).bool().to(device)

#         attn_out, _ = self.attn(x, x, x, attn_mask=mask)
#         x = self.ln1(x + attn_out)

#         ff_out = self.ff(x)
#         x = self.ln2(x + ff_out)

#         return self.fc(x)

# model = TransformerModel().to(device)

# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# loss_fn = nn.CrossEntropyLoss()

# print("🚀 Training Transformer...")

# for epoch in range(epochs):
#     total_loss = 0

#     for step in range(1000):
#         x, y = get_batch()

#         logits = model(x)
#         loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#         if step % 100 == 0:
#             print(f"Epoch {epoch}, Step {step}, Loss {loss.item():.4f}")

#     print(f"✅ Epoch {epoch}, Avg Loss {total_loss/1000:.4f}")

# # save model
# model_path = os.path.join(BASE_DIR, "..", "model", "transformer.pth")
# torch.save(model.state_dict(), model_path)

# print("💾 Transformer saved!")





import torch
import torch.nn as nn
import os
import pickle
import math

# ── device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

torch.backends.cudnn.benchmark = True
# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
data_path  = os.path.join(BASE_DIR, "..", "data", "processed.txt")
model_dir  = os.path.join(BASE_DIR, "..", "model")
os.makedirs(model_dir, exist_ok=True)

# ── data ──────────────────────────────────────────────────────────────────────
with open(data_path, "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
stoi  = {ch: i for i, ch in enumerate(chars)}
itos  = {i: ch for i, ch in enumerate(chars)}

with open(os.path.join(model_dir, "vocab.pkl"), "wb") as f:
    pickle.dump((chars, stoi, itos), f)

data      = torch.tensor([stoi[c] for c in text], dtype=torch.long)
vocab_size = len(chars)
print(f"Vocab size: {vocab_size}  |  Dataset chars: {len(data):,}")

# ── hyperparams ───────────────────────────────────────────────────────────────
block_size = 256        # longer context window (was 128)
batch_size = 32         # safe for most GPUs; lower to 16 if OOM
embed_size = 256
num_heads  = 8
n_layers   = 6          # KEY FIX: was 1, now 6 stacked blocks
dropout    = 0.1

epochs          = 80
steps_per_epoch = 2000  # 40,000 total steps
eval_interval   = 500   # print loss every N steps
lr              = 3e-4

# ── batching ──────────────────────────────────────────────────────────────────
def get_batch():
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x  = torch.stack([data[i : i + block_size]     for i in ix])
    y  = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

# ── model ─────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """Single transformer block with pre-norm (more stable than post-norm)."""

    def __init__(self):
        super().__init__()
        self.ln1  = nn.LayerNorm(embed_size)
        self.attn = nn.MultiheadAttention(
            embed_size, num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.ln2  = nn.LayerNorm(embed_size)
        self.ff   = nn.Sequential(
            nn.Linear(embed_size, embed_size * 4),  # 4× width (was 2×)
            nn.GELU(),                               # GELU > ReLU for transformers
            nn.Linear(embed_size * 4, embed_size),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        # pre-norm attention (residual around it)
        normed    = self.ln1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask, is_causal=False)
        x = x + self.drop(attn_out)

        # pre-norm feed-forward
        x = x + self.ff(self.ln2(x))
        return x


class TransformerModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, embed_size)
        self.pos_embed = nn.Embedding(block_size, embed_size)
        self.drop      = nn.Dropout(dropout)

        # 6 stacked transformer blocks
        self.blocks    = nn.ModuleList([TransformerBlock() for _ in range(n_layers)])

        self.ln_f      = nn.LayerNorm(embed_size)   # final layer norm
        self.fc        = nn.Linear(embed_size, vocab_size, bias=False)

        # weight tying (token embed ↔ output projection) — standard GPT trick
        self.tok_embed.weight = self.fc.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        B, T = x.shape
        assert T <= block_size, f"Sequence length {T} exceeds block_size {block_size}"

        tok = self.tok_embed(x)
        pos = self.pos_embed(torch.arange(T, device=device))
        x   = self.drop(tok + pos)

        # causal mask: upper triangle = -inf so future tokens are invisible
        mask = torch.triu(
            torch.full((T, T), float('-inf'), device=device),
            diagonal=1
        )

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        return self.fc(x)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── training ──────────────────────────────────────────────────────────────────
model = TransformerModel().to(device)
print(f"Model parameters: {model.count_params():,}")

optimizer  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
total_steps = epochs * steps_per_epoch
scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
loss_fn    = nn.CrossEntropyLoss()

print(f"\n🚀 Training for {epochs} epochs × {steps_per_epoch} steps = {total_steps:,} total steps\n")

global_step = 0

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for step in range(steps_per_epoch):
        x, y = get_batch()

        logits = model(x)                                      # (B, T, vocab)
        loss   = loss_fn(logits.view(-1, vocab_size), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
        optimizer.step()
        scheduler.step()

        total_loss  += loss.item()
        global_step += 1

        if step % eval_interval == 0:
            cur_lr = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch+1:02d} | Step {step:04d} | "
                  f"Loss {loss.item():.4f} | LR {cur_lr:.2e}")

    avg = total_loss / steps_per_epoch
    print(f"✅ Epoch {epoch+1:02d} complete — Avg Loss: {avg:.4f}\n")

    if (epoch + 1) % 10 == 0:
        torch.save(model.state_dict(),
               os.path.join(model_dir, f"backup_ep{epoch+1}.pth"))

    # save checkpoint every epoch
    ckpt_path = os.path.join(model_dir, f"transformer_ep{epoch+1:02d}.pth")
    torch.save(model.state_dict(), ckpt_path)

# save final model
torch.save(model.state_dict(), os.path.join(model_dir, "transformer.pth"))
print("💾 Final model saved to model/transformer.pth")