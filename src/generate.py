# # import torch
# # import torch.nn as nn
# # import numpy as np
# # import os
# # import pickle

# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# # # 🔥 LOAD VOCAB (CRITICAL FIX)
# # vocab_path = os.path.join(BASE_DIR, "..", "model", "vocab.pkl")
# # with open(vocab_path, "rb") as f:
# #     chars, char_to_ix, ix_to_char = pickle.load(f)

# # vocab_size = len(chars)

# # class CharRNN(nn.Module):
# #     def __init__(self, vocab_size, embed_size, hidden_size):
# #         super().__init__()
# #         self.embedding = nn.Embedding(vocab_size, embed_size)
# #         self.rnn = nn.LSTM(embed_size, hidden_size, batch_first=True)
# #         self.fc = nn.Linear(hidden_size, vocab_size)

# #     def forward(self, x, hidden):
# #         x = self.embedding(x)
# #         out, hidden = self.rnn(x, hidden)
# #         out = self.fc(out)
# #         return out, hidden

# # model = CharRNN(vocab_size, 128, 512).to(device)

# # model_path = os.path.join(BASE_DIR, "..", "model", "model.pth")
# # model.load_state_dict(torch.load(model_path, map_location=device))
# # model.eval()

# # def generate(start="In the ", length=300, temperature=0.7):
# #     input_seq = torch.tensor([[char_to_ix.get(c, 0) for c in start]]).to(device)

# #     hidden = None
# #     result = start

# #     for _ in range(length):
# #         output, hidden = model(input_seq, hidden)

# #         logits = output[:, -1, :] / temperature
# #         probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]

# #         # 🔥 TOP-K sampling
# #         top_k = 5
# #         top_indices = probs.argsort()[-top_k:]
# #         top_probs = probs[top_indices]
# #         top_probs = top_probs / top_probs.sum()

# #         char_index = np.random.choice(top_indices, p=top_probs)

# #         result += ix_to_char[char_index]
# #         input_seq = torch.tensor([[char_index]]).to(device)

# #     return result

# # if __name__ == "__main__":
# #     print(generate())




# import torch
# import torch.nn as nn
# import numpy as np
# import os
# import pickle

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# # load vocab
# with open(os.path.join(BASE_DIR, "..", "model", "vocab.pkl"), "rb") as f:
#     chars, stoi, itos = pickle.load(f)

# vocab_size = len(chars)
# block_size = 128
# embed_size = 256
# num_heads = 8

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

#         mask = torch.triu(torch.ones(T, T), diagonal=1).bool().to(device)

#         attn_out, _ = self.attn(x, x, x, attn_mask=mask)
#         x = self.ln1(x + attn_out)

#         ff_out = self.ff(x)
#         x = self.ln2(x + ff_out)

#         return self.fc(x)

# model = TransformerModel().to(device)
# model.load_state_dict(torch.load(os.path.join(BASE_DIR, "..", "model", "transformer.pth"), map_location=device))
# model.eval()

# # 🔥 generate
# def generate(start="In the ", length=300, temperature=0.7, top_k=5):
#     context = torch.tensor([[stoi.get(c, 0) for c in start]], device=device)

#     result = start

#     for _ in range(length):
#         context_cond = context[:, -block_size:]
#         logits = model(context_cond)

#         logits = logits[:, -1, :] / temperature
#         probs = torch.softmax(logits, dim=-1).cpu().detach().numpy()[0]

#         # 🔥 top-k sampling
#         top_indices = probs.argsort()[-top_k:]
#         top_probs = probs[top_indices]
#         top_probs = top_probs / top_probs.sum()

#         idx = np.random.choice(top_indices, p=top_probs)

#         result += itos[idx]
#         context = torch.cat([context, torch.tensor([[idx]], device=device)], dim=1)

#     # formatting
#     result = result.replace(". ", ".\n")

#     return result


# if __name__ == "__main__":
#     print(generate())




import torch
import torch.nn as nn
import numpy as np
import os
import pickle
import argparse

# ── device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
model_dir  = os.path.join(BASE_DIR, "..", "model")

# ── vocab ─────────────────────────────────────────────────────────────────────
with open(os.path.join(model_dir, "vocab.pkl"), "rb") as f:
    chars, stoi, itos = pickle.load(f)

vocab_size = len(chars)

# ── must match train.py exactly ───────────────────────────────────────────────
block_size = 256
embed_size = 256
num_heads  = 8
n_layers   = 6
dropout    = 0.1

# ── model (identical to train.py) ─────────────────────────────────────────────

class TransformerBlock(nn.Module):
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
            nn.Linear(embed_size, embed_size * 4),
            nn.GELU(),
            nn.Linear(embed_size * 4, embed_size),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        normed       = self.ln1(x)
        attn_out, _  = self.attn(normed, normed, normed, attn_mask=mask, is_causal=False)
        x = x + self.drop(attn_out)
        x = x + self.ff(self.ln2(x))
        return x


class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, embed_size)
        self.pos_embed = nn.Embedding(block_size, embed_size)
        self.drop      = nn.Dropout(dropout)
        self.blocks    = nn.ModuleList([TransformerBlock() for _ in range(n_layers)])
        self.ln_f      = nn.LayerNorm(embed_size)
        self.fc        = nn.Linear(embed_size, vocab_size, bias=False)
        self.tok_embed.weight = self.fc.weight

    def forward(self, x):
        B, T = x.shape
        tok  = self.tok_embed(x)
        pos  = self.pos_embed(torch.arange(T, device=device))
        x    = self.drop(tok + pos)

        mask = torch.triu(
            torch.full((T, T), float('-inf'), device=device),
            diagonal=1
        )
        for block in self.blocks:
            x = block(x, mask)

        return self.fc(self.ln_f(x))


# ── load weights ──────────────────────────────────────────────────────────────
model = TransformerModel().to(device)
model.load_state_dict(
    torch.load(os.path.join(model_dir, "transformer.pth"), map_location=device)
)
model.eval()


# ── sampling helpers ──────────────────────────────────────────────────────────

def top_k_sample(logits, k=40):
    """Keep only the top-k logits, zero the rest, then sample."""
    values, _ = torch.topk(logits, k)
    threshold  = values[:, -1, None]           # kth largest
    logits     = logits.masked_fill(logits < threshold, float('-inf'))
    probs      = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def top_p_sample(logits, p=0.92):
    """Nucleus sampling — keeps the smallest set of tokens whose cumulative prob ≥ p."""
    probs      = torch.softmax(logits, dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_p, dim=-1)
    # remove tokens once cumulative prob exceeds p
    sorted_p[cumulative - sorted_p > p] = 0.0
    sorted_p /= sorted_p.sum()
    idx = torch.multinomial(sorted_p, num_samples=1)
    return sorted_idx.gather(-1, idx)


# ── generate ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate(
    start="In the ",
    length=400,
    temperature=0.7,   # 🔥 lower = more meaningful
    top_k=20,          # 🔥 less randomness
    top_p=None
):
    tokens  = [stoi.get(c, stoi.get(' ', 0)) for c in start]
    context = torch.tensor([tokens], dtype=torch.long, device=device)
    result  = start

    for _ in range(length):
        ctx     = context[:, -block_size:]
        logits  = model(ctx)[:, -1, :] / temperature

        if top_p is not None:
            idx = top_p_sample(logits, p=top_p)
        else:
            idx = top_k_sample(logits, k=top_k)

        char    = itos[idx.item()]
        result += char
        context = torch.cat([context, idx], dim=1)

    result = result.replace("<|endofpoem|>", "").strip()
    return result


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a poem")
    parser.add_argument("--start",       type=str,   default="In the ",
                        help="Seed text to start the poem")
    parser.add_argument("--length",      type=int,   default=400,
                        help="Number of characters to generate")
    parser.add_argument("--temperature", type=float, default=0.85,
                        help="Sampling temperature (0.7–1.0 recommended)")
    parser.add_argument("--top_k",       type=int,   default=40,
                        help="Top-k sampling (ignored if --top_p is set)")
    parser.add_argument("--top_p",       type=float, default=None,
                        help="Nucleus sampling threshold e.g. 0.92")
    parser.add_argument("--n",           type=int,   default=1,
                        help="How many poems to generate")
    args = parser.parse_args()

    for i in range(args.n):
        print(f"\n{'='*60}")
        print(f"  POEM {i+1}")
        print(f"{'='*60}\n")
        poem = generate(
            start=args.start,
            length=args.length,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(poem)

    print(f"\n{'='*60}")