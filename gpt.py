import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================================
# CONFIG
# ==========================================================

VOCAB_SIZE = 10000
EMBED_DIM = 512
NUM_HEADS = 8
NUM_LAYERS = 6
FF_DIM = 2048
MAX_SEQ_LEN = 256
DROPOUT = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================================
# MULTI HEAD ATTENTION
# ==========================================================

class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert embed_dim % num_heads == 0

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        B, T, C = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, T, self.num_heads,
                   self.head_dim).transpose(1, 2)

        k = k.view(B, T, self.num_heads,
                   self.head_dim).transpose(1, 2)

        v = v.view(B, T, self.num_heads,
                   self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        mask = torch.tril(
            torch.ones(T, T, device=x.device)
        )

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        attn = F.softmax(scores, dim=-1)

        out = attn @ v

        out = out.transpose(1, 2).contiguous()

        out = out.view(B, T, C)

        return self.out_proj(out)


# ==========================================================
# FEED FORWARD
# ==========================================================

class FeedForward(nn.Module):

    def __init__(self, embed_dim, ff_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim)
        )

    def forward(self, x):
        return self.net(x)


# ==========================================================
# TRANSFORMER BLOCK
# ==========================================================

class TransformerBlock(nn.Module):

    def __init__(self,
                 embed_dim,
                 num_heads,
                 ff_dim):

        super().__init__()

        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        self.attn = MultiHeadAttention(
            embed_dim,
            num_heads
        )

        self.ff = FeedForward(
            embed_dim,
            ff_dim
        )

    def forward(self, x):

        x = x + self.attn(self.ln1(x))

        x = x + self.ff(self.ln2(x))

        return x


# ==========================================================
# GPT MODEL
# ==========================================================

class GPT(nn.Module):

    def __init__(self):

        super().__init__()

        self.token_embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBED_DIM
        )

        self.position_embedding = nn.Embedding(
            MAX_SEQ_LEN,
            EMBED_DIM
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                EMBED_DIM,
                NUM_HEADS,
                FF_DIM
            )
            for _ in range(NUM_LAYERS)
        ])

        self.ln_f = nn.LayerNorm(EMBED_DIM)

        self.head = nn.Linear(
            EMBED_DIM,
            VOCAB_SIZE
        )

    def forward(self, idx):

        B, T = idx.shape

        positions = torch.arange(
            T,
            device=idx.device
        )

        tok_emb = self.token_embedding(idx)

        pos_emb = self.position_embedding(
            positions
        )

        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)

        logits = self.head(x)

        return logits


# ==========================================================
# BEAM SEARCH
# ==========================================================

def beam_search(
        model,
        start_tokens,
        beam_width=5,
        max_length=50):

    model.eval()

    beams = [(start_tokens, 0.0)]

    for _ in range(max_length):

        candidates = []

        for seq, score in beams:

            inp = torch.tensor(
                [seq],
                device=DEVICE
            )

            with torch.no_grad():
                logits = model(inp)

            probs = F.log_softmax(
                logits[:, -1, :],
                dim=-1
            )

            topk_probs, topk_ids = torch.topk(
                probs,
                beam_width
            )

            for k in range(beam_width):

                token = topk_ids[0][k].item()

                candidate = (
                    seq + [token],
                    score + topk_probs[0][k].item()
                )

                candidates.append(candidate)

        beams = sorted(
            candidates,
            key=lambda x: x[1],
            reverse=True
        )[:beam_width]

    return beams[0][0]


# ==========================================================
# TRAINING LOOP
# ==========================================================

model = GPT().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4
)

for step in range(100):

    x = torch.randint(
        0,
        VOCAB_SIZE,
        (8, 64)
    ).to(DEVICE)

    y = x.clone()

    logits = model(x)

    loss = F.cross_entropy(
        logits.view(-1, VOCAB_SIZE),
        y.view(-1)
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if step % 10 == 0:
        print(
            f"step={step} loss={loss.item():.4f}"
        )


# ==========================================================
# INFERENCE
# ==========================================================

prompt = [101, 205, 300]

generated = beam_search(
    model,
    prompt,
    beam_width=5,
    max_length=20
)

print("Generated:", generated)
