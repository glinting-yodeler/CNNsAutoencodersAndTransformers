# %% [markdown]
# <hr>
# 
# **<h1> CS437/CS5317/EE414/EE513 Deep Learning |  PA4</h1>**
# 
# <hr>
# 
# # **Submission Guidelines**
# 
# - Please rename the file to `<RollNumber>_PA4_2`.
# - Please also submit a **.py** file of every Notebook. You can do this by exporting your **ipynb** to a Python script.
# - Please submit a zipped folder of both your Jupyter Notebooks and Python script files.

# %%
# Name = .Muhammad Ibrahim
# Roll_Number = 27100119

# %% [markdown]
# ## Setup — Imports & Device

# %%
import math
import time
import collections
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE)


# %% [markdown]
# ---
# ## Part A — Modifying the Attention Mechanism
# 
# CIFAR-10 image classification using a small ViT.  
# **Dataset:** 20,000-sample training subset, full 10,000 validation set.  
# **Training config:** 15 epochs, Adam lr=3e-4, CosineAnnealingLR, CrossEntropyLoss, grad clip=1.0.
# 

# %% [markdown]
# ### Baseline: Scaled Dot-Product Attention
# Reference implementation. **Do not modify.**

# %%
def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Args
        Q, K : (B, H, N, d_k)
        V    : (B, H, N, d_v)
        mask : optional boolean mask (True = ignore)
    Returns
        out  : (B, H, N, d_v)
        attn : (B, H, N, N)
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask, float('-inf'))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V), attn


# %% [markdown]
# ### Shared Transformer Building Blocks
# `MultiHeadAttention` and `TransformerBlock` — provided. Do not modify.

# %%
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, attention_fn=None):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
        self.attention_fn = attention_fn or scaled_dot_product_attention

    def forward(self, x):
        B, N, D = x.shape
        def split(t):
            return t.view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        Q = split(self.Wq(x))
        K = split(self.Wk(x))
        V = split(self.Wv(x))
        out, attn_w = self.attention_fn(Q, K, V)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.Wo(out), attn_w


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, attention_fn=None):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, attention_fn)
        self.ff   = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.ReLU(),
            nn.Linear(ff_dim, d_model)
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_out, _ = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x


# %% [markdown]
# ### Dataset — CIFAR-10 (Part A)

# %%
import torchvision
import torchvision.transforms as T

IMG_SIZE   = 32
PATCH_SIZE = 4          # (32/4)^2 = 64 tokens per image
BATCH_A    = 128

transform_a = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616)),
])
transform_val = T.Compose([
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616)),
])

cifar_train = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform_a)
cifar_val   = torchvision.datasets.CIFAR10(root='./data', train=False,
                                            download=True, transform=transform_val)

# 20k subset for Part A experiments
cifar_train_sub = torch.utils.data.Subset(cifar_train, range(20_000))

loader_train_a = torch.utils.data.DataLoader(cifar_train_sub, batch_size=BATCH_A,
                                              shuffle=True,  num_workers=2, pin_memory=True)
loader_val_a   = torch.utils.data.DataLoader(cifar_val,      batch_size=256,
                                              shuffle=False, num_workers=2, pin_memory=True)
CLASSES = cifar_train.classes
print(f"Train subset: {len(cifar_train_sub)}  |  Val: {len(cifar_val)}")


# %% [markdown]
# ### Model — ViT Classifier for Part A
# Provided. Uses `LinearPatchEmbeddingA` and accepts an `attention_fn` argument.

# %%
class LinearPatchEmbeddingA(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, d_model):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches  = (img_size // patch_size) ** 2
        self.proj = nn.Linear(patch_size * patch_size * in_channels, d_model)

    def forward(self, x):
        B, C, H, W = x.shape; P = self.patch_size
        x = x.unfold(2, P, P).unfold(3, P, P)
        x = x.contiguous().view(B, C, -1, P, P)
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(B, self.n_patches, -1)
        return self.proj(x)


class ViTClassifierA(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_channels=3,
                 d_model=64, n_layers=2, n_heads=4, num_classes=10,
                 attention_fn=None):
        super().__init__()
        self.embedding = LinearPatchEmbeddingA(img_size, patch_size, in_channels, d_model)
        n_patches = self.embedding.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb   = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)
        self.blocks    = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_model * 2, attention_fn)
            for _ in range(n_layers)])
        self.ln   = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.size(0)
        tokens = self.embedding(x)
        cls    = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_emb
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.head(self.ln(tokens[:, 0]))


# %% [markdown]
# ### Training & Evaluation Helpers (Part A)
# Provided. Do not modify.

# %%
def train_epoch_a(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, n = 0., 0, 0
    grad_norms = []
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        gnorm = sum(p.grad.detach().norm().item()**2
                    for p in model.parameters() if p.grad is not None) ** 0.5
        grad_norms.append(gnorm)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        n          += imgs.size(0)
    return total_loss / n, correct / n, sum(grad_norms) / len(grad_norms)


@torch.no_grad()
def evaluate_a(model, loader, criterion):
    model.eval()
    total_loss, correct, n = 0., 0, 0
    class_correct = torch.zeros(10)
    class_total   = torch.zeros(10)
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        logits = model(imgs)
        total_loss += criterion(logits, labels).item() * imgs.size(0)
        preds   = logits.argmax(1)
        correct += (preds == labels).sum().item()
        n       += imgs.size(0)
        for c in range(10):
            mask = labels == c
            class_correct[c] += (preds[mask] == c).sum().item()
            class_total[c]   += mask.sum().item()
    per_class_acc = (class_correct / class_total.clamp(min=1)).numpy()
    return total_loss / n, correct / n, per_class_acc


def attn_entropy(attn_w):
    """Mean Shannon entropy of attention distributions. attn_w: (B,H,N,N)"""
    eps = 1e-9
    return -(attn_w * (attn_w + eps).log()).sum(-1).mean().item()


@torch.no_grad()
def measure_entropy(model, loader, attn_fn, n_batches=5):
    """Average CLS-token attention entropy over n_batches mini-batches."""""
    model.eval()
    entropies = []
    for i, (imgs, _) in enumerate(loader):
        if i >= n_batches: break
        imgs = imgs.to(DEVICE)
        B    = imgs.size(0)
        tokens = model.embedding(imgs)
        cls    = model.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + model.pos_emb
        x_ln = model.blocks[0].ln1(tokens)
        d_k  = model.blocks[0].attn.d_k
        n_h  = model.blocks[0].attn.n_heads
        N    = x_ln.size(1)
        def split(t): return t.view(B, N, n_h, d_k).transpose(1, 2)
        Q = split(model.blocks[0].attn.Wq(x_ln))
        K = split(model.blocks[0].attn.Wk(x_ln))
        V = split(model.blocks[0].attn.Wv(x_ln))
        _, aw = attn_fn(Q, K, V)
        entropies.append(attn_entropy(aw))
    return sum(entropies) / len(entropies)


# %% [markdown]
# ---
# ### Task 1 — Top-k Sparse Attention
# 
# **[1.1] Your implementation below.**
# 
# For each query, compute standard scaled scores, retain only the **k** highest-scoring keys (mask the rest to `-inf`), then apply softmax.  
# Signature must match `scaled_dot_product_attention` plus the integer argument `k`.  
# Shape: inputs are `(B, H, N, d_k)`.
# 

# %%
def topk_attention(Q, K, V, k):
    """
    Args
        Q, K : (B, H, N, d_k)
        V    : (B, H, N, d_v)
        k    : number of keys each query attends to
    Returns
        out  : (B, H, N, d_v)
        attn : (B, H, N, N)
    """
    # TODO: implement top-k sparse attention
    d_k = Q.size(-1)
    scores = torch.matmul(Q,K.transpose(-2,-1)) / math.sqrt(d_k)

    n_tokens = scores.size(-1)
    if k > n_tokens:
        k = n_tokens

    topk_values, topk_indices = torch.topk(scores,k,dim=-1)

    mask = torch.ones_like(scores,dtype=torch.bool)
    mask.scatter_(-1,topk_indices,False)

    scores = scores.masked_fill(mask,float("-inf"))

    attn = F.softmax(scores,dim=-1)
    out = torch.matmul(attn,V)

    return out,attn


# %% [markdown]
# **[1.2] Sanity check**

# %%
B, H, N, d_k = 2, 4, 16, 32
Q_ = torch.randn(B, H, N, d_k)
K_ = torch.randn(B, H, N, d_k)
V_ = torch.randn(B, H, N, d_k)

out_full, _ = scaled_dot_product_attention(Q_, K_, V_)
out_topk, _ = topk_attention(Q_, K_, V_, k=N)
assert torch.allclose(out_full, out_topk, atol=1e-5), "Outputs differ when k == N"
print('Sanity check passed.')


# %% [markdown]
# **[1.3] Experiment A1 — Top-k sweep.**
# 
# Run for k ∈ {4, 16, 32, full}. Training config is set below. Do not change the hyperparameters.
# 

# %%
# Training configuration — do not change
EPOCHS_A   = 15
LR_A       = 3e-4
CRIT_A     = nn.CrossEntropyLoss()
K_VALS     = [4, 16, 32, None]   # None = full attention (N=65)
N_PATCHES  = (IMG_SIZE // PATCH_SIZE) ** 2   # 64
N_FULL     = N_PATCHES + 1                   # +1 for CLS

def run_topk_experiment(k_values=K_VALS, epochs=EPOCHS_A):
    results = {}
    for k in k_values:
        torch.manual_seed(42)
        label   = 'full' if k is None else str(k)
        attn_fn = (scaled_dot_product_attention if k is None
                   else lambda Q, K, V, _k=k: topk_attention(Q, K, V, k=_k))
        model  = ViTClassifierA(attention_fn=attn_fn).to(DEVICE)
        opt    = torch.optim.Adam(model.parameters(), lr=LR_A)
        sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        r = collections.defaultdict(list)
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            tr_loss, tr_acc, gnorm = train_epoch_a(model, loader_train_a, opt, CRIT_A)
            val_loss, val_acc, per_cls = evaluate_a(model, loader_val_a, CRIT_A)
            ent = measure_entropy(model, loader_val_a, attn_fn)
            sched.step()
            elapsed = time.perf_counter() - t0
            r['tr_loss'].append(tr_loss);  r['val_loss'].append(val_loss)
            r['tr_acc'].append(tr_acc);    r['val_acc'].append(val_acc)
            r['gnorm'].append(gnorm);      r['entropy'].append(ent)
            r['epoch_time'].append(elapsed)
            r['per_cls'].append(per_cls)
            print(f"  k={label:>4s} ep {ep:02d}/{epochs} "
                  f"tr_loss={tr_loss:.4f} val_acc={val_acc:.3f} "
                  f"entropy={ent:.3f} gnorm={gnorm:.3f}")
        results[label] = dict(r)
    return results

topk_res = run_topk_experiment()


# %% [markdown]
# **[1.3 cont.] Visualisation A1 — 6-panel figure.**

# %%
EPOCHS_A = len(list(topk_res.values())[0]['tr_loss'])
epochs_ax = range(1, EPOCHS_A + 1)
colors = plt.cm.tab10.colors

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
ax_trloss, ax_valloss, ax_valacc, ax_time, ax_ent, ax_gnorm = axes.flatten()

for i, (label, res) in enumerate(topk_res.items()):
    c = colors[i]
    kw = dict(color=c, marker='o', markersize=3)
    ax_trloss.plot(epochs_ax, res['tr_loss'],   label=f'k={label}', **kw)
    ax_valloss.plot(epochs_ax, res['val_loss'],  label=f'k={label}', **kw)
    ax_valacc.plot(epochs_ax, res['val_acc'],   label=f'k={label}', **kw)
    ax_ent.plot(epochs_ax,    res['entropy'],   label=f'k={label}', **kw)
    ax_gnorm.plot(epochs_ax,  res['gnorm'],     label=f'k={label}', **kw)

labels_plot = list(topk_res.keys())
times = [np.mean(topk_res[l]['epoch_time'][-3:]) for l in labels_plot]
ax_time.bar(labels_plot, times, color=[colors[i] for i in range(len(labels_plot))], edgecolor='white')

for ax, title, ylabel in [
    (ax_trloss, 'Training loss',               'Loss'),
    (ax_valloss, 'Validation loss',             'Loss'),
    (ax_valacc,  'Validation accuracy',         'Accuracy'),
    (ax_time,    'Mean epoch time',             'Seconds'),
    (ax_ent,     'Attention entropy (block 0)', 'Nats'),
    (ax_gnorm,   'Mean gradient norm',          'L2 norm'),
]:
    ax.set_title(title); ax.set_ylabel(ylabel)
    if ax != ax_time:
        ax.set_xlabel('Epoch'); ax.legend(fontsize=8)

plt.suptitle('Task 1: Top-k Sparse Attention — CIFAR-10', fontsize=13)
plt.tight_layout()
plt.show()


# %% [markdown]
# **[1.3 cont.] Visualisation A1b — Per-class accuracy heatmap (final epoch).**

# %%
fig, axes = plt.subplots(1, len(topk_res), figsize=(4 * len(topk_res), 3.5), sharey=True)
if len(topk_res) == 1: axes = [axes]

for ax, (label, res) in zip(axes, topk_res.items()):
    per_cls = res['per_cls'][-1]
    ax.bar(CLASSES, per_cls, color=plt.cm.RdYlGn(per_cls))
    ax.set_title(f'k={label}')
    ax.set_ylim(0, 1)
    ax.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=8)
    ax.axhline(per_cls.mean(), linestyle='--', color='navy', linewidth=1,
               label=f'mean={per_cls.mean():.2f}')
    ax.legend(fontsize=8)

axes[0].set_ylabel('Per-class accuracy')
plt.suptitle('Task 1: Per-class accuracy by k (final epoch)', fontsize=12)
plt.tight_layout()
plt.show()


# %% [markdown]
# **[1.4] Analysis — Task 1**
# 
# *Write your analysis here. Address:*
# - *How does validation accuracy vary with k? Is the relationship monotonic?*
# - *What does attention entropy tell you about sparsity?*
# - *Comment on gradient norm trends across k.*
# - *Which k would you choose in practice and why?*
# 
# 
# 
# As k increases, the validation accuracy improves at first but then plateaus and slightly declines, so the relationship is not strictly monotonic. The accuracy rises from about 0.495 at k=4 to a peak of around 0.524 at k=16, but then drops slightly to ~0.518 at k=32 and ~0.515 for full attention. This indicates that very small values of k restrict the model too much by limiting the amount of context it can use, while very large values reduce the benefit of sparsity and make attention overly diffuse. The entropy values clearly support this interpretation: entropy increases steadily from ~1.38 at k=4 to ~4.08 for full attention, showing that attention becomes less sparse and more spread out as k increases. Lower entropy at small k means the model is focusing sharply on a few tokens, while higher entropy at large k means attention is distributed across many tokens. The gradient norms also increase consistently with k, from about 4.6 at k=4 to around 6.45 for full attention, suggesting that denser attention leads to larger parameter updates and potentially less stable training dynamics. Putting all of this together, k=16 appears to be the best choice in practice, as it achieves the highest validation accuracy while still maintaining a reasonable level of sparsity and more controlled gradient behavior, giving a good balance between performance, focus, and training stability.
# 
# 

# %% [markdown]
# ---
# ### Task 2 — Temperature-Scaled Attention
# 
# **[2.1] Fixed-temperature implementation.**
# 
# Replace the standard $1/\sqrt{d_k}$ denominator with $1/(\tau \sqrt{d_k})$.  
# Confirm that `tau=1.0` recovers the baseline exactly.
# 

# %%
def temperature_attention(Q, K, V, tau=1.0):
    """
    Scaled dot-product attention with temperature parameter tau.
    tau < 1 sharpens the distribution; tau > 1 smooths it.
    """
    # TODO: implement temperature-scaled attention
    d_k = Q.size(-1)
    scores = torch.matmul(Q,K.transpose(-2,-1)) / (tau * math.sqrt(d_k))
    attn = F.softmax(scores,dim=-1)
    out = torch.matmul(attn,V)
    return out,attn


# %% [markdown]
# **[2.2] Learnable-temperature module.**
# 
# Implement `LearnedTemperatureAttention` as an `nn.Module`.  
# Store `log_tau` as a single `nn.Parameter` (init from `init_tau`); compute `tau = exp(log_tau)` in forward.  
# The module must be passable as the `attention_fn` argument (signature: `forward(Q, K, V)`).
# 

# %%
class LearnedTemperatureAttention(nn.Module):
    """
    Temperature attention with tau as a single learned scalar.
    Parameterise as exp(log_tau) to ensure tau > 0 always.
    """
    def __init__(self, init_tau=1.0):
        super().__init__()
        # TODO: store log_tau as an nn.Parameter
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau),dtype=torch.float32))

    def forward(self, Q, K, V):
        # TODO: compute tau, then temperature attention
        tau = torch.exp(self.log_tau)
        out,attn = temperature_attention(Q,K,V,tau=tau)
        return out,attn


# %% [markdown]
# **[2.3] Experiment A2 — Temperature sweep.**
# 
# Run for τ ∈ {0.5, 1.0, 2.0, 4.0, 'learned'}. Training config is the same as Task 1 (EPOCHS_T = 15, LR_A).
# 

# %%
# Training configuration — do not change
EPOCHS_T = 15

def run_temperature_experiment(tau_values, epochs=EPOCHS_T):
    results = {}
    for tau in tau_values:
        torch.manual_seed(42)
        label   = 'learned' if tau == 'learned' else f'tau={tau}'
        if tau == 'learned':
            lta     = LearnedTemperatureAttention(init_tau=1.0)
            attn_fn = lta
        else:
            attn_fn = lambda Q, K, V, t=tau: temperature_attention(Q, K, V, tau=t)
        model  = ViTClassifierA(attention_fn=attn_fn).to(DEVICE)
        opt    = torch.optim.Adam(model.parameters(), lr=LR_A)
        sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        r = collections.defaultdict(list)
        for ep in range(1, epochs + 1):
            tr_loss, tr_acc, gnorm = train_epoch_a(model, loader_train_a, opt, CRIT_A)
            _, val_acc, per_cls    = evaluate_a(model, loader_val_a, CRIT_A)
            ent = measure_entropy(model, loader_val_a, attn_fn)
            sched.step()
            r['tr_loss'].append(tr_loss);  r['val_acc'].append(val_acc)
            r['gnorm'].append(gnorm);      r['entropy'].append(ent)
            r['per_cls'].append(per_cls)
            if tau == 'learned':
                r['tau_val'].append(lta.log_tau.exp().item())
            print(f"  {label} ep {ep:02d}/{epochs} "
                  f"tr_loss={tr_loss:.4f} val_acc={val_acc:.3f} "
                  f"entropy={ent:.3f}")
        results[label] = dict(r)
    return results

tau_res = run_temperature_experiment([0.5, 1.0, 2.0, 4.0, 'learned'])


# %% [markdown]
# **[2.3 cont.] Visualisation A2 — 6-panel figure.**

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
ax_loss, ax_acc, ax_ent, ax_gnorm, ax_tau, ax_cls = axes.flatten()
epochs_t = range(1, EPOCHS_T + 1)

for i, (label, res) in enumerate(tau_res.items()):
    c = colors[i]
    kw = dict(color=c, marker='o', markersize=3, label=label)
    ax_loss.plot(epochs_t, res['tr_loss'],  **kw)
    ax_acc.plot(epochs_t,  res['val_acc'],  **kw)
    ax_ent.plot(epochs_t,  res['entropy'],  **kw)
    ax_gnorm.plot(epochs_t, res['gnorm'],   **kw)
    if 'tau_val' in res:
        ax_tau.plot(epochs_t, res['tau_val'], color=c, marker='o',
                    markersize=3, label='learned tau')

x = np.arange(10)
width = 0.2
for i, (label, res) in enumerate(tau_res.items()):
    ax_cls.bar(x + i * width, res['per_cls'][-1],
               width=width, label=label, alpha=0.85)
ax_cls.set_xticks(x + width * 2)
ax_cls.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=8)
ax_cls.set_ylabel('Accuracy'); ax_cls.set_title('Per-class accuracy (final epoch)')
ax_cls.legend(fontsize=7); ax_cls.grid(True, axis='y', alpha=0.3)

for ax, title in [(ax_loss, 'Training loss'),
                  (ax_acc,  'Validation accuracy'),
                  (ax_ent,  'Attention entropy (block 0)'),
                  (ax_gnorm,'Mean gradient norm'),
                  (ax_tau,  'Learned tau trajectory')]:
    ax.set_title(title); ax.set_xlabel('Epoch')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

plt.suptitle('Task 2: Temperature-Scaled Attention — CIFAR-10', fontsize=13)
plt.tight_layout()
plt.show()


# %% [markdown]
# **[2.4] Analysis — Task 2**
# 
# *Write your analysis here. Address:*
# - *How do sharp (τ < 1) and flat (τ > 1) attention affect accuracy?*
# - *What value does the learned τ converge to? Does it align with the fixed-τ sweep?*
# - *How does temperature interact with attention entropy? Provide specific numbers.*
# 
# 
# As seen from the results, sharp attention (tau < 1) performs better than flatter attention (tau > 1). In particular, tau = 0.5 achieves the highest validation accuracy of about 0.523, while performance decreases as tau increases, with tau = 2.0 reaching around 0.496 and tau = 4.0 dropping further to about 0.479. This shows that making attention too smooth spreads focus across too many tokens and reduces the model’s ability to concentrate on the most relevant features, whereas a slightly sharper distribution improves performance.The learned temperature converges to approximately 0.95 by the end of training. This aligns well with the fixed-tau sweep, since the best performance is achieved at a value less than 1, indicating that the model prefers a somewhat sharper-than-default attention distribution. Although the learned value is closer to 1 than 0.5, it still follows the same trend of favoring sharper attention over flatter attention.Temperature has a clear effect on attention entropy. Lower tau leads to lower entropy, meaning more concentrated attention, while higher tau increases entropy, making attention more uniform. For example, entropy is around 3.91 for tau = 0.5, about 4.08 for tau = 1.0, 4.13 for tau = 2.0, and 4.15 for tau = 4.0. The learned tau ends with entropy around 4.07, which is close to tau = 1.0 but still slightly lower. Overall, this confirms that temperature directly controls the sharpness of attention, and moderate sharpness leads to the best performance.

# %% [markdown]
# ---
# ### Visualisation A3 — Attention Maps on Sample CIFAR-10 Images
# 
# **[3.1]** Using the best-performing model from Task 2, extract and visualise CLS-token attention maps.  
# The extraction function `get_cls_attn_map` is provided. Apply it to at least 4 validation images from different classes.
# 

# %%
CIFAR_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


@torch.no_grad()
def get_cls_attn_map(model, img_tensor, attn_fn):
    """
    Returns the CLS -> patch attention weights from block 0, averaged over heads.
    Args:
        img_tensor: (1, 3, H, W)
    Returns:
        (H_p, W_p) numpy array
    """
    model.eval()
    B = 1
    tokens = model.embedding(img_tensor.to(DEVICE))
    cls = model.cls_token.expand(B, -1, -1)
    tokens = torch.cat([cls, tokens], dim=1) + model.pos_emb
    x_ln = model.blocks[0].ln1(tokens)
    d_k = model.blocks[0].attn.d_k
    n_h = model.blocks[0].attn.n_heads
    N = x_ln.size(1)
    def split(t):
        return t.view(B, N, n_h, d_k).transpose(1, 2)
    Q = split(model.blocks[0].attn.Wq(x_ln))
    K = split(model.blocks[0].attn.Wk(x_ln))
    V = split(model.blocks[0].attn.Wv(x_ln))
    _, aw = attn_fn(Q, K, V)  # (1, H, N, N)
    cls_attn = aw[0, :, 0, 1:].mean(0)  # (N_patches,)
    h_p = w_p = int(cls_attn.size(0) ** 0.5)
    return cls_attn.cpu().numpy().reshape(h_p, w_p)


# Pick 4 sample images from validation set (one per class of interest)
sample_classes = [0, 1, 3, 5]  # airplane, automobile, cat, dog
sample_imgs, sample_lbls = [], []
class_seen = set()
for img, lbl in cifar_val:
    if lbl in sample_classes and lbl not in class_seen:
        sample_imgs.append(img)
        sample_lbls.append(lbl)
        class_seen.add(lbl)
    if len(class_seen) == len(sample_classes):
        break

# TODO: select your best model from Task 2 and assign to `best_model` and `best_attn_fn`
# e.g., best_model = ...   best_attn_fn = ...
best_attn_fn = lambda Q, K, V: temperature_attention(Q, K, V, tau=0.5)

torch.manual_seed(42)
best_model = ViTClassifierA(attention_fn=best_attn_fn).to(DEVICE)

optimizer = torch.optim.Adam(best_model.parameters(), lr=LR_A)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_T)

for epoch in range(1, EPOCHS_T + 1):
    tr_loss, tr_acc, gnorm = train_epoch_a(best_model, loader_train_a, optimizer, CRIT_A)
    val_loss, val_acc, per_cls = evaluate_a(best_model, loader_val_a, CRIT_A)
    scheduler.step()
    print(f"best model retrain | ep {epoch:02d}/{EPOCHS_T} val_acc={val_acc:.3f}")


# Visualise — original image + attention heatmap side by side
fig, axes = plt.subplots(len(sample_imgs), 2,
                         figsize=(5, 2.5 * len(sample_imgs)))

MEAN = torch.tensor([0.4914, 0.4822, 0.4465])
STD  = torch.tensor([0.2470, 0.2435, 0.2616])

for row, (img_t, lbl) in enumerate(zip(sample_imgs, sample_lbls)):
    img_vis = img_t * STD[:, None, None] + MEAN[:, None, None]
    img_vis = img_vis.permute(1, 2, 0).clamp(0, 1).numpy()

    attn_map = get_cls_attn_map(best_model,
                                img_t.unsqueeze(0),
                                best_attn_fn)

    axes[row, 0].imshow(img_vis); axes[row, 0].axis('off')
    axes[row, 0].set_title(CIFAR_CLASSES[lbl], fontsize=9)
    axes[row, 1].imshow(attn_map, cmap='hot', interpolation='nearest')
    axes[row, 1].axis('off')
    axes[row, 1].set_title('CLS attn (block 0)', fontsize=9)

plt.suptitle('Visualisation A3: CLS-token attention maps', fontsize=11)
plt.tight_layout()
plt.show()


# %% [markdown]
# **[3.1] Attention map analysis (2–3 sentences)**
# 
# *Is the attention spatially focused? What does this imply about what the model has learned?*
# 
# The attention maps show that the model is spatially focused rather than uniformly attending across the image. In all 4 examples (airplane, automobile, ,cat and dog), the highest attention values are concentrated in specific regions that roughly correspond to the main object, such as the body of the airplane or the center of the car. The surrounding background receives much lower attention.This implies that the model has learned to identify and prioritize the most informative parts of the image instead of treating all regions equally. In other words, it is not attending randomly, but is focusing on object-relevant features that are important for classification. This kind of structured attention suggests that the model has learned meaningful spatial representations and is using them effectively for decision making.

# %% [markdown]
# ---
# ---
# ## Part B — Hybrid CNN + Vision Transformer
# 
# Full CIFAR-10 (50,000 training images). Additional augmentation: ColorJitter.  
# **Training config:** 25 epochs, Adam lr=3e-4, weight_decay=1e-4, CosineAnnealingLR, CrossEntropyLoss(label_smoothing=0.1), grad clip=1.0.
# 

# %% [markdown]
# ### Dataset — CIFAR-10 (Part B)

# %%
import torchvision
import torchvision.transforms as T

IMG_SIZE   = 32
PATCH_SIZE = 4
BATCH_SIZE = 128

transform_train = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616)),
])
transform_test = T.Compose([
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616)),
])

train_set_b = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform_train)
val_set_b   = torchvision.datasets.CIFAR10(root='./data', train=False,
                                            download=True, transform=transform_test)

train_loader = torch.utils.data.DataLoader(train_set_b, batch_size=BATCH_SIZE,
                                            shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = torch.utils.data.DataLoader(val_set_b,   batch_size=256,
                                            shuffle=False, num_workers=2, pin_memory=True)
print(f"Train: {len(train_set_b)}  |  Val: {len(val_set_b)}")


# %% [markdown]
# ---
# ### Task 3 — Baseline: Vanilla ViT with Linear Patch Embedding
# 
# **[4.1] Implement `LinearPatchEmbedding`.**
# 
# Flatten each P×P patch and apply a linear projection to d_model.  
# Input: `(B, C, H, W)`. Output: `(B, N, d_model)` where `N = (H/P)^2`.  
# Do **not** add the CLS token or positional embedding here.
# 

# %%
class LinearPatchEmbedding(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, d_model):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches  = (img_size // patch_size) ** 2
        # TODO: define the linear projection layer
        self.proj = nn.Linear(patch_size * patch_size * in_channels,d_model)

    def forward(self, x):
        # TODO: extract patches and project to d_model
        # Hint: use x.unfold to extract patches, then reshape and project
        B,C,H,W = x.shape
        P = self.patch_size

        x = x.unfold(2,P,P).unfold(3,P,P)
        x = x.contiguous().view(B,C,-1,P,P)
        x = x.permute(0,2,1,3,4).contiguous().view(B,self.n_patches,-1)

        x = self.proj(x)
        return x


# %% [markdown]
# **[4.2] Implement `VanillaViT`.**
# 
# - Accept an `embedding_cls` argument (defaulting to `LinearPatchEmbedding`).
# - Prepend a learnable CLS token, add learnable positional embedding.
# - Pass through all Transformer blocks (full attention, no modifications from Part A).
# - Apply LayerNorm and classify from the CLS output only.
# - Initialise CLS token with `trunc_normal_(std=0.02)`.
# 

# %%
class VanillaViT(nn.Module):
    """
    Vision Transformer with swappable patch embedding.
    Classification from the [CLS] token output.
    """
    def __init__(self, img_size=32, patch_size=4, in_channels=3,
                 d_model=128, n_layers=4, n_heads=4, num_classes=10,
                 embedding_cls=None):
        super().__init__()
        if embedding_cls is None:
            embedding_cls = LinearPatchEmbedding
        # TODO: instantiate embedding, CLS token, positional embedding, blocks, head
        self.embedding = embedding_cls(img_size,patch_size,in_channels,d_model)
        n_patches = self.embedding.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1,1,d_model))
        self.pos_emb = nn.Parameter(torch.randn(1,n_patches + 1,d_model) * 0.02)

        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            self.blocks.append(TransformerBlock(d_model,n_heads,d_model * 2))

        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model,num_classes)

        nn.init.trunc_normal_(self.cls_token,std=0.02)

    def forward(self, x):
        # TODO: implement forward pass
        B = x.size(0)

        tokens = self.embedding(x)
        cls = self.cls_token.expand(B,-1,-1)
        tokens = torch.cat([cls,tokens],dim=1)
        tokens = tokens + self.pos_emb

        for block in self.blocks:
            tokens = block(tokens)

        cls_output = tokens[:,0]
        cls_output = self.ln(cls_output)
        output = self.head(cls_output)

        return output

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# %% [markdown]
# **Shape sanity check**

# %%
D_MODEL = 128
dummy   = torch.randn(4, 3, IMG_SIZE, IMG_SIZE)

lin_emb = LinearPatchEmbedding(IMG_SIZE, PATCH_SIZE, 3, D_MODEL)
# CNNPatchEmbedding will be defined in Task 4; skip for now
assert lin_emb(dummy).shape == (4, (IMG_SIZE // PATCH_SIZE)**2, D_MODEL), "LinearPatchEmbedding shape mismatch"
print('Linear embedding shape check passed:', lin_emb(dummy).shape)


# %% [markdown]
# ---
# ### Task 4 — Hybrid CNN Patch Embedding Stem
# 
# **[5.1] Implement `CNNPatchEmbedding`.**
# 
# Two-layer convolutional stem:
# 1. `Conv2d(C_in, d//2, kernel=3, stride=1, padding=1)` → ReLU (full-resolution local features)
# 2. `Conv2d(d//2, d, kernel=P, stride=P)` → ReLU (downsamples to patch grid, projects to d_model)
# 
# Reshape output from `(B, d, H/P, W/P)` to `(B, N, d_model)`.  
# Output shape must be **identical** to `LinearPatchEmbedding` for the same input.
# 

# %%
class CNNPatchEmbedding(nn.Module):
    """
    Two-layer convolutional stem.
    Layer 1: local feature extraction at full resolution.
    Layer 2: simultaneous patch downsampling and d_model projection.
    """
    def __init__(self, img_size, patch_size, in_channels, d_model):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches  = (img_size // patch_size) ** 2
        # TODO: define the two-layer conv stem
        self.conv1 = nn.Conv2d(in_channels,d_model // 2,kernel_size=3,stride=1,padding=1)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv2d(d_model // 2,d_model,kernel_size=patch_size,stride=patch_size)
        self.relu2 = nn.ReLU()

    def forward(self, x):
        # TODO: apply stem, reshape to (B, N, d_model)
        x = self.conv1(x)
        x = self.relu1(x)

        x = self.conv2(x)
        x = self.relu2(x)

        B,D,H,W = x.shape
        x = x.view(B,D,H * W)
        x = x.transpose(1,2)

        return x


# %% [markdown]
# **Shape assertion — both embeddings must have identical output shape.**

# %%
dummy = torch.randn(4, 3, IMG_SIZE, IMG_SIZE)
lin_emb = LinearPatchEmbedding(IMG_SIZE, PATCH_SIZE, 3, D_MODEL)
cnn_emb = CNNPatchEmbedding(IMG_SIZE, PATCH_SIZE, 3, D_MODEL)

assert lin_emb(dummy).shape == cnn_emb(dummy).shape, "Shape mismatch between embeddings"
print('Embedding output shape:', cnn_emb(dummy).shape)  # expected: (4, 64, 128)


# %% [markdown]
# ### Training & Evaluation Helpers (Part B)
# Provided. Do not modify.

# %%
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, n = 0., 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        n          += imgs.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, n = 0., 0, 0
    class_correct = torch.zeros(10)
    class_total   = torch.zeros(10)
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        logits = model(imgs)
        total_loss += criterion(logits, labels).item() * imgs.size(0)
        preds   = logits.argmax(1)
        correct += (preds == labels).sum().item()
        n       += imgs.size(0)
        for c in range(10):
            mask = labels == c
            class_correct[c] += (preds[mask] == c).sum().item()
            class_total[c]   += mask.sum().item()
    per_class = (class_correct / class_total.clamp(min=1)).numpy()
    return total_loss / n, correct / n, per_class


# %% [markdown]
# **[5.2] Training — 25 epochs, full CIFAR-10.**
# 
# Run both models. Training config is fixed below. Do not change hyperparameters.
# 

# %%
# Training configuration — do not change
EPOCHS = 25
LR     = 3e-4

results = {}

for name, emb_cls in [('Vanilla ViT',   LinearPatchEmbedding),
                       ('Hybrid CNN+ViT', CNNPatchEmbedding)]:
    torch.manual_seed(42)
    model = VanillaViT(
        img_size=IMG_SIZE, patch_size=PATCH_SIZE, in_channels=3,
        d_model=D_MODEL, n_layers=4, n_heads=4, num_classes=10,
        embedding_cls=emb_cls
    ).to(DEVICE)
    print(f"{name}: {model.n_params():,} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    per_class_history = []
    epoch_times = []

    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc, per_cls = evaluate(model, val_loader, criterion)
        scheduler.step()
        elapsed = time.perf_counter() - t0

        train_losses.append(tr_loss); val_losses.append(val_loss)
        train_accs.append(tr_acc);   val_accs.append(val_acc)
        per_class_history.append(per_cls)
        epoch_times.append(elapsed)

        print(f"{name} | ep {epoch:02d}/{EPOCHS} "
              f"tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
              f"tr_acc={tr_acc:.3f} val_acc={val_acc:.3f} ({elapsed:.1f}s)")

    results[name] = {
        'train_loss': train_losses, 'val_loss':   val_losses,
        'train_acc':  train_accs,   'val_acc':    val_accs,
        'per_class':  per_class_history,
        'n_params':   model.n_params(),
    }


# %% [markdown]
# **[5.3] Visualisation B — Loss curves, accuracy, generalisation gap.**

# %%
#TODO: plot training curves for both models (loss, accuracy, generalisation gap)

epochs_axis = range(1,EPOCHS + 1)

fig,axes = plt.subplots(1,3,figsize=(18,5))

for model_name in results:
    train_loss = results[model_name]["train_loss"]
    val_loss = results[model_name]["val_loss"]
    train_acc = results[model_name]["train_acc"]
    val_acc = results[model_name]["val_acc"]

    generalisation_gap = []
    for i in range(len(train_acc)):
        gap_value = train_acc[i] - val_acc[i]
        generalisation_gap.append(gap_value)

    axes[0].plot(epochs_axis,train_loss,label=model_name,marker='o')
    axes[0].plot(epochs_axis,val_loss,label=model_name + " val",marker='o')

    axes[1].plot(epochs_axis,train_acc,label=model_name + " train",marker='o')
    axes[1].plot(epochs_axis,val_acc,label=model_name + " val",marker='o')

    axes[2].plot(epochs_axis,generalisation_gap,label=model_name,marker='o')

axes[0].set_title("Loss Curves")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True,alpha=0.3)

axes[1].set_title("Accuracy Curves")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True,alpha=0.3)

axes[2].set_title("Generalisation Gap")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Train Acc - Val Acc")
axes[2].legend()
axes[2].grid(True,alpha=0.3)

plt.tight_layout()
plt.show()


# %% [markdown]
# **[5.3 cont.] Per-class accuracy heatmaps over training.**

# %%
#TODO: plot per-class accuracy over epochs as a heatmap for both models

fig,axes = plt.subplots(1,len(results),figsize=(14,4))

if len(results) == 1:
    axes = [axes]

for ax,(model_name,res) in zip(axes,results.items()):
    per_class_array = np.array(res["per_class"])

    image_plot = ax.imshow(per_class_array,aspect='auto',cmap='viridis')
    ax.set_title(model_name)
    ax.set_xlabel("Class")
    ax.set_ylabel("Epoch")

    ax.set_xticks(np.arange(len(CLASSES)))
    ax.set_xticklabels(CLASSES,rotation=45,ha='right')
    ax.set_yticks(np.arange(EPOCHS))
    ax.set_yticklabels(np.arange(1,EPOCHS + 1))

    plt.colorbar(image_plot,ax=ax)

plt.tight_layout()
plt.show()



# %% [markdown]
# **[5.3 cont.] Final per-class comparison bar chart + summary table.**

# %%
#TODO: plot bar chart of final per-class accuracy for both models side by side, and print a table of results
import pandas as pd

model_names = list(results.keys())
x = np.arange(len(CLASSES))
width = 0.35

fig,ax = plt.subplots(figsize=(12,5))

for i,model_name in enumerate(model_names):
    final_per_class = results[model_name]["per_class"][-1]
    ax.bar(x + i * width,final_per_class,width=width,label=model_name)

ax.set_title("Final Per-Class Accuracy Comparison")
ax.set_xlabel("Class")
ax.set_ylabel("Accuracy")
ax.set_xticks(x + width / 2)
ax.set_xticklabels(CLASSES,rotation=45,ha='right')
ax.legend()
ax.grid(True,axis='y',alpha=0.3)

plt.tight_layout()
plt.show()

summary_rows = []

for model_name in model_names:
    final_train_acc = results[model_name]["train_acc"][-1]
    final_val_acc = results[model_name]["val_acc"][-1]
    final_gap = final_train_acc - final_val_acc
    n_params = results[model_name]["n_params"]

    summary_rows.append({
        "Model": model_name,
        "Final Train Acc": final_train_acc,
        "Final Val Acc": final_val_acc,
        "Generalisation Gap": final_gap,
        "Parameters": n_params
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df)

per_class_df = pd.DataFrame(
    {
        "Class": CLASSES,
        model_names[0]: results[model_names[0]]["per_class"][-1],
        model_names[1]: results[model_names[1]]["per_class"][-1]
    }
)
print(per_class_df)


# %% [markdown]
# **[5.3] Analysis — Part B**
# 
# *Write your analysis here. Address:*
# - *Does the CNN stem improve overall validation accuracy? By how much?*
# - *Which classes benefit most and least? Hypothesise why.*
# - *Comment on the generalisation gap. Which model generalises better?*
# - *Given the parameter counts, is the improvement cost-effective?*
# 

# %% [markdown]
# The CNN stem does improve overall validation accuracy, but only by a small amount: the final validation accuracy increases from 0.751 for the Vanilla ViT to 0.764 for the Hybrid CNN+ViT, so the gain is about 0.013, or 1.3 percentage points. Looking at the per-class results, the biggest improvements seem to come in classes like dog (+0.050), truck (+0.043), automobile (+0.024), and horse (+0.019), which suggests the CNN stem is helping most on categories where local textures, edges, and shape details matter more. Some classes improve only slightly, such as deer (+0.004) and bird (+0.017), while a few are basically unchanged or slightly worse, such as airplane (-0.001), frog (-0.006), cat (-0.018), and ship (0.000). A reasonable explanation is that the CNN front-end helps the model capture local visual structure early on, which is useful for object categories with more fine-grained spatial detail, but gives less benefit when the vanilla transformer is already doing well or when the visual cues are more global and less texture-dependent. In terms of generalisation gap, the Vanilla ViT ends at about 0.0148 while the Hybrid CNN+ViT ends at about 0.0215, so the Vanilla ViT generalises slightly better in the strict sense because its train and validation accuracies stay closer together. However, the hybrid model still achieves higher validation accuracy overall, so although it overfits a little more, it still performs better on the validation set. The cost of this improvement is a rise in parameter count from 544,138 to 670,858, which is an increase of about 126,720 parameters, or roughly 23 percent. Whether that is cost-effective depends on the goal: if the priority is squeezing out the best validation accuracy, then the extra cost seems reasonable, but if parameter efficiency and tighter generalisation matter more, the Vanilla ViT remains more attractive because it gets fairly close performance with fewer parameters and a smaller gap.

# %% [markdown]
# ---
# ## Patch Size Sweep (20 pts)
# 
# **[6.1] Sweep P ∈ {2, 4, 8} using the Hybrid CNN+ViT model.**
# 
# Train for 10 epochs. All other hyperparameters identical to Part B (same LR, weight_decay, label_smoothing, scheduler).  
# Record: val accuracy per epoch, mean epoch time, number of tokens N, total parameters.
# 

# %%
# Training configuration — do not change
EPOCHS_SWEEP = 10

patch_sweep_results = {}

for P in [2, 4, 8]:
    torch.manual_seed(42)
    # TODO: instantiate model with patch_size=P for both embeddings, and run training loop for EPOCHS_SWEEP epochs
    model = VanillaViT(
        img_size=IMG_SIZE,
        patch_size=P,
        in_channels=3,
        d_model=D_MODEL,
        n_layers=4,
        n_heads=4,
        num_classes=10,
        embedding_cls=CNNPatchEmbedding
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS_SWEEP)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    val_accs = []
    per_class_history = []
    epoch_times = []

    for epoch in range(1,EPOCHS_SWEEP + 1):
        t0 = time.perf_counter()

        tr_loss,tr_acc = train_one_epoch(model,train_loader,optimizer,criterion)
        val_loss,val_acc,per_class = evaluate(model,val_loader,criterion)

        scheduler.step()

        elapsed = time.perf_counter() - t0

        val_accs.append(val_acc)
        per_class_history.append(per_class)
        epoch_times.append(elapsed)

        print(f"P={P} | ep {epoch:02d}/{EPOCHS_SWEEP} val_acc={val_acc:.3f} ({elapsed:.1f}s)")

    n_tokens = (IMG_SIZE // P) ** 2

    patch_sweep_results[P] = {
        "val_acc": val_accs,
        "per_class": per_class_history,
        "epoch_time": epoch_times,
        "n_tokens": n_tokens,
        "n_params": model.n_params()
    }

# %% [markdown]
# **[6.2] Visualisation — accuracy curves, epoch time, accuracy vs. token count.**

# %%
#TODO: plot training curves for different patch sizes, and print final validation accuracies and per-class accuracies at the end of the sweep


fig,axes = plt.subplots(1,3,figsize=(18,5))

for P,res in patch_sweep_results.items():
    epochs_axis = range(1,len(res["val_acc"]) + 1)
    axes[0].plot(epochs_axis,res["val_acc"],marker='o',label=f'P={P}')

mean_times = []
patch_labels = []

for P,res in patch_sweep_results.items():
    patch_labels.append(f'P={P}')
    mean_time = np.mean(res["epoch_time"])
    mean_times.append(mean_time)

axes[1].bar(patch_labels,mean_times)

for P,res in patch_sweep_results.items():
    final_acc = res["val_acc"][-1]
    token_count = res["n_tokens"]
    axes[2].scatter(token_count,final_acc,s=100,label=f'P={P}')
    axes[2].text(token_count,final_acc,f'P={P}')

axes[0].set_title("Validation Accuracy Curves")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Validation Accuracy")
axes[0].legend()
axes[0].grid(True,alpha=0.3)

axes[1].set_title("Mean Epoch Time")
axes[1].set_xlabel("Patch Size")
axes[1].set_ylabel("Seconds")

axes[2].set_title("Final Accuracy vs Token Count")
axes[2].set_xlabel("Number of Tokens")
axes[2].set_ylabel("Final Validation Accuracy")
axes[2].grid(True,alpha=0.3)

plt.tight_layout()
plt.show()

summary_rows = []

for P,res in patch_sweep_results.items():
    summary_rows.append({
        "Patch Size": P,
        "Final Val Acc": res["val_acc"][-1],
        "Mean Epoch Time": np.mean(res["epoch_time"]),
        "Tokens": res["n_tokens"],
        "Parameters": res["n_params"]
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df)

for P,res in patch_sweep_results.items():
    print(f"\nPatch Size {P} Final Per-Class Accuracy:")
    per_class_df = pd.DataFrame({
        "Class": CLASSES,
        "Accuracy": res["per_class"][-1]
    })
    print(per_class_df)


# %% [markdown]
# **[6.3] Analysis — Patch Size Sweep**
# 
# *Write your analysis here. Address:*
# - *How does validation accuracy scale with P? Is the relationship monotonic?*
# - *Quantify the compute cost (epoch time) for each P. At what point do diminishing returns set in?*
# - *For a deployment scenario with a hard latency budget, which P would you recommend?*
# 

# %% [markdown]
# Validation accuracy does not improve monotonically with patch size P; instead, smaller patches generally work better, but the gain from going from P=4 to P=2 is extremely small. The final validation accuracies are 0.7062 for P=2, 0.7050 for P=4, and 0.6662 for P=8, so P=2 is technically the best, but it is only about 0.0012 higher than P=4, while both clearly outperform P=8. This suggests that increasing patch size too much hurts performance because the model loses fine-grained spatial information, but reducing patch size beyond 4 gives only a tiny extra accuracy benefit. The compute cost makes this tradeoff very clear: P=2 takes about 58.13 seconds per epoch, whereas P=4 takes about 22.33 seconds and P=8 takes about 22.54 seconds. So P=2 is more than 2.5 times slower than P=4 for almost no accuracy gain, which is where diminishing returns clearly set in. In a deployment setting with a hard latency budget, I would recommend P=4 because it gives nearly the same validation accuracy as P=2 while being much faster, making it the best balance between accuracy and efficiency. P=8 would only make sense if the main goal were reducing token count aggressively, but here it does not give a meaningful speed advantage over P=4 and comes with a noticeable drop in accuracy.

# %%



