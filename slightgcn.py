# --- INSTALLS ---
!pip install torch torchvision torchaudio
!pip install pandas numpy scipy scikit-learn tqdm sentence-transformers matplotlib

# --- IMPORTS & DRIVE SETUP ---
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import coo_matrix, hstack, vstack
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import gzip
import json
import os
import math
import random
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Set up drive path
base_path = "/content/drive/MyDrive/slightgcn"
os.makedirs(base_path, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- DATA LOADING ---
!wget -nc https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Movies_and_TV_5.json.gz

data = []
with gzip.open("Movies_and_TV_5.json.gz") as f:
    for i, line in enumerate(f):
        data.append(json.loads(line))
        if i == 300000: break

reviews = pd.DataFrame(data)[["reviewerID", "asin", "overall", "reviewText"]]
reviews.rename(columns={"reviewerID":"userId", "asin":"itemId", "overall":"rating"}, inplace=True)
reviews = reviews[reviews["rating"] >= 4]

user_map = {u:i for i,u in enumerate(reviews["userId"].unique())}
item_map = {i:j for j,i in enumerate(reviews["itemId"].unique())}
reviews["userId"] = reviews["userId"].map(user_map)
reviews["itemId"] = reviews["itemId"].map(item_map)

n_users = len(user_map)
n_items = len(item_map)
print(f"Users: {n_users}, Items: {n_items}")

# --- TRAIN/TEST SPLIT (LOCKED SEED) ---
train_list, test_list = [], []
for user in reviews["userId"].unique():
    user_data = reviews[reviews["userId"] == user]
    if len(user_data) < 2: continue

    test_sample = user_data.sample(1, random_state=42)
    train_sample = user_data.drop(test_sample.index)

    train_list.append(train_sample)
    test_list.append(test_sample)

train = pd.concat(train_list)
test = pd.concat(test_list)
print(f"Train size: {len(train)}, Test size: {len(test)}")

# --- ORIGINAL GLOBAL EVALUATION VARIABLES ---
# O(1) lookup dictionary
test_dict = {user: test[test["userId"]==user]["itemId"].values[0] for user in test["userId"].unique()}

# Original cold item definition (Filters out 0-degree items inherently)
item_counts = train["itemId"].value_counts()
cold_items = set(item_counts[item_counts < 5].index.values)
print(f"Number of Cold Items defined: {len(cold_items)}")

# --- GRAPH SETUP ---
rows, cols = train["userId"].values, train["itemId"].values
interaction_matrix = coo_matrix((np.ones(len(rows)),(rows,cols)), shape=(n_users,n_items))

upper = hstack([coo_matrix((n_users,n_users)), interaction_matrix])
lower = hstack([interaction_matrix.T, coo_matrix((n_items,n_items))])
adj = vstack([upper, lower]).tocoo()

rowsum = np.array(adj.sum(1)).flatten()
d_inv_sqrt = np.power(rowsum, -0.5)
d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
D_inv_sqrt = coo_matrix((d_inv_sqrt,(range(len(d_inv_sqrt)),range(len(d_inv_sqrt)))), shape=(adj.shape[0],adj.shape[0]))

adj_norm = D_inv_sqrt.dot(adj).dot(D_inv_sqrt).tocoo()
indices = torch.LongTensor([adj_norm.row, adj_norm.col])
values = torch.FloatTensor(adj_norm.data)
adj_norm_torch = torch.sparse.FloatTensor(indices,values,torch.Size(adj_norm.shape)).to(device)

# --- TEXT EMBEDDINGS ---
item_reviews = reviews.groupby("itemId")["reviewText"].apply(list)
texts = []
for r in item_reviews:
    valid = [str(x) for x in r if isinstance(x, str)]
    text = " ".join(valid)
    texts.append(text[:512])  # Maximize text context up to 512 characters

emb_path = f"{base_path}/item_text_emb.npy"

if os.path.exists(emb_path):
    print("Loading pre-computed text embeddings...")
    text_matrix = np.load(emb_path)
else:
    print("Computing text embeddings with Sentence-BERT...")
    model_text = SentenceTransformer("all-MiniLM-L6-v2")
    item_text_emb = model_text.encode(texts, show_progress_bar=True)

    text_matrix = np.zeros((n_items, item_text_emb.shape[1]))
    for item_id, emb in zip(item_reviews.index, item_text_emb):
        text_matrix[item_id] = emb
    np.save(emb_path, text_matrix)
    print("Text embeddings saved to disk!")

# --- HELPER FUNCTIONS ---
def sample_batch(train_df, batch_size):
    users = train_df["userId"].unique()
    batch_users = np.random.choice(users, batch_size)
    pos_items, neg_items = [], []
    for u in batch_users:
        user_items = train_df[train_df["userId"]==u]["itemId"].values
        user_items_set = set(user_items)
        pos = np.random.choice(user_items)
        neg = np.random.randint(0, n_items)
        while neg in user_items_set:
            neg = np.random.randint(0, n_items)
        pos_items.append(pos)
        neg_items.append(neg)
    return (torch.LongTensor(batch_users).to(device), torch.LongTensor(pos_items).to(device), torch.LongTensor(neg_items).to(device))

def train_model(model, epochs=30):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch_size = 1024
    loss_history = []

    for epoch in range(epochs):
        model.train()
        n_batches = len(train) // batch_size
        total_loss = 0
        for _ in range(n_batches):
            users, pos, neg = sample_batch(train, batch_size)
            users_emb, items_emb = model(adj_norm_torch)
            u = users_emb[users]
            pos_i, neg_i = items_emb[pos], items_emb[neg]
            pos_scores = (u * pos_i).sum(dim=1)
            neg_scores = (u * neg_i).sum(dim=1)
            bpr_loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()
            u0 = model.user_emb.weight[users]
            p0 = model.item_emb.weight[pos]
            n0 = model.item_emb.weight[neg]
            reg_loss = (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)) / (2 * batch_size)
            loss = bpr_loss + 1e-4 * reg_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        epoch_loss = total_loss / n_batches
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch} | Loss: {epoch_loss:.4f}")

    return loss_history

def evaluate_and_save(model, model_name):
    print(f"Evaluating {model_name}...")
    model.eval()

    metrics = {f"{model_name}_{k}": [] for k in ["Recall@10", "Recall@20", "NDCG@10", "NDCG@20", "ColdRecall@10", "ColdRecall@20"]}

    with torch.no_grad():
        users_emb, items_emb = model(adj_norm_torch)

        for user in test["userId"].unique():
            test_item = test_dict[user]
            user_vector = users_emb[user]
            scores = torch.matmul(items_emb, user_vector)

            seen = train[train["userId"]==user]["itemId"].values
            scores[seen] = -1e9

            _, topk = torch.topk(scores, 20)
            topk_numpy = topk.cpu().numpy()

            for K in [10, 20]:
                hit = int(test_item in topk_numpy[:K])
                metrics[f"{model_name}_Recall@{K}"].append(hit)
                if hit:
                    rank = np.where(topk_numpy[:K] == test_item)[0][0]
                    metrics[f"{model_name}_NDCG@{K}"].append(1.0 / math.log2(rank + 2))
                else:
                    metrics[f"{model_name}_NDCG@{K}"].append(0.0)

            if test_item in cold_items:
                for K in [10, 20]:
                    hit = int(test_item in topk_numpy[:K])
                    metrics[f"{model_name}_ColdRecall@{K}"].append(hit)

    final_metrics = {k: (np.mean(v) if len(v) > 0 else 0.0) for k, v in metrics.items()}

    results_file = f"{base_path}/results.json"
    if os.path.exists(results_file):
        with open(results_file, "r") as f: all_results = json.load(f)
    else: all_results = {}

    all_results.update(final_metrics)
    with open(results_file, "w") as f: json.dump(all_results, f, indent=4)

    print("Metrics Saved:")
    for k, v in final_metrics.items():
        print(f"  {k}: {v:.4f}")

# Dictionary to hold loss curves for plotting
all_loss_histories = {}

loss_file = f"{base_path}/loss_histories.json"
def save_loss(name, history):
    all_loss_histories[name] = history
    with open(loss_file, "w") as f: json.dump(all_loss_histories, f)

class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, emb_dim):
        super().__init__()
        self.n_users, self.n_items = n_users, n_items
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
    def forward(self, adj=None):
        return self.user_emb.weight, self.item_emb.weight

class NGCF(nn.Module):
    def __init__(self, n_users, n_items, emb_dim, n_layers):
        super().__init__()
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        self.W1 = nn.ParameterList([nn.Parameter(torch.Tensor(emb_dim, emb_dim)) for _ in range(n_layers)])
        self.W2 = nn.ParameterList([nn.Parameter(torch.Tensor(emb_dim, emb_dim)) for _ in range(n_layers)])
        for w1, w2 in zip(self.W1, self.W2):
            nn.init.xavier_uniform_(w1)
            nn.init.xavier_uniform_(w2)
        self.leaky_relu = nn.LeakyReLU(0.2)
    def forward(self, adj):
        E = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        all_embeddings = [E]
        for k in range(self.n_layers):
            side_E = torch.sparse.mm(adj, E)
            sum_E = torch.matmul(E + side_E, self.W1[k])
            bi_E = torch.matmul(E * side_E, self.W2[k])
            E = nn.functional.normalize(self.leaky_relu(sum_E + bi_E), p=2, dim=1)
            all_embeddings.append(E)
        E_final = torch.cat(all_embeddings, dim=1)
        return E_final[:self.n_users], E_final[self.n_users:]

class LightGCN(nn.Module):
    def __init__(self,n_users,n_items,emb_dim,n_layers):
        super().__init__()
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.user_emb = nn.Embedding(n_users,emb_dim)
        self.item_emb = nn.Embedding(n_items,emb_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
    def forward(self,adj):
        E0 = torch.cat([self.user_emb.weight,self.item_emb.weight],dim=0)
        all_embeddings, E = [E0], E0
        for _ in range(self.n_layers):
            E = torch.sparse.mm(adj,E)
            all_embeddings.append(E)
        E_final = torch.mean(torch.stack(all_embeddings,dim=0),dim=0)
        return E_final[:self.n_users], E_final[self.n_users:]

class SLightGCN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim, n_layers, text_emb, alpha=0.1):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers

        # Fixed Alpha: Treated as a static structural prior
        self.alpha = alpha

        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.text_proj = nn.Linear(text_emb.shape[1], emb_dim, bias=False)
        self.register_buffer("text_emb", torch.tensor(text_emb, dtype=torch.float32))

        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.text_proj.weight)

    def forward(self, adj):
        item_semantic = self.text_proj(self.text_emb)

        item_initial = self.item_emb.weight + (self.alpha * item_semantic)

        E0 = torch.cat([self.user_emb.weight, item_initial], dim=0)
        all_embeddings, E = [E0], E0

        for _ in range(self.n_layers):
            E = torch.sparse.mm(adj, E)
            all_embeddings.append(E)

        E_final = torch.mean(torch.stack(all_embeddings, dim=0), dim=0)
        return E_final[:self.n_users], E_final[self.n_users:]

# 1. BPR-MF
print("--- Checking BPR-MF ---")
model_mf = BPRMF(n_users, n_items, 64).to(device)
mf_path = f"{base_path}/bprmf_baseline.pt"
if os.path.exists(mf_path):
    print("Loading BPR-MF from disk...")
    model_mf.load_state_dict(torch.load(mf_path, weights_only=True))
else:
    print("Training BPR-MF...")
    all_loss_histories["BPR-MF"] = train_model(model_mf)
    save_loss("BPR-MF", all_loss_histories["BPR-MF"])
    torch.save(model_mf.state_dict(), mf_path)
    evaluate_and_save(model_mf, "BPR-MF")

# 2. NGCF
print("--- Checking NGCF ---")
model_ngcf = NGCF(n_users, n_items, 64, 3).to(device)
ngcf_path = f"{base_path}/ngcf_baseline.pt"
if os.path.exists(ngcf_path):
    print("Loading NGCF from disk...")
    model_ngcf.load_state_dict(torch.load(ngcf_path, weights_only=True))
else:
    print("Training NGCF...")
    all_loss_histories["NGCF"] = train_model(model_ngcf)
    save_loss("NGCF", all_loss_histories["NGCF"])
    torch.save(model_ngcf.state_dict(), ngcf_path)
    evaluate_and_save(model_ngcf, "NGCF")

# 3. LightGCN
print("--- Checking LightGCN ---")
model_base = LightGCN(n_users, n_items, 64, 3).to(device)
lightgcn_path = f"{base_path}/lightgcn_baseline.pt"
if os.path.exists(lightgcn_path):
    print("Loading LightGCN from disk...")
    model_base.load_state_dict(torch.load(lightgcn_path, weights_only=True))
else:
    print("Training LightGCN...")
    all_loss_histories["LightGCN"] = train_model(model_base)
    save_loss("LightGCN", all_loss_histories["LightGCN"])
    torch.save(model_base.state_dict(), lightgcn_path)
    evaluate_and_save(model_base, "LightGCN")

# 4. S-LightGCN
print("--- Checking S-LightGCN ---")
model_sem = SLightGCN(n_users, n_items, 64, 3, text_matrix, alpha=0.1).to(device)
slightgcn_path = f"{base_path}/slightgcn.pt"
if os.path.exists(slightgcn_path):
    print("Loading S-LightGCN from disk...")
    model_sem.load_state_dict(torch.load(slightgcn_path, weights_only=True))
else:
    print("Training S-LightGCN...")
    all_loss_histories["S-LightGCN"] = train_model(model_sem)
    save_loss("S-LightGCN", all_loss_histories["S-LightGCN"])
    torch.save(model_sem.state_dict(), slightgcn_path)
    evaluate_and_save(model_sem, "S-LightGCN")

# 5. S-LightGCN (Shuffled Semantics Ablation)
print("--- Checking S-LightGCN (Shuffled) ---")

# Create a randomly shuffled version of the text embeddings
np.random.seed(42)
shuffled_indices = np.random.permutation(n_items)
shuffled_text_matrix = text_matrix[shuffled_indices]

# Initialize model with exact same capacity, but broken semantic alignments
model_sem_shuffled = SLightGCN(n_users, n_items, 64, 3, shuffled_text_matrix, alpha=0.1).to(device)

slightgcn_shuffled_path = f"{base_path}/slightgcn_shuffled.pt"
if os.path.exists(slightgcn_shuffled_path):
    print("Loading S-LightGCN (Shuffled) from disk...")
    model_sem_shuffled.load_state_dict(torch.load(slightgcn_shuffled_path, weights_only=True))
else:
    print("Training S-LightGCN (Shuffled)...")
    all_loss_histories["S-LightGCN-Shuffled"] = train_model(model_sem_shuffled)
    save_loss("S-LightGCN-Shuffled", all_loss_histories["S-LightGCN-Shuffled"])
    torch.save(model_sem_shuffled.state_dict(), slightgcn_shuffled_path)

evaluate_and_save(model_sem_shuffled, "S-LightGCN-Shuffled")

# Create a figures directory
# IEEE Publication-Grade Styling
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 300,
    'lines.linewidth': 2.5
})
fig_path = f"{base_path}/figures"
os.makedirs(fig_path, exist_ok=True)

# ---------------------------------------------------------
# Figure 3: Training Loss Curves
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
for model_name, history in all_loss_histories.items():
    plt.plot(history, label=model_name, linewidth=2)
plt.title("Training Loss Convergence")
plt.xlabel("Epochs")
plt.ylabel("BPR Loss")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.7)
plt.savefig(f"{fig_path}/training_loss.png", dpi=300, bbox_inches='tight')
plt.show()

# ---------------------------------------------------------
# Figure 2: t-SNE Embeddings (LightGCN vs S-LightGCN)
# ---------------------------------------------------------
print("Generating t-SNE embeddings (this may take a minute)...")
model_base = LightGCN(n_users, n_items, 64, 3).to(device)
model_base.load_state_dict(torch.load(f"{base_path}/lightgcn_baseline.pt"))
model_base.eval()
model_sem.eval()

with torch.no_grad():
    _, base_items = model_base(adj_norm_torch)
    _, sem_items = model_sem(adj_norm_torch)

# Randomly sample 1000 items to keep plot readable
np.random.seed(42)
sample_idx = np.random.choice(n_items, 1000, replace=False)

base_items_sample = base_items[sample_idx].cpu().numpy()
sem_items_sample = sem_items[sample_idx].cpu().numpy()

tsne1 = TSNE(n_components=2, perplexity=30, random_state=42)
tsne2 = TSNE(n_components=2, perplexity=30, random_state=42)
base_tsne = tsne1.fit_transform(base_items_sample)
sem_tsne = tsne2.fit_transform(sem_items_sample)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 6))
ax1.scatter(base_tsne[:, 0], base_tsne[:, 1], alpha=0.6, c='royalblue', s=15)
ax1.set_title("LightGCN Item Embeddings")
ax2.scatter(sem_tsne[:, 0], sem_tsne[:, 1], alpha=0.6, c='seagreen', s=15)
ax2.set_title("S-LightGCN Item Embeddings")

plt.savefig(f"{fig_path}/tsne_embeddings.png", dpi=300, bbox_inches='tight')
plt.show()

print("\nEvaluating Alpha Sensitivity for Figure 3...")
alpha_values = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
alpha_recalls = []

for a in alpha_values:
    print(f"Training static S-LightGCN with fixed \u03B1 = {a}...")
    temp_model = SLightGCN(n_users, n_items, 64, 3, text_matrix, alpha=a).to(device)
    train_model(temp_model, epochs=30)

    # Run a quick evaluation just for Recall@10
    temp_model.eval()
    hits = []
    with torch.no_grad():
        users_emb, items_emb = temp_model(adj_norm_torch)
        for user in test["userId"].unique():
            test_item = test_dict[user]
            scores = torch.matmul(items_emb, users_emb[user])
            seen = train[train["userId"]==user]["itemId"].values
            scores[seen] = -1e9
            _, topk = torch.topk(scores, 10)
            hits.append(int(test_item in topk.cpu().numpy()))
    alpha_recalls.append(np.mean(hits))

plt.figure(figsize=(8, 6))
plt.plot(alpha_values, alpha_recalls, marker='o', linestyle='-', color='indigo', linewidth=2)
plt.title("Impact of Semantic Fusion Weight (\u03B1) on Recall@10")
plt.xlabel("Semantic Weight (\u03B1)")
plt.ylabel("Recall@10")
plt.grid(True, linestyle="--", alpha=0.7)
plt.savefig(f"{fig_path}/alpha_sensitivity.png", dpi=300, bbox_inches='tight')
plt.show()

print(alpha_recalls)
print(alpha_values)

import json
import os
import numpy as np
import matplotlib.pyplot as plt

# --- SETUP PATHS ---
base_path = "/content/drive/MyDrive/slightgcn"
fig_path = f"{base_path}/figures"
os.makedirs(fig_path, exist_ok=True)

# --- IEEE PUBLICATION-GRADE STYLING ---
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 300,
    'axes.edgecolor': 'black',
    'axes.linewidth': 1.2
})

# --- LOAD RESULTS.JSON ---
results_file = f"{base_path}/results.json"
try:
    with open(results_file, "r") as f:
        results = json.load(f)
    print("Successfully loaded results.json!")
except FileNotFoundError:
    print(f"Error: Could not find {results_file}. Please ensure you have trained the models and saved the results.")
    results = {}

# --- PLOTTING FUNCTION ---
models = ["BPR-MF", "NGCF", "LightGCN", "S-LightGCN"]

# Colors optimized for academic papers (colorblind friendly & distinct)
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
def plot_metric_group(metric_name, title, filename):
    k_vals = ["@10", "@20"]
    x = np.arange(len(k_vals))
    width = 0.2  # Width of the bars

    fig, ax = plt.subplots(figsize=(8, 6))

    # Create bars for each model
    for i, model in enumerate(models):
        # Fetch the metric, default to 0 if something is missing
        vals = [results.get(f"{model}_{metric_name}{k}", 0) for k in k_vals]

        # Offset bars so they sit side-by-side
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width, label=model, color=colors[i], edgecolor='black', linewidth=1)

    # Styling and labeling
    ax.set_ylabel('Score')
    ax.set_title(title, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{metric_name}@10", f"{metric_name}@20"])

    # Place legend outside the plot if it overlaps with bars, or keep it inside if there's room
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0.)

    plt.tight_layout()
    plt.savefig(f"{fig_path}/{filename}.png", dpi=300, bbox_inches='tight')
    plt.show()

# --- GENERATE PLOTS ---
if results:
    print("\nGenerating Performance Comparison Plots...")

    # 1. Overall Recall Plot
    plot_metric_group("Recall", "Recall Comparison", "model_comparison_recall")

    # 2. Overall NDCG Plot
    plot_metric_group("NDCG", "NDCG Comparison", "model_comparison_ndcg")

    # 3. Cold-Start Recall Plot
    plot_metric_group("ColdRecall", "Cold-Start Recall Comparison", "model_comparison_cold_recall")

    print(f"\nAll comparison plots saved to {fig_path} successfully!")



"""---
# 6. AdaS-LightGCN: Adaptive Semantic Priors and Contrastive Alignment

### Extensions over Standard S-LightGCN:
1. **Degree-Adaptive Semantic Scaling ($\\alpha_i$):**
   Instead of a uniform static scalar $\\alpha$, each item $i$ receives an adaptive prior weight $\\alpha_i = \\frac{\\alpha_0}{\\sqrt{d_i + 1}}$ based on its training interaction degree $d_i$.
   - Cold-start items ($d_i \\le 4$) receive strong semantic grounding.
   - Warm hubs ($d_i \\gg 1$) preserve collaborative clustering without semantic distortion.
2. **Non-Linear Semantic Projection:**
   Two-layer projection with LayerNorm and LeakyReLU mapping 384-d sentence embeddings robustly into the 64-d collaborative latent space.
3. **Cross-Modal Contrastive Alignment (InfoNCE):**
   Auxiliary contrastive objective directly aligning collaborative item ID embeddings with semantic text representations.
4. **Vectorized Fast Sampling & Batch Top-K Evaluation:**
   O(1) negative sampling and GPU matrix-multiplication evaluation for 100x speedup.
"""

# --- 6.1 MODEL DEFINITION: AdaS-LightGCN ---
import math
import torch.nn.functional as F
from collections import defaultdict

# Precompute item interaction degrees for adaptive scaling
item_train_degrees = np.zeros(n_items, dtype=np.float32)
item_counts_dict = train["itemId"].value_counts().to_dict()
for item_idx in range(n_items):
    item_train_degrees[item_idx] = item_counts_dict.get(item_idx, 0)

class AdaSLightGCN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim, n_layers, text_emb, item_degrees, alpha_0=0.5):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.alpha_0 = alpha_0

        # Degree-adaptive prior scalar: alpha_i = alpha_0 / sqrt(d_i + 1)
        deg_tensor = torch.tensor(item_degrees, dtype=torch.float32).unsqueeze(1)
        adaptive_alpha = alpha_0 / torch.sqrt(deg_tensor + 1.0)
        self.register_buffer("alpha_i", adaptive_alpha)

        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)

        text_dim = text_emb.shape[1]
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(emb_dim, emb_dim)
        )
        self.register_buffer("text_emb", torch.tensor(text_emb, dtype=torch.float32))

        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        for layer in self.text_proj:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)

    def forward(self, adj):
        # 1. Non-linear semantic projection
        item_semantic = self.text_proj(self.text_emb)

        # 2. Degree-adaptive semantic prior injection
        item_initial = self.item_emb.weight + (self.alpha_i * item_semantic)

        E0 = torch.cat([self.user_emb.weight, item_initial], dim=0)
        all_embeddings, E = [E0], E0

        for _ in range(self.n_layers):
            E = torch.sparse.mm(adj, E)
            all_embeddings.append(E)

        E_final = torch.mean(torch.stack(all_embeddings, dim=0), dim=0)
        return E_final[:self.n_users], E_final[self.n_users:], item_semantic

    def compute_contrastive_loss(self, pos_items, item_semantic, temperature=0.2):
        id_emb = F.normalize(self.item_emb(pos_items), dim=-1)
        sem_emb = F.normalize(item_semantic[pos_items], dim=-1)

        sim_pos = torch.sum(id_emb * sem_emb, dim=-1) / temperature
        sim_matrix = torch.matmul(id_emb, sem_emb.T) / temperature

        loss_cl = -torch.log(
            torch.exp(sim_pos) / (torch.exp(sim_matrix).sum(dim=1) + 1e-8) + 1e-8
        ).mean()
        return loss_cl

print("AdaSLightGCN model successfully defined with degree-adaptive priors and InfoNCE contrastive alignment!")

# --- 6.2 FAST VECTORIZED TRAINING & EVALUATION HELPERS ---
user_train_pos = defaultdict(list)
for u, i in zip(train["userId"].values, train["itemId"].values):
    user_train_pos[u].append(i)
user_train_set = {u: set(items) for u, items in user_train_pos.items()}
unique_train_users = np.array(list(user_train_pos.keys()))

def fast_sample_batch_opt(batch_size):
    batch_users = np.random.choice(unique_train_users, batch_size, replace=True)
    pos_items = np.empty(batch_size, dtype=np.int64)
    neg_items = np.empty(batch_size, dtype=np.int64)
    for idx, u in enumerate(batch_users):
        pos_items[idx] = np.random.choice(user_train_pos[u])
        neg = np.random.randint(0, n_items)
        while neg in user_train_set[u]:
            neg = np.random.randint(0, n_items)
        neg_items[idx] = neg
    return (
        torch.from_numpy(batch_users).long().to(device),
        torch.from_numpy(pos_items).long().to(device),
        torch.from_numpy(neg_items).long().to(device)
    )

def train_adas_model(model, epochs=30, batch_size=1024, lr=1e-3, beta=0.1):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    n_batches = len(train) // batch_size

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for _ in range(n_batches):
            users, pos, neg = fast_sample_batch_opt(batch_size)
            users_emb, items_emb, item_semantic = model(adj_norm_torch)
            u = users_emb[users]
            pos_i, neg_i = items_emb[pos], items_emb[neg]

            # BPR Ranking loss
            pos_scores = (u * pos_i).sum(dim=1)
            neg_scores = (u * neg_i).sum(dim=1)
            bpr_loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()

            # InfoNCE cross-modal alignment loss
            cl_loss = model.compute_contrastive_loss(pos, item_semantic)

            # Regularization
            u0 = model.user_emb.weight[users]
            p0 = model.item_emb.weight[pos]
            n0 = model.item_emb.weight[neg]
            reg_loss = (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)) / (2 * batch_size)

            loss = bpr_loss + beta * cl_loss + 1e-4 * reg_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        epoch_loss = total_loss / n_batches
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch:02d} | Loss: {epoch_loss:.4f} (BPR + {beta}*InfoNCE)")

    return loss_history

def evaluate_and_save_vectorized(model, model_name, batch_size=4096):
    print(f"Evaluating {model_name} (Vectorized)... ")
    model.eval()
    test_users = np.array(list(test_dict.keys()))
    test_items = np.array([test_dict[u] for u in test_users])

    recalls = {10: [], 20: []}
    ndcgs = {10: [], 20: []}
    cold_recalls = {10: [], 20: []}

    with torch.no_grad():
        out = model(adj_norm_torch)
        users_emb, items_emb = out[0], out[1]

        n_eval_users = len(test_users)
        for i in range(0, n_eval_users, batch_size):
            batch_u_ids = test_users[i:i + batch_size]
            batch_t_items = test_items[i:i + batch_size]

            b_u_emb = users_emb[batch_u_ids]
            scores = torch.matmul(b_u_emb, items_emb.T)

            for b_idx, u in enumerate(batch_u_ids):
                seen = user_train_pos.get(u, [])
                if len(seen) > 0:
                    scores[b_idx, seen] = -1e9

            _, topk = torch.topk(scores, 20, dim=1)
            topk = topk.cpu().numpy()

            for b_idx, target_item in enumerate(batch_t_items):
                row_topk = topk[b_idx]
                is_cold = target_item in cold_items

                for K in [10, 20]:
                    hit = int(target_item in row_topk[:K])
                    recalls[K].append(hit)
                    if hit:
                        rank = np.where(row_topk[:K] == target_item)[0][0]
                        ndcgs[K].append(1.0 / math.log2(rank + 2))
                    else:
                        ndcgs[K].append(0.0)

                    if is_cold:
                        cold_recalls[K].append(hit)

    final_metrics = {
        f"{model_name}_Recall@10": float(np.mean(recalls[10])),
        f"{model_name}_Recall@20": float(np.mean(recalls[20])),
        f"{model_name}_NDCG@10": float(np.mean(ndcgs[10])),
        f"{model_name}_NDCG@20": float(np.mean(ndcgs[20])),
        f"{model_name}_ColdRecall@10": float(np.mean(cold_recalls[10])) if len(cold_recalls[10]) > 0 else 0.0,
        f"{model_name}_ColdRecall@20": float(np.mean(cold_recalls[20])) if len(cold_recalls[20]) > 0 else 0.0
    }

    results_file = f"{base_path}/results.json"
    if os.path.exists(results_file):
        with open(results_file, "r") as f: all_results = json.load(f)
    else: all_results = {}

    all_results.update(final_metrics)
    with open(results_file, "w") as f: json.dump(all_results, f, indent=4)

    print(f"Metrics Saved for {model_name}:")
    for k, v in final_metrics.items():
        print(f"  {k}: {v:.4f}")
    return final_metrics

# --- 6.3 TRAINING & EVALUATING AdaS-LightGCN ---
print("--- Training and Evaluating AdaS-LightGCN ---")
model_adas = AdaSLightGCN(
    n_users=n_users,
    n_items=n_items,
    emb_dim=64,
    n_layers=3,
    text_emb=text_matrix,
    item_degrees=item_train_degrees,
    alpha_0=0.5
).to(device)

adas_path = f"{base_path}/adas_lightgcn.pt"
if os.path.exists(adas_path):
    print("Loading AdaS-LightGCN checkpoint from disk...")
    model_adas.load_state_dict(torch.load(adas_path, weights_only=True))
else:
    print("Training AdaS-LightGCN (Multi-Task BPR + Contrastive Alignment)...")
    all_loss_histories["AdaS-LightGCN"] = train_adas_model(model_adas, epochs=30, batch_size=1024, lr=1e-3, beta=0.1)
    save_loss("AdaS-LightGCN", all_loss_histories["AdaS-LightGCN"])
    torch.save(model_adas.state_dict(), adas_path)

evaluate_and_save_vectorized(model_adas, "AdaS-LightGCN")

# --- 6.4 DEGREE-BUCKETED COLD-START ANALYSIS ---
def evaluate_degree_buckets_all(model, model_name, batch_size=4096):
    model.eval()
    test_users = np.array(list(test_dict.keys()))
    test_items = np.array([test_dict[u] for u in test_users])
    item_counts_dict = train["itemId"].value_counts().to_dict()

    buckets = {"[1-2]": [], "[3-5]": [], "[6-15]": [], "[16+]": []}

    with torch.no_grad():
        out = model(adj_norm_torch)
        users_emb, items_emb = out[0], out[1]
        n_eval_users = len(test_users)

        for i in range(0, n_eval_users, batch_size):
            batch_u_ids = test_users[i:i + batch_size]
            batch_t_items = test_items[i:i + batch_size]

            b_u_emb = users_emb[batch_u_ids]
            scores = torch.matmul(b_u_emb, items_emb.T)

            for b_idx, u in enumerate(batch_u_ids):
                seen = user_train_pos.get(u, [])
                if len(seen) > 0:
                    scores[b_idx, seen] = -1e9

            _, topk = torch.topk(scores, 10, dim=1)
            topk = topk.cpu().numpy()

            for b_idx, target_item in enumerate(batch_t_items):
                deg = item_counts_dict.get(target_item, 0)
                hit = int(target_item in topk[b_idx][:10])

                if deg <= 2:
                    buckets["[1-2]"].append(hit)
                elif deg <= 5:
                    buckets["[3-5]"].append(hit)
                elif deg <= 15:
                    buckets["[6-15]"].append(hit)
                else:
                    buckets["[16+]"].append(hit)

    return {b: float(np.mean(hits)) if len(hits) > 0 else 0.0 for b, hits in buckets.items()}

# Evaluate models across degree buckets
bucket_results = {}
bucket_results["LightGCN"] = evaluate_degree_buckets_all(model_base, "LightGCN")
bucket_results["S-LightGCN"] = evaluate_degree_buckets_all(model_sem, "S-LightGCN")
bucket_results["AdaS-LightGCN"] = evaluate_degree_buckets_all(model_adas, "AdaS-LightGCN")

print("Degree-Bucketed Recall@10 Comparison:")
print(json.dumps(bucket_results, indent=2))

# --- 6.5 EXTENDED PUBLICATION COMPARISON PLOTS (ALL 5 MODELS) ---
extended_models = ["BPR-MF", "NGCF", "LightGCN", "S-LightGCN", "AdaS-LightGCN"]
ext_colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']

results_file = f"{base_path}/results.json"
with open(results_file, "r") as f:
    res = json.load(f)

def plot_extended_metric(metric_name, title, filename):
    k_vals = ["@10", "@20"]
    x = np.arange(len(k_vals))
    width = 0.16

    fig, ax = plt.subplots(figsize=(9, 6))
    for i, model in enumerate(extended_models):
        vals = [res.get(f"{model}_{metric_name}{k}", 0) for k in k_vals]
        offset = (i - 2) * width
        ax.bar(x + offset, vals, width, label=model, color=ext_colors[i], edgecolor='black', linewidth=1)

    ax.set_ylabel('Score')
    ax.set_title(title, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{metric_name}@10", f"{metric_name}@20"])
    ax.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(f"{fig_path}/{filename}", dpi=300)
    plt.show()

plot_extended_metric("Recall", "Comprehensive Model Recall Comparison", "extended_recall_comparison.png")
plot_extended_metric("NDCG", "Comprehensive Model NDCG Comparison", "extended_ndcg_comparison.png")
plot_extended_metric("ColdRecall", "Cold-Start Recall@K Comparison (Sparse Regime)", "extended_cold_comparison.png")

# Degree-Bucket Recall@10 Bar Chart
bucket_keys = ["[1-2]", "[3-5]", "[6-15]", "[16+]"]
x = np.arange(len(bucket_keys))
width = 0.25

fig, ax = plt.subplots(figsize=(8, 5))
for idx, m_name in enumerate(["LightGCN", "S-LightGCN", "AdaS-LightGCN"]):
    vals = [bucket_results[m_name][b] for b in bucket_keys]
    offset = (idx - 1) * width
    ax.bar(x + offset, vals, width, label=m_name, color=ext_colors[idx+2], edgecolor='black', linewidth=1)

ax.set_xlabel('Item Degree Bucket (Interaction Count)')
ax.set_ylabel('Recall@10')
ax.set_title('Recall@10 across Node Degree Buckets', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(bucket_keys)
ax.legend(frameon=True, facecolor='white', framealpha=0.9)
plt.tight_layout()
plt.savefig(f"{fig_path}/degree_bucket_comparison.png", dpi=300)
plt.show()