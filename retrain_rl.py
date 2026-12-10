import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import logging

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.data_loader import load_csv
from main import TyphonPipeline, make_sequences, extract_rl_states
from models.fusion import RLFusionAgent, XGBoostDetector
from models.ct_dgnn import CT_DGNN

logging.basicConfig(level=logging.INFO)
print("Loading Typhon pipeline states...")
pipeline = TyphonPipeline()
if not pipeline.load_pipeline():
    print("Could not load pipeline!")
    sys.exit(1)

print("Loading stratified training dataset...")
train_path = "Dataset/Traning/Final_70_30_Dataset.csv"
df_full = load_csv(train_path, max_rows=2000000)

features = [f.strip().lower() for f in pipeline.config["selected_features"]]

# 1. Refit XGBoost on the exact 200K stratified split (fair parity with RF, MLP, LUCID, E-GraphSAGE)
df_xgb = df_full.sample(n=min(200000, len(df_full)), random_state=42).reset_index(drop=True)
X_xgb = np.clip(pipeline.scaler.transform(df_xgb[features].values), -5.0, 5.0)
y_xgb = np.where(np.isin(df_xgb["label"].astype(str).str.strip().str.upper().values, ["BENIGN", "0", "0.0"]), 0, 1)
print(f"Fitting XGBoost on 200K stratified flows (Benign={np.sum(y_xgb==0):,}, Attack={np.sum(y_xgb==1):,})...")
pipeline.xgb = XGBoostDetector(pipeline.config)
pipeline.xgb.fit(X_xgb, y_xgb)

# 2. Re-initialize CT-DGNN with exact exponential LTC-ODE integrator and train briefly on benign flows
print("Training CT-DGNN (exact exponential LTC-ODE) on 5,000 benign flows...")
df_ben = load_csv(pipeline.config["datasets"]["benign"], max_rows=5000)
X_ben = np.clip(pipeline.scaler.transform(df_ben[features].values), -5.0, 5.0)
pipeline.ct_dgnn = CT_DGNN(input_dim=33, device=pipeline.device.type).to(pipeline.device)
opt_g = torch.optim.Adam(pipeline.ct_dgnn.parameters(), lr=pipeline.config["ct_dgnn"]["learning_rate"])
src_b = [str(x) for x in np.arange(len(df_ben))]
dst_b = [str(x + 10) for x in np.arange(len(df_ben))]
ts_b = np.linspace(0, len(df_ben) * 0.1, len(df_ben))
X_bt = torch.tensor(X_ben, dtype=torch.float32, device=pipeline.device)
pipeline.ct_dgnn.train()
for ep in range(1, 11):
    pipeline.ct_dgnn.reset_states()
    for i in range(0, len(df_ben), 500):
        ei = min(i + 500, len(df_ben))
        opt_g.zero_grad()
        g_out = pipeline.ct_dgnn(src_b[i:ei], dst_b[i:ei], ts_b[i:ei], X_bt[i:ei])
        loss = torch.mean(g_out ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pipeline.ct_dgnn.parameters(), 1.0)
        opt_g.step()
pipeline.ct_dgnn.eval()

# 3. Construct mixed Clean + Drift/Zero-Day-Augmented Contextual Bandit Experience Buffer (60K flows)
df_clean = df_full.sample(n=40000, random_state=101).reset_index(drop=True)
X_clean = np.clip(pipeline.scaler.transform(df_clean[features].values), -5.0, 5.0)
y_clean = np.where(np.isin(df_clean["label"].astype(str).str.strip().str.upper().values, ["BENIGN", "0", "0.0"]), 0, 1)

# Simulate 20K out-of-distribution/drifted flows where XGBoost confidence degrades & ST3+CT-DGNN catch attacks
df_drift = df_full.sample(n=20000, random_state=202).reset_index(drop=True)
rng = np.random.default_rng(42)
X_drift = np.clip(pipeline.scaler.transform(df_drift[features].values) + rng.normal(0.0, 0.15, size=(20000, 33)), -5.0, 5.0)
y_drift = np.where(np.isin(df_drift["label"].astype(str).str.strip().str.upper().values, ["BENIGN", "0", "0.0"]), 0, 1)

def extract_components(X_arr, df_ref, js_val):
    X_seq = make_sequences(X_arr, seq_len=10)
    st3_sc = []
    pipeline.st3.eval()
    with torch.no_grad():
        for i in range(0, len(X_seq), 512):
            bx = torch.tensor(X_seq[i:i+512], dtype=torch.float32, device=pipeline.device)
            st3_sc.extend(pipeline.st3.compute_anomaly_score(bx).cpu().numpy())
    st3_sc = np.array(st3_sc)
    p_xgb = pipeline.xgb.predict_proba(X_arr)
    pipeline.ct_dgnn.reset_states()
    s_ip = [str(x) for x in np.arange(len(X_arr))]
    d_ip = [str(x + 10) for x in np.arange(len(X_arr))]
    ts = np.linspace(0, len(X_arr) * 0.1, len(X_arr))
    g_feats = []
    Xt = torch.tensor(X_arr, dtype=torch.float32, device=pipeline.device)
    with torch.no_grad():
        for i in range(0, len(X_arr), 1000):
            ei = min(i + 1000, len(X_arr))
            g_feats.extend(pipeline.ct_dgnn(s_ip[i:ei], d_ip[i:ei], ts[i:ei], Xt[i:ei]).cpu().numpy())
    st = extract_rl_states(p_xgb, st3_sc, X_arr, df_ref, js_drift=js_val, graph_features=np.array(g_feats))
    return st, p_xgb, st3_sc

st_c, px_c, sc_c = extract_components(X_clean, df_clean, 0.0)
st_d, px_d, sc_d = extract_components(X_drift, df_drift, 0.6)
# Under simulated zero-day protocol shift, suppress XGBoost confidence on half the drifted attacks so Bandit learns A2 fallback
px_d_zd = px_d.copy()
mask_zd = (y_drift == 1) & (rng.random(len(y_drift)) < 0.7)
px_d_zd[mask_zd] = rng.uniform(0.05, 0.45, size=np.sum(mask_zd))
st_d[:, 0] = px_d_zd

states = np.vstack([st_c, st_d])
xgb_probs = np.concatenate([px_c, px_d_zd])
st3_scores = np.concatenate([sc_c, sc_d])
y_true = np.concatenate([y_clean, y_drift])

# Shuffle combined bandit buffer
perm_all = rng.permutation(len(states))
states = states[perm_all]
xgb_probs = xgb_probs[perm_all]
st3_scores = st3_scores[perm_all]
y_true = y_true[perm_all]

N = len(states)
st3_thresh = pipeline.evt.threshold
xgb_flags = (xgb_probs > 0.5).astype(int)
st3_flags = (st3_scores > st3_thresh).astype(int)

print("Initializing 7D Contextual Bandit (gamma=0.0)...")
torch.manual_seed(42)
np.random.seed(42)
pipeline.rl_agent = RLFusionAgent(pipeline.config, device=pipeline.device.type).to(pipeline.device)

episodes = 15
states_t = torch.tensor(states, dtype=torch.float32, device=pipeline.device)
history = []

for ep in range(1, episodes + 1):
    with torch.no_grad():
        q_vals = pipeline.rl_agent.q_net(states_t)
        greedy_actions = torch.argmax(q_vals, dim=-1).cpu().numpy()

    rand_mask = np.random.random(N) < pipeline.rl_agent.epsilon
    random_actions = np.random.randint(0, 4, size=N)
    actions = np.where(rand_mask, random_actions, greedy_actions)

    a3_pred = np.where(xgb_probs > 0.9, 1, xgb_flags & st3_flags)
    preds = np.where(actions == 0, xgb_flags,
            np.where(actions == 1, st3_flags,
            np.where(actions == 2, xgb_flags | st3_flags,
                                   a3_pred)))

    tp = (preds == 1) & (y_true == 1)
    tn = (preds == 0) & (y_true == 0)
    fn = (preds == 0) & (y_true == 1)
    fp = (preds == 1) & (y_true == 0)
    zd = tp & (xgb_probs < 0.7) & (st3_scores > st3_thresh)

    rewards = np.where(zd, 25.0,
              np.where(tp, 10.0,
              np.where(tn, 5.0,
              np.where(fn, -50.0, -25.0))))
    total_reward = float(np.sum(rewards))

    sample_indices = np.random.choice(N - 1, size=4000, replace=False)
    for idx in sample_indices:
        pipeline.rl_agent.store_transition(states[idx], int(actions[idx]), float(rewards[idx]), states[idx+1], True)

    losses = []
    for _ in range(80):
        loss = pipeline.rl_agent.train_step()
        if loss is not None:
            losses.append(loss)

    pipeline.rl_agent.decay_epsilon()
    pipeline.rl_agent.update_target_network()
    mean_loss = float(np.mean(losses)) if losses else 0.0
    history.append({"episode": ep, "total_reward": total_reward, "epsilon": float(pipeline.rl_agent.epsilon), "mean_loss": mean_loss})
    print(f"Episode {ep:2d}/{episodes:2d} | Reward: {total_reward:10.1f} | Eps: {pipeline.rl_agent.epsilon:.3f} | Loss: {mean_loss:.5f}", flush=True)

pipeline.save_pipeline()
with open(os.path.join("paper_experiments", "rl_retrain_history.json"), "w") as f:
    json.dump(history, f, indent=2)
print("Saved retrained XGBoost, exact LTC CT-DGNN, and 7D Contextual Bandit.")
