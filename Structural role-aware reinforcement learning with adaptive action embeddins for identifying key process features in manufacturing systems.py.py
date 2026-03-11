import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import model_selection
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import log_loss
from torch import optim
from common.condition_independence_test import cond_indep_test
import time
from concurrent.futures import ThreadPoolExecutor
import math
from MBs.STMB import STMB
from xgboost import XGBClassifier
from scipy.stats import entropy as scipy_entropy
from MBs.common.SVM import SVM
import matplotlib.pyplot as plt
import seaborn as sns
from MBs.common.RandomOverSampler import RandomOverSampler

class HeteroGNNLayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_relations):
        super().__init__()
        self.num_relations = num_relations
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.self_linear = nn.Linear(input_dim, output_dim)

        self.relation_linears = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_relations)
        ])

        self.relation_attentions = nn.ModuleList([
            nn.Linear(2 * input_dim, 1) for _ in range(num_relations)
        ])

        self.relation_fusion = nn.Sequential(
            nn.Linear(output_dim * num_relations, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU()
        )

        self.gate = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.Sigmoid()
        )

        self._init_parameters()

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.self_linear.weight)
        nn.init.zeros_(self.self_linear.bias)
        for linear in self.relation_linears:
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
        for attn in self.relation_attentions:
            nn.init.xavier_uniform_(attn.weight)
            nn.init.zeros_(attn.bias)
        for layer in self.relation_fusion:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        for layer in self.gate:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, adj_list, node_features):
        n_nodes = node_features.size(0)
        device = node_features.device

        self_agg = self.self_linear(node_features)

        relation_aggs_list = []

        for r, adj in enumerate(adj_list):
            linear = self.relation_linears[r]
            attn = self.relation_attentions[r]

            transformed = linear(node_features)
            relation_agg_r = torch.zeros(n_nodes, self.output_dim, device=device)

            attention_scores = []
            for i in range(n_nodes):
                neighbors = torch.where(adj[i] > 0)[0]
                if len(neighbors) == 0:
                    continue
                source_feat = node_features[i].unsqueeze(0).repeat(len(neighbors), 1)
                target_feat = node_features[neighbors]
                pair_feat = torch.cat([source_feat, target_feat], dim=1)
                scores = attn(pair_feat)
                if scores.dim() > 1:
                    scores = scores.squeeze(-1)
                attention_scores.append((i, neighbors, scores))

            for i, neighbors, scores in attention_scores:
                weights = F.softmax(scores, dim=0)
                if weights.dim() == 0:
                    weights = weights.unsqueeze(0)
                agg = torch.sum(weights.unsqueeze(1) * transformed[neighbors], dim=0)
                relation_agg_r[i] = agg

            relation_aggs_list.append(relation_agg_r)

        if relation_aggs_list:
            relation_concat = torch.cat(relation_aggs_list, dim=-1)
            relation_fused = self.relation_fusion(relation_concat)
        else:
            relation_fused = torch.zeros_like(self_agg)

        gate_input = torch.cat([self_agg, relation_fused], dim=-1)
        gate_weight = self.gate(gate_input)
        output = gate_weight * self_agg + (1 - gate_weight) * relation_fused

        return F.relu(output)


class HeteroGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers=2, num_relations=3):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(HeteroGNNLayer(input_dim, hidden_dim, num_relations))
        for _ in range(n_layers - 2):
            self.layers.append(HeteroGNNLayer(hidden_dim, hidden_dim, num_relations))
        self.layers.append(HeteroGNNLayer(hidden_dim, output_dim, num_relations))

    def forward(self, adj_list, node_features):
        h = node_features
        for layer in self.layers:
            h = layer(adj_list, h)
        return h


class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.global_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def _split_heads(self, x):
        B, N, _ = x.shape
        return x.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def _merge_heads(self, x):
        B = x.size(0)
        return x.permute(0, 2, 1, 3).contiguous().view(B, 1, self.d_model)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.dim() == 2:
            embeddings = embeddings.unsqueeze(0)
        B, N, _ = embeddings.shape
        Q = self.Wq(self.global_query.expand(B, -1, -1))
        K = self.Wk(embeddings)
        V = self.Wv(embeddings)
        Qh = self._split_heads(Q)
        Kh = self._split_heads(K)
        Vh = self._split_heads(V)
        scores = torch.matmul(Qh, Kh.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, Vh)
        pooled = self._merge_heads(context)
        pooled = self.out(pooled).squeeze(1)
        return pooled


class MultiHeadActionScorer(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.combine_heads = nn.Linear(num_heads, 1)

    def forward(self, state_feats, action_feats, action_mask=None):
        B, N, D = action_feats.shape
        Q = self.Wq(state_feats)
        K = self.Wk(action_feats)
        Qh = Q.view(B, self.num_heads, 1, self.head_dim)
        Kh = K.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        scores_h = torch.matmul(Qh, Kh.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores_h = scores_h.squeeze(2)
        if action_mask is not None:
            mask = (~action_mask).unsqueeze(1)
            scores_h = scores_h.masked_fill(mask, -1e9)
        scores = self.combine_heads(scores_h.permute(0, 2, 1)).squeeze(-1)
        return scores


class PolicyNetwork(nn.Module):
    def __init__(self, gnn_output_dim, state_size, action_feat_dim, hidden_dim=128, num_heads=4):
        super().__init__()
        self.state_processor = nn.Sequential(
            nn.Linear(gnn_output_dim + state_size, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        self.action_processor = nn.Sequential(
            nn.Linear(action_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        self.attn_scorer = MultiHeadActionScorer(d_model=hidden_dim, num_heads=num_heads)
        self.value_net = nn.Sequential(
            nn.Linear(gnn_output_dim + state_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        for mod in [self.state_processor, self.action_processor, self.value_net]:
            for layer in mod:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(self, global_embed, state_vector, action_features, action_mask=None):
        B, N, _ = action_features.shape
        state_input = torch.cat([global_embed, state_vector], dim=-1)
        state_feats = self.state_processor(state_input)
        flat_actions = action_features.view(-1, action_features.size(-1))
        action_feats = self.action_processor(flat_actions).view(B, N, -1)
        action_scores = self.attn_scorer(state_feats, action_feats, action_mask)
        state_value = self.value_net(state_input)
        return action_scores, state_value


class SingleAgentRL:
    def __init__(self, state_size, num_nodes,
                 gamma=0.98, lr=1e-4, clip_ratio=0.2, entropy_coef=0.05, epochs=4, batch_size=64):
        self.state_size = state_size
        self.num_nodes = num_nodes
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.m = None
        self.lr = lr
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.epochs = epochs
        self.batch_size = batch_size
        self.embed_dim = 16
        self.num_action_types = 7
        self.action_feat_dim = 7 + 16 + 16 + 16 + 2
        self.trajectory = {
            'states': [], 'actions': [], 'log_probs': [], 'values': [],
            'rewards': [], 'dones': [], 'global_embeds': [],
            'all_action_features': [], 'action_masks': []
        }

    def set_env(self, env):
        self.m = env.m
        self.hetero_gnn = HeteroGNN(4, 32, self.embed_dim, 2, 3).to(self.device).float()
        self.attention_pool = MultiHeadAttentionPooling(self.embed_dim, 4).to(self.device).float()
        self.policy_net = PolicyNetwork(self.embed_dim, self.state_size, self.action_feat_dim, 64, 4).to(self.device).float()
        self.optimizer = optim.Adam([
            {'params': self.hetero_gnn.parameters()},
            {'params': self.attention_pool.parameters()},
            {'params': self.policy_net.parameters()}
        ], lr=self.lr, weight_decay=1e-5)

    def compute_node_embeddings(self, adj, order, dep_scores):
        n = adj.shape[0]
        node_features = torch.zeros((n, 4), dtype=torch.float32, device=self.device)
        in_deg = np.sum(adj, axis=0)
        out_deg = np.sum(adj, axis=1)
        degrees = in_deg + out_deg
        max_deg = np.max(degrees) if np.max(degrees) > 0 else 1.0
        for i, pos in enumerate(order):
            node_features[i, 0] = float(pos) / n
            node_features[i, 1] = 1.0 if i == self.m else 0.0
            node_features[i, 2] = float(degrees[i]) / max_deg
            node_features[i, 3] = dep_scores[i]
        T = self.m
        adj_p = np.zeros_like(adj)
        adj_c = np.zeros_like(adj)
        adj_s = np.zeros_like(adj)
        for i in range(n):
            if adj[i, T] == 1: adj_p[i, T] = 1
        for j in range(n):
            if adj[T, j] == 1: adj_c[T, j] = 1
        for j in range(n):
            if adj[T, j] == 1:
                for i in range(n):
                    if i != T and adj[i, j] == 1:
                        adj_s[i, j] = 1
        adj_list = [torch.tensor(adj_p, dtype=torch.float32, device=self.device),
                    torch.tensor(adj_c, dtype=torch.float32, device=self.device),
                    torch.tensor(adj_s, dtype=torch.float32, device=self.device)]
        return self.hetero_gnn(adj_list, node_features)

    def compute_global_embedding(self, embeddings):
        return self.attention_pool(embeddings).squeeze(0)

    def build_action_features(self, action, embeddings, global_embed, norm_degrees):
        t, A, C = action
        type_onehot = torch.zeros(7, dtype=torch.float32, device=self.device)
        type_onehot[t - 1] = 1.0
        A_embed = embeddings[A] if A < len(embeddings) else embeddings[-1]
        C_embed = embeddings[C] if C < len(embeddings) else embeddings[-1]
        deg_A = norm_degrees[A] if A < len(norm_degrees) else 0.0
        deg_C = norm_degrees[C] if C < len(norm_degrees) else 0.0
        return torch.cat([type_onehot, A_embed, C_embed, global_embed,
                         torch.tensor([deg_A, deg_C], dtype=torch.float32, device=self.device)])

    def select_action(self, state, available_actions, adj, order, dep_scores, step_count, max_steps):
        embeddings = self.compute_node_embeddings(adj, order, dep_scores)
        global_embed = self.compute_global_embedding(embeddings)
        in_deg = np.sum(adj, axis=0)
        out_deg = np.sum(adj, axis=1)
        degrees = in_deg + out_deg
        max_deg = np.max(degrees) if np.max(degrees) > 0 else 1.0
        norm_degrees = [d / max_deg for d in degrees]
        all_feats = []
        action_types = []
        for action in available_actions:
            feat = self.build_action_features(action, embeddings, global_embed, norm_degrees)
            all_feats.append(feat)
            action_types.append(action[0])
        num_actions = len(available_actions)
        if num_actions == 0:
            return 0, torch.tensor(0.0, device=self.device), 0.0, global_embed, [], torch.ones(0, dtype=torch.bool, device=self.device)
        action_mask = torch.ones(num_actions, dtype=torch.bool, device=self.device)
        action_features_tensor = torch.stack(all_feats).unsqueeze(0)
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        global_embed_tensor = global_embed.unsqueeze(0)
        with torch.no_grad():
            logits, value = self.policy_net(global_embed_tensor, state_tensor, action_features_tensor, action_mask.unsqueeze(0))
            alpha = max(0.0, 1.0 - (step_count / max_steps))
            if alpha > 0:
                bias = torch.zeros(1, num_actions, device=self.device)
                for i, t in enumerate(action_types):
                    if t in (1, 2, 3): bias[0, i] = alpha * 0.8
                    elif t in (4, 5, 6): bias[0, i] = -alpha * 0.8
                logits = logits + bias
            logits = logits - torch.max(logits, dim=-1, keepdim=True)[0]
            probs = F.softmax(logits, dim=-1)
            action_idx = torch.multinomial(probs, 1).item()
            log_prob = torch.log(probs[0, action_idx] + 1e-10)
            value = value.squeeze(0).item()
        return action_idx, log_prob, value, global_embed, all_feats, action_mask

    def store_transition(self, state, action_idx, reward, done, log_prob, value, global_embed, all_action_features, action_mask):
        self.trajectory['states'].append(state)
        self.trajectory['actions'].append(action_idx)
        self.trajectory['rewards'].append(reward)
        self.trajectory['dones'].append(done)
        self.trajectory['log_probs'].append(log_prob)
        self.trajectory['values'].append(value)
        self.trajectory['global_embeds'].append(global_embed.detach().clone())
        self.trajectory['all_action_features'].append([f.detach().clone() for f in all_action_features])
        self.trajectory['action_masks'].append(action_mask)

    def compute_gae(self, rewards, values, dones):
        advantages = np.zeros(len(rewards))
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_value = 0
            else:
                next_non_terminal = 1.0 - dones[t]
                next_value = values[t + 1]
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + self.gamma * 0.95 * next_non_terminal * last_gae
        return advantages

    def pad_action_features(self, action_features_list, max_actions):
        padded, masks = [], []
        for features in action_features_list:
            num_actions = len(features)
            padded_feat = torch.zeros(max_actions, self.action_feat_dim, device=self.device)
            mask = torch.zeros(max_actions, dtype=torch.bool, device=self.device)
            if num_actions > 0:
                padded_feat[:min(num_actions, max_actions)] = torch.stack(features[:max_actions])
                mask[:min(num_actions, max_actions)] = True
            padded.append(padded_feat)
            masks.append(mask)
        return torch.stack(padded), torch.stack(masks)

    def update(self):
        if len(self.trajectory['rewards']) == 0:
            return None, None, None
        max_actions = max(len(f) for f in self.trajectory['all_action_features'])
        if max_actions > 200: max_actions = 200
        states = torch.tensor(np.array(self.trajectory['states']), dtype=torch.float32, device=self.device)
        actions = torch.tensor(self.trajectory['actions'], dtype=torch.long, device=self.device)
        old_log_probs = torch.stack(self.trajectory['log_probs']).to(self.device).detach()
        old_values = torch.tensor(self.trajectory['values'], dtype=torch.float32, device=self.device).detach()
        rewards = torch.tensor(self.trajectory['rewards'], dtype=torch.float32, device=self.device)
        dones = torch.tensor(self.trajectory['dones'], dtype=torch.float32, device=self.device)
        global_embeds = torch.stack(self.trajectory['global_embeds']).to(self.device)
        padded_feats, action_masks = self.pad_action_features(self.trajectory['all_action_features'], max_actions)
        advantages = self.compute_gae(rewards.cpu().numpy(), old_values.cpu().numpy(), dones.cpu().numpy())
        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = advantages + old_values
        critic_losses, policy_losses, entropy_losses = [], [], []
        indices = np.arange(len(states))
        for _ in range(self.epochs):
            np.random.shuffle(indices)
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]
                action_scores, values = self.policy_net(global_embeds[batch_idx], states[batch_idx], padded_feats[batch_idx], action_masks[batch_idx])
                values = values.squeeze()
                probs = F.softmax(action_scores, dim=-1)
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(actions[batch_idx])
                entropy = dist.entropy().mean()
                ratios = torch.exp(new_log_probs - old_log_probs[batch_idx])
                surr1 = ratios * advantages[batch_idx]
                surr2 = torch.clamp(ratios, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages[batch_idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values, returns[batch_idx])
                total_loss = critic_loss + policy_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
                self.optimizer.step()
                critic_losses.append(critic_loss.item())
                policy_losses.append(policy_loss.item())
                entropy_losses.append(entropy.item())
        self.clear_trajectory()
        return np.mean(critic_losses), np.mean(policy_losses), np.mean(entropy_losses)

    def clear_trajectory(self):
        self.trajectory = {
            'states': [], 'actions': [], 'log_probs': [], 'values': [],
            'rewards': [], 'dones': [], 'global_embeds': [],
            'all_action_features': [], 'action_masks': []
        }

class MBEnv:
    def __init__(self, X, Y, max_steps, max_ci_candidates, pc_features=None, sp_features=None, max_actions=200):
        self.X, self.Y = X, Y
        self.max_steps = max_steps
        self.max_ci_candidates = max_ci_candidates
        self.max_actions = max_actions
        self.ci_executor = ThreadPoolExecutor(max_workers=4)

        self.pc_features = pc_features if pc_features is not None else []
        self.sp_features = sp_features if sp_features is not None else {}

        self.train_X, self.val_X, self.train_Y, self.val_Y = model_selection.train_test_split(
            X, Y, test_size=0.2, random_state=42, stratify=Y)

        self.model = XGBClassifier(random_state=42)
        m = X.shape[1]
        self.m = m

        self.adj = np.zeros((m + 1, m + 1), dtype=int)
        self.order = list(range(m + 1))
        self.step_count = 0
        self.discretizers = {}
        self._discretize_data()

        self.base_acc = self._get_base_accuracy()
        self.last_acc = self.base_acc

        self.last_bic = 0
        self.n_samples = len(self.train_Y)
        self.n_features = m

        self.dep_scores = None
        self._update_state()

    def _compute_bic_score(self, mb_nodes):
        if not mb_nodes:
            return -np.inf
        sel = list(mb_nodes)
        valid_sel = [f for f in sel if f < self.m]
        if not valid_sel:
            return -np.inf

        X_train_subset = self.train_X_discrete.iloc[:, valid_sel]
        X_val_subset = self.val_X_discrete.iloc[:, valid_sel]

        self.model.fit(X_train_subset, self.train_Y)
        y_pred_proba = self.model.predict_proba(X_val_subset)
        log_likelihood = -log_loss(self.val_Y, y_pred_proba, normalize=False)

        n_classes = len(np.unique(self.train_Y))
        n_params = len(valid_sel) * (n_classes - 1)
        bic = -2 * log_likelihood + n_params * np.log(self.n_samples)
        return bic

    def _compute_initial_dep_scores(self):
        dep_scores = np.zeros(self.m + 1)
        target_idx = self.m
        for i in range(self.m):
            _, dep = cond_indep_test(self.train_data, target_idx, i, cond_set=[], is_discrete=True)
            dep_scores[i] = dep
        dep_scores[self.m] = 1.0
        return dep_scores

    def _discretize_data(self):
        self.discretizers = {}
        for col in range(self.m):
            if len(self.train_X.iloc[:, col].unique()) > 20:
                discretizer = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='uniform')
                discretizer.fit(self.train_X.iloc[:, [col]])
                self.discretizers[col] = discretizer
            else:
                self.discretizers[col] = None

        def apply_discretization(data, dataset_name):
            data_discrete = data.copy()
            for col in range(self.m):
                if self.discretizers[col] is not None:
                    data_discrete.iloc[:, col] = self.discretizers[col].transform(data.iloc[:, [col]]).flatten()
            return data_discrete

        self.train_X_discrete = apply_discretization(self.train_X, "train")
        self.val_X_discrete = apply_discretization(self.val_X, "validation")

        self.train_data = pd.concat([self.train_X_discrete, self.train_Y], axis=1)
        self.train_data.columns = list(range(self.m)) + [self.m]
        self.ci_data = self.train_data.copy()
        self._discretized = True

    def _get_base_accuracy(self):
        self.model.fit(self.train_X_discrete, self.train_Y)
        return self.model.score(self.val_X_discrete, self.val_Y)

    def _update_state(self):
        T = self.adj.shape[0] - 1
        m = self.m
        parents = [1 if self.adj[i, T] == 1 else 0 for i in range(m)]
        children = [1 if self.adj[T, j] == 1 else 0 for j in range(m)]
        spouses = [0] * m
        for j in range(m):
            if self.adj[T, j] == 1:
                for i in range(m):
                    if self.adj[i, j] == 1 and i != T:
                        spouses[i] = 1

        time_progress = self.step_count / self.max_steps
        performance_trend = self.last_acc - self.base_acc

        graph_density = np.sum(self.adj) / (m * (m + 1))
        mb_size = len([p for p in parents if p]) + len([c for c in children if c]) + len([s for s in spouses if s])

        self.state = np.array(parents + children + spouses + [
            time_progress,
            performance_trend,
            graph_density,
            mb_size / m
        ])

    def reset(self):
        m = self.m
        T = m
        self.adj = np.zeros((m + 1, m + 1), dtype=int)
        self.order = list(range(m + 1))

        if self.pc_features or self.sp_features:
            selected_pc = random.sample(self.pc_features, int(0.75 * len(self.pc_features))) if self.pc_features else []
            parents, children = [], []
            for feature in selected_pc:
                if random.random() < 0.5:
                    parents.append(feature)
                else:
                    children.append(feature)

            selected_spouses = {}
            for child in children:
                if child in self.sp_features and self.sp_features[child]:
                    available_spouses = self.sp_features[child]
                    num_spouses = random.randint(0, len(available_spouses))
                    if num_spouses > 0:
                        selected_spouses[child] = random.sample(available_spouses, num_spouses)

            for parent in parents:
                if self.order.index(parent) > self.order.index(T):
                    self.order.remove(parent)
                    self.order.insert(self.order.index(T), parent)
                self.adj[parent, T] = 1
            for child in children:
                if self.order.index(child) < self.order.index(T):
                    self.order.remove(child)
                    self.order.insert(self.order.index(T) + 1, child)
                self.adj[T, child] = 1
            for child, spouses in selected_spouses.items():
                for spouse in spouses:
                    if self.order.index(spouse) > self.order.index(child):
                        self.order.remove(spouse)
                        self.order.insert(self.order.index(child), spouse)
                    self.adj[spouse, child] = 1

            print(f"Initialized based on MB: parents={parents}, children={children}, spouses={selected_spouses}")

        self.step_count = 0
        self.last_acc = self.base_acc
        self.dep_scores = self._compute_initial_dep_scores()
        self._update_state()
        return self.state, self.get_available_actions(), self.dep_scores.copy()

    def _build_valid_order(self, parents, children, selected_spouses, T):
        order, added = [], set()
        for parent in sorted(parents):
            if parent not in added:
                order.append(parent);
                added.add(parent)
        order.append(T);
        added.add(T)
        for child in sorted(children):
            if child in selected_spouses:
                for spouse in sorted(selected_spouses[child]):
                    if spouse not in added:
                        order.append(spouse);
                        added.add(spouse)
            if child not in added:
                order.append(child);
                added.add(child)
        for i in range(self.m + 1):
            if i not in added:
                order.append(i)
        return order

    def _compute_dep(self, feature, target_idx, cond_set_list):
        try:
            if cond_set_list is None:
                cond_set_list = []
            _, dep = cond_indep_test(
                self.ci_data,
                target_idx,
                feature,
                cond_set=cond_set_list,
                is_discrete=True
            )
            return dep
        except Exception as e:
            print(f"CI test error: {e}, feature {feature}, condition set {cond_set_list}")
            return 0.0

    def _get_best_feature_for_action(self, action_type, candidates, cond_set):
        if not candidates:
            return None
        if len(candidates) > self.max_ci_candidates:
            candidates = random.sample(candidates, self.max_ci_candidates)
        deps = []
        cond_set_list = cond_set if cond_set is not None else []
        target_idx = self.m
        futures = []
        for feature in candidates:
            futures.append(
                self.ci_executor.submit(
                    self._compute_dep, feature, target_idx, cond_set_list
                )
            )
        for future in futures:
            deps.append(future.result())
        if action_type in [1, 2, 3]:
            best_idx = np.argmax(deps)
            return candidates[best_idx]
        else:
            best_idx = np.argmin(deps)
            return candidates[best_idx]

    def _has_dependent_nodes(self, node):
        return any(self.adj[i, node] == 1 for i in range(len(self.adj)) if i != node)

    def get_available_actions_ci(self):
        T = self.adj.shape[0] - 1
        m = self.m
        ci_actions = []
        parents = {i for i in range(T) if self.adj[i, T] == 1}
        children = {j for j in range(T) if self.adj[T, j] == 1}

        candidate_parents = [A for A in range(m)
                             if A != T and A not in parents and A not in children]
        if candidate_parents:
            best_A = self._get_best_feature_for_action(1, candidate_parents, [])
            if best_A is not None:
                ci_actions.append((1, best_A, T))

        candidate_children = [C for C in range(m)
                              if C != T and C not in children and C not in parents]
        if candidate_children:
            best_C = self._get_best_feature_for_action(2, candidate_children, [])
            if best_C is not None:
                ci_actions.append((2, T, best_C))

        for C in children:
            candidate_spouses = []
            for A in range(m):
                if A == T or A == C or self.adj[A, C] != 0:
                    continue
                pos_A = self.order.index(A)
                pos_C = self.order.index(C)
                if pos_A < pos_C:
                    candidate_spouses.append(A)
                else:
                    has_dependent = False
                    for D in range(m + 1):
                        if D == A or D == C or D == T:
                            continue
                        if self.adj[D, A] == 1:
                            pos_D = self.order.index(D)
                            if pos_D > pos_C:
                                has_dependent = True
                                break
                    if not has_dependent:
                        candidate_spouses.append(A)
            if candidate_spouses:
                best_A = self._get_best_feature_for_action(3, candidate_spouses, cond_set=[C])
                if best_A is not None:
                    ci_actions.append((3, best_A, C))

        if parents:
            worst_A = self._get_best_feature_for_action(4, list(parents), [])
            if worst_A is not None:
                ci_actions.append((4, worst_A, T))
        if children:
            worst_C = self._get_best_feature_for_action(5, list(children), [])
            if worst_C is not None:
                ci_actions.append((5, T, worst_C))
        for C in children:
            current_spouses = [A for A in range(m)
                               if A != T and self.adj[A, C] == 1]
            if current_spouses:
                worst_A = self._get_best_feature_for_action(6, current_spouses, cond_set=[C])
                if worst_A is not None:
                    ci_actions.append((6, worst_A, C))

        if ci_actions:
            if self.step_count > self.max_steps * 0.8 or self.last_acc > 0.9:
                ci_actions.append((7, m, m))

        if not ci_actions:
            ci_actions.append((7, m, m))

        if len(ci_actions) > self.max_actions:
            ci_actions = random.sample(ci_actions, self.max_actions)

        return ci_actions

    def get_available_actions(self):
        ci_prob = 0.8 - 0.6 * min(1.0, self.step_count / self.max_steps)
        if random.random() < ci_prob:
            return self.get_available_actions_ci()

        T = self.adj.shape[0] - 1
        m = self.m
        actions = []
        parents = {i for i in range(T) if self.adj[i, T] == 1}
        children = {j for j in range(T) if self.adj[T, j] == 1}

        for A in range(m):
            if A != T and A not in parents and A not in children:
                actions.append((1, A, T))
        for C in range(m):
            if C != T and C not in children and C not in parents:
                actions.append((2, T, C))

        for C in children:
            for A in range(m):
                if A == T or A == C or self.adj[A, C] != 0:
                    continue
                pos_A = self.order.index(A)
                pos_C = self.order.index(C)
                if pos_A < pos_C:
                    actions.append((3, A, C))
                else:
                    has_dependent = False
                    for D in range(m + 1):
                        if D == A or D == C or D == T:
                            continue
                        if self.adj[D, A] == 1:
                            pos_D = self.order.index(D)
                            if pos_D > pos_C:
                                has_dependent = True
                                break
                    if not has_dependent:
                        actions.append((3, A, C))

        for A in parents:
            actions.append((4, A, T))
        for C in children:
            actions.append((5, T, C))
        for C in children:
            for A in range(m):
                if A != T and self.adj[A, C] == 1:
                    actions.append((6, A, C))

        if actions:
            if self.step_count > self.max_steps * 0.8 or self.last_acc > 0.9:
                actions.append((7, m, m))
        if not actions:
            actions.append((7, m, m))

        if len(actions) > self.max_actions:
            actions = random.sample(actions, self.max_actions)

        return actions

    def _calculate_reward(self, action_type=None):
        T = self.adj.shape[0] - 1
        m = self.m
        parents = [i for i in range(m) if self.adj[i, T] == 1]
        children = [j for j in range(m) if self.adj[T, j] == 1]
        spouses = []
        for j in children:
            for i in range(m):
                if self.adj[i, j] == 1 and i != T:
                    spouses.append(i)

        mb_nodes = set(parents) | set(children) | set(spouses)
        sel = list(mb_nodes)

        empty_penalty = 0.0
        if not sel:
            top_feature = np.argmax(self.dep_scores)
            sel = [int(top_feature)]
            empty_penalty = -1.0

        sel = [int(f) for f in sel]
        valid_sel = [f for f in sel if f < self.m]
        if not valid_sel:
            valid_sel = [0]

        self.model.fit(self.train_X_discrete.iloc[:, valid_sel], self.train_Y)
        acc = self.model.score(self.val_X_discrete.iloc[:, valid_sel], self.val_Y)
        acc_diff = acc - self.last_acc

        current_bic = self._compute_bic_score(mb_nodes)
        bic_diff = current_bic - self.last_bic if self.last_bic != 0 else 0
        self.last_bic = current_bic

        mb_size = len(mb_nodes)
        mb_ratio = mb_size / self.m

        progress = self.step_count / self.max_steps

        if progress < 0.3:
            acc_weight = 10.0
            bic_weight_pos = 0.05
            bic_weight_neg = 0.02
            size_penalty_base = 0.2
            exploration_bonus = 0.3
        elif progress < 0.7:
            acc_weight = 6.0
            bic_weight_pos = 0.15
            bic_weight_neg = 0.08
            size_penalty_base = 0.5
            exploration_bonus = 0.1
        else:
            acc_weight = 4.0
            bic_weight_pos = 0.25
            bic_weight_neg = 0.15
            size_penalty_base = 1.0
            exploration_bonus = 0.0

        reward = 0.0

        if acc_diff > 0:
            acc_reward = acc_weight * (np.exp(acc_diff * 10) - 1)
            if acc_diff > 0.05:
                acc_reward += 5.0
        elif acc_diff < 0:
            acc_reward = acc_weight * acc_diff * 3.0
        else:
            acc_reward = -0.1

        reward += acc_reward

        if bic_diff > 0:
            bic_reward = bic_diff * bic_weight_pos
        else:
            bic_reward = bic_diff * bic_weight_neg
        reward += bic_reward

        if mb_ratio > 0.5:
            size_penalty = size_penalty_base * (mb_ratio - 0.5) ** 2 * 10
        elif mb_ratio > 0.3:
            size_penalty = size_penalty_base * (mb_ratio - 0.3) * 2
        else:
            size_penalty = 0.0
        reward -= size_penalty

        reward += empty_penalty

        if acc > 0.90:
            reward += 10.0 * (acc - 0.90)
        elif acc > 0.85:
            reward += 5.0 * (acc - 0.85)

        if not hasattr(self, 'acc_stagnant_count'):
            self.acc_stagnant_count = 0

        if abs(acc_diff) < 0.001:
            self.acc_stagnant_count += 1
            if self.acc_stagnant_count > 5:
                reward -= 0.5
        else:
            self.acc_stagnant_count = 0

        reward = np.clip(reward, -10.0, 20.0)

        self.last_acc = acc

        return reward, acc

    def step(self, action_idx, available_actions):
        if not available_actions or action_idx < 0 or action_idx >= len(available_actions):
            print("Error: Invalid action selection")
            return self.state, -0.5, True, 0.0, [], self.dep_scores

        t, A, C = available_actions[action_idx]
        T = self.adj.shape[0] - 1
        pos = {n: i for i, n in enumerate(self.order)}

        if t == 1:
            if pos[A] > pos[T]:
                self.order.pop(pos[A])
                self.order.insert(pos[T], A)
            self.adj[A, T] = 1
        elif t == 2:
            if pos[C] < pos[T]:
                self.order.pop(pos[C])
                self.order.insert(pos[T] + 1, C)
            self.adj[T, C] = 1
        elif t == 3:
            if pos[A] > pos[C]:
                can_move = True
                for D in range(len(self.adj)):
                    if self.adj[D, A] == 1 and pos[D] > pos[C]:
                        can_move = False
                        break
                if can_move:
                    self.order.pop(pos[A])
                    self.order.insert(pos[C], A)
            self.adj[A, C] = 1
        elif t == 4:
            self.adj[A, T] = 0
        elif t == 5:
            self.adj[T, C] = 0
            for i in range(len(self.adj)):
                self.adj[i, C] = 0
        elif t == 6:
            self.adj[A, C] = 0

        reward, acc = self._calculate_reward(action_type=t)
        self._update_state()
        self.step_count += 1
        done = acc > 0.99 or self.step_count >= self.max_steps
        new_available_actions = self.get_available_actions()
        if t in [1, 2, 4, 5]:
            self.dep_scores = self._compute_initial_dep_scores()

        return self.state, reward, done, acc, new_available_actions, self.dep_scores


def print_upper_triangle(adj, order, T):
    n = len(order)
    row_sums = np.sum(adj, axis=1) - np.diag(adj)
    col_sums = np.sum(adj, axis=0) - np.diag(adj)
    node_sums = row_sums + col_sums
    active_nodes = [i for i in range(n) if node_sums[i] > 0 or i == T]
    if not active_nodes:
        active_nodes = [T]
    active_nodes = sorted(active_nodes, key=lambda x: order.index(x))
    sub_adj = adj[np.ix_(active_nodes, active_nodes)]
    print("   " + "".join([f"{n:>3}" for n in active_nodes]))
    for i, n_i in enumerate(active_nodes):
        row = []
        for j, n_j in enumerate(active_nodes):
            if j <= i:
                row.append("  -")
            else:
                row.append(f"{sub_adj[i, j]:3d}")
        print(f"{n_i:>3}" + "".join(row))


if __name__ == "__main__":
    print("=== Single Agent Markov Boundary Discovery Training Started (On-Policy PPO with Multi-Head Attention) ===")

    df = pd.read_csv('C:/Users/zhangjiaqi/Desktop/数据集(1)/标准数据集/2_ins_data - 分类处理为二分类/Insurance_s1000_v1.csv')
    X, Y = df.iloc[:, :-1], df.iloc[:, -1]
    
    n = 10
    t = np.zeros(n)
    accuracy = np.zeros((n, 3))
    precision = np.zeros((n, 3))
    recall = np.zeros((n, 3))
    f1_score = np.zeros((n, 3))
    mb_sizes_final = np.zeros(n)
    mb_sets = []

    for i in range(n):
        start_time = time.time()
        pc_features, sp_features = STMB(df, alaph=0.05, is_discrete=False)
        print(f"PC features: {pc_features}")
        print(f"Spouse features: {sp_features}")

        EPISODES, STEPS = 20, 40
        env = MBEnv(X, Y, max_steps=STEPS, max_ci_candidates=10,
                    pc_features=pc_features, sp_features=sp_features,
                    max_actions=200)
        m = X.shape[1]
        T = m
        state_size = env.state.shape[0]

        agent = SingleAgentRL(
            state_size=state_size,
            num_nodes=m,
            lr=1e-4,
            clip_ratio=0.2,
            entropy_coef=0.01,
            epochs=4,
            batch_size=64
        )
        agent.set_env(env)
        best_acc, best_adj, best_order = 0.0, None, None

        episode_data = {
            'rewards': [],
            'accuracies': [],
            'beat_accuracies': [],
            'global_best_acc': [],
            'losses': [],
            'mb_sizes': [],
            'action_types': []
        }

        global_best_acc_history = []

        for ep in range(1, EPISODES + 1):
            print(f"=== Episode {ep} ===")
            state, available_actions, dep_scores = env.reset()
            episode_reward = 0
            done = False
            episode_accuracies = []
            episode_action_types = []
            episode_best_acc = 0.0

            for st in range(1, STEPS + 1):
                try:
                    action_idx, log_prob, value, global_embed, all_action_features, action_mask = agent.select_action(
                        state, available_actions, env.adj, env.order, dep_scores, env.step_count, env.max_steps)

                    next_state, reward, done, acc, next_available_actions, next_dep_scores = env.step(
                        action_idx, available_actions)

                    agent.store_transition(
                        state,
                        action_idx,
                        reward,
                        done,
                        log_prob,
                        value,
                        global_embed,
                        all_action_features,
                        action_mask
                    )

                    if available_actions and 0 <= action_idx < len(available_actions):
                        action_type = available_actions[action_idx][0]
                        episode_action_types.append(action_type)

                    if acc > episode_best_acc:
                        episode_best_acc = acc

                    if acc > best_acc:
                        best_acc, best_adj, best_order = acc, env.adj.copy(), env.order.copy()
                        print(f"New global best acc: {best_acc:.4f} at episode {ep}, step {st}")

                    T = env.m
                    parents = {idx for idx in range(m) if env.adj[idx, T] == 1}
                    children = {j for j in range(m) if env.adj[T, j] == 1}
                    spouses = set()
                    for c in children:
                        for a in range(m):
                            if env.adj[a, c] == 1 and a != T:
                                spouses.add(a)
                    mb_nodes = parents | children | spouses

                    if available_actions and 0 <= action_idx < len(available_actions):
                        action_str = available_actions[action_idx]
                    else:
                        action_str = (7, env.m, env.m)

                    print(
                        f"Step {st:02d} — action:{action_str}, " +
                        f"MB: {mb_nodes}, size:{len(mb_nodes)}, " +
                        f"reward:{reward:.4f}, acc:{acc:.4f}, episode_best:{episode_best_acc:.4f}, global_best:{best_acc:.4f}"
                    )

                    state = next_state
                    available_actions = next_available_actions
                    dep_scores = next_dep_scores
                    episode_reward += reward
                    episode_accuracies.append(acc)

                    if done:
                        print(f"Early termination - termination condition met")
                        break
                except Exception as e:
                    print(f"Step execution error: {e}")
                    break

            T = env.m
            parents = {idx for idx in range(m) if env.adj[idx, T] == 1}
            children = {j for j in range(m) if env.adj[T, j] == 1}
            spouses = set()
            for c in children:
                for a in range(m):
                    if env.adj[a, c] == 1 and a != T:
                        spouses.add(a)
            mb_size = len(parents | children | spouses)
            episode_data['mb_sizes'].append(mb_size)

            try:
                critic_loss, policy_loss, entropy_loss = agent.update()
                if critic_loss is not None:
                    episode_data['losses'].append((critic_loss, policy_loss, entropy_loss))
                else:
                    episode_data['losses'].append((0, 0, 0))
            except Exception as e:
                print(f"Update error: {e}")
                episode_data['losses'].append((0, 0, 0))

            print(
                f"Episode {ep} finished — Cumulative reward: {episode_reward:.2f}, episode_best: {episode_best_acc:.4f}, global_best: {best_acc:.4f}")

        print(f"\n=== Training Finished ===\nGlobal best acc = {best_acc:.4f}")
        print(f"Total time: {time.time() - start_time:.2f} seconds")

        T = m
        parents = {idx for idx in range(m) if best_adj[idx, T] == 1}
        children = {j for j in range(m) if best_adj[T, j] == 1}
        spouses = set()
        for c in children:
            for a in range(m):
                if best_adj[a, c] == 1 and a != T:
                    spouses.add(a)
        mb_nodes = parents | children | spouses

        mb_sets.append(sorted(mb_nodes))

        print(f"Markov boundary nodes ({len(mb_nodes)}): {sorted(mb_nodes)}")
        print("\nUpper triangular adjacency matrix:")
        print_upper_triangle(best_adj, best_order, T)

        sel = list(mb_nodes)
        if not sel:
            sel = list(range(m))
        valid_sel = [f for f in sel if f < m]
        if not valid_sel:
            valid_sel = [0]

        accuracy0, precision0, recall0, f1_score0 = SVM(sel, df, T)
        end_time = time.time()
        accuracy[i, :] = accuracy0
        precision[i, :] = precision0
        recall[i, :] = recall0
        f1_score[i, :] = f1_score0
        t[i] = end_time - start_time
        mb_sizes_final[i] = len(mb_nodes)

        print(f"\n=== Experiment Result {i + 1}/{n} ===")
        print(f"Accuracy: {accuracy0}")
        print(f"Precision: {precision0}")
        print(f"Recall: {recall0}")
        print(f"F1-Score: {f1_score0}")
        print(f"MB set: {sorted(mb_nodes)}")

        env.ci_executor.shutdown()

    print("\n" + "=" * 60)
    print("=== Final Statistical Results (10-fold Cross Validation) ===")
    print("=" * 60)
    accuracy_mean = np.mean(accuracy, 0)
    precision_mean = np.mean(precision, 0)
    recall_mean = np.mean(recall, 0)
    f1_score_mean = np.mean(f1_score, 0)
    t_mean = np.mean(t, 0)
    mb_size_mean = np.mean(mb_sizes_final)

    print("\nAccuracy:")
    print(f"{accuracy_mean[0]:.4f} {accuracy_mean[1]:.4f} {accuracy_mean[2]:.4f}")

    print("\nPrecision:")
    print(f"{precision_mean[0]:.4f} {precision_mean[1]:.4f} {precision_mean[2]:.4f}")

    print("\nRecall:")
    print(f"{recall_mean[0]:.4f} {recall_mean[1]:.4f} {recall_mean[2]:.4f}")

    print("\nF1-Score:")
    print(f"{f1_score_mean[0]:.4f} {f1_score_mean[1]:.4f} {f1_score_mean[2]:.4f}")

    print(f"\nAverage time: {t_mean:.2f} seconds")
    print("=" * 60)
    print(f"Average MB size: {mb_size_mean:.2f}")

    print("\n=== MB Sets Details per Round ===")
    for i, mb_set in enumerate(mb_sets):
        print(f"Round {i + 1} MB set ({len(mb_set)} items): {mb_set}")

    if mb_sets:
        all_features = set()
        for mb_set in mb_sets:
            all_features.update(mb_set)

        print(f"\n=== MB Set Stability Analysis ===")
        print(f"Total features appeared across all rounds: {len(all_features)}")

        feature_freq = {}
        for feature in all_features:
            count = sum(1 for mb_set in mb_sets if feature in mb_set)
            feature_freq[feature] = count

        print("Feature appearance frequency:")
        for feature, freq in sorted(feature_freq.items(), key=lambda x: x[1], reverse=True):
            percentage = (freq / n) * 100
            print(f"  Feature {feature}: {freq}/{n} rounds ({percentage:.1f}%)")

        common_features = set(mb_sets[0])
        for mb_set in mb_sets[1:]:
            common_features.intersection_update(mb_set)

        print(f"\nCommon features appeared in all {n} rounds ({len(common_features)} items): {sorted(common_features)}")

        stability_score = len(common_features) / len(all_features) if all_features else 0
        print(f"MB set stability score: {stability_score:.4f}")