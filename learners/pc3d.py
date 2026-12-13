"""One-step PC3D for route choice; see pc3d.md for sources and adaptations."""

import copy
import numpy as np
import torch

from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

from .common import Network


class Actor(nn.Module):
    def __init__(self, state_size, action_space_size, num_hidden, widths,
                 context_size, ctx_reliance_min, ctx_reliance_max):
        super().__init__()
        self.input_layer = nn.Linear(state_size, widths[0])
        self.hidden_layers = nn.ModuleList(
            nn.Linear(widths[i], widths[i + 1]) for i in range(num_hidden)
        )
        self.context_head = nn.Linear(widths[-1], context_size)
        self.reliance_head = nn.Linear(widths[-1], 1)
        self.film_head = nn.Linear(context_size, 2 * widths[-1])
        self.gate_weight = nn.Parameter(torch.tensor(1.0))
        self.gate_bias = nn.Parameter(torch.tensor(0.0))
        self.policy_head = nn.Linear(widths[-1], action_space_size)
        self.ctx_reliance_min = ctx_reliance_min
        self.ctx_reliance_max = ctx_reliance_max

    def forward(self, state):
        h = torch.relu(self.input_layer(state))
        for layer in self.hidden_layers:
            h = torch.relu(layer(h))
        context = self.context_head(h)
        reliance = self.reliance_head(h).clamp(self.ctx_reliance_min, self.ctx_reliance_max)
        gate = torch.sigmoid(self.gate_weight * reliance + self.gate_bias)
        scale, shift = self.film_head(context).chunk(2, dim=-1)
        h = h * (1 + gate * scale) + gate * shift
        return self.policy_head(h), context, gate


class SetTokenTeacher(nn.Module):
    def __init__(self, state_size, set_embed_dim, num_tokens, num_hidden, widths):
        super().__init__()
        self.agent_mlp = Network(state_size, set_embed_dim, num_hidden, widths)
        self.token_queries = nn.Parameter(torch.randn(num_tokens, set_embed_dim) * 0.02)

    def tokens(self, fleet_obs):
        embeddings = self.agent_mlp(fleet_obs)
        attention = self.token_queries @ embeddings.T / embeddings.shape[-1]**0.5
        return attention.softmax(dim=-1) @ embeddings

    def forward(self, fleet_obs, local_obs):
        # Only the reset snapshot enters token pooling; live observations are independent queries.
        tokens = self.tokens(fleet_obs)
        queries = self.agent_mlp(local_obs)
        attention = queries @ tokens.T / tokens.shape[-1]**0.5
        return attention.softmax(dim=-1) @ tokens


class SetValueCritic(nn.Module):
    def __init__(self, state_size, set_embed_dim, num_tokens, num_hidden, widths):
        super().__init__()
        self.teacher = SetTokenTeacher(state_size, set_embed_dim, num_tokens, num_hidden, widths)
        self.value_head = Network(num_tokens * set_embed_dim + 1, 1, num_hidden, widths)

    def forward(self, fleet_obs):
        tokens = self.teacher.tokens(fleet_obs).flatten()
        # Count is training-only. Log scaling accommodates urban fleets with thousands of travelers.
        count = fleet_obs.new_tensor([len(fleet_obs)]).log1p()
        return self.value_head(torch.cat((tokens, count))).squeeze(-1)


class PC3D:
    def __init__(self, state_size, action_space_size, device="cpu", batch_size=8,
                 lr=0.0003, num_epochs=3, num_hidden=1, widths=[64, 64],
                 clip_eps=0.2, normalize_advantage=True, entropy_coef=0.01,
                 set_embed_dim=64, num_tokens=4, value_loss_coef=0.5,
                 distill_weight=0.1, teacher_ema_tau=0.01,
                 ctx_reliance_min=-6.0, ctx_reliance_max=4.0, max_grad_norm=1.0):
        self.device = device
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.clip_eps = clip_eps
        self.normalize_advantage = normalize_advantage
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.distill_weight = distill_weight
        self.teacher_ema_tau = teacher_ema_tau
        self.max_grad_norm = max_grad_norm
        self.policy_net = Actor(state_size, action_space_size, num_hidden, widths,
                                set_embed_dim, ctx_reliance_min, ctx_reliance_max).to(device)
        self.value_net = SetValueCritic(state_size, set_embed_dim, num_tokens, num_hidden, widths).to(device)
        self.target_teacher = copy.deepcopy(self.value_net.teacher).eval().requires_grad_(False)
        self.parameters = list(self.policy_net.parameters()) + list(self.value_net.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, lr=lr)
        self.deterministic = False
        self.pending = {}
        self.memory = []
        self.loss = []
        self.diagnostics = []

    @torch.no_grad()
    def start_day(self, observations, agent_ids):
        assert not self.pending, "Some AV actions did not receive rewards"
        self.day_records = []
        self.num_agents = len(agent_ids)
        self.reset_obs = self.old_value = None
        if not agent_ids:
            return
        self.reset_obs = torch.as_tensor(
            np.stack([observations[str(agent_id)] for agent_id in agent_ids]), dtype=torch.float32,
        )
        self.old_value = self.value_net(self.reset_obs.to(self.device)).cpu()

    @torch.no_grad()
    def act(self, state, agent_id, mask, record=True):
        # This path never reads the fleet, critic, teacher, or another traveler's state.
        state = np.array(state, dtype=np.float32, copy=True)
        logits, _, _ = self.policy_net(torch.as_tensor(state, device=self.device).unsqueeze(0))
        mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        policy = Categorical(logits=logits.masked_fill(~mask_tensor, -torch.inf))
        action = policy.logits.argmax(dim=-1) if self.deterministic else policy.sample()
        if record:
            key = int(agent_id)
            assert key not in self.pending, f"Agent {key} already has a pending action"
            self.pending[key] = (state, action.item(), policy.log_prob(action).item(),
                                 np.array(mask, dtype=bool, copy=True))
        return action.item()

    def push(self, agent_id, reward):
        self.day_records.append((*self.pending.pop(int(agent_id)), reward))
        if not self.pending:
            assert len(self.day_records) == self.num_agents, "PC3D day ended before every AV acted"
            states, actions, log_probs, masks, rewards = zip(*self.day_records)
            self.memory.append(dict(
                reset_obs=self.reset_obs,
                states=torch.as_tensor(np.stack(states)),
                actions=torch.tensor(actions, dtype=torch.long),
                old_log_probs=torch.tensor(log_probs),
                old_value=self.old_value,
                returns=torch.tensor(sum(rewards) / len(rewards), dtype=torch.float32),
                masks=torch.as_tensor(np.stack(masks)),
            ))
            self.day_records.clear()

    def learn(self, batch_rng):
        if not self.memory:
            return
        advantages = torch.stack([day["returns"] - day["old_value"] for day in self.memory])
        # A single-day tail has one shared advantage; centering it would erase its policy gradient.
        if self.normalize_advantage and len(self.memory) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        indices = list(range(len(self.memory)))
        step_stats = []
        for _ in range(self.num_epochs):
            batch_rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                num_decisions = sum(len(self.memory[i]["actions"]) for i in batch)
                self.optimizer.zero_grad()
                batch_stats = np.zeros(6)
                for index in batch:
                    day = {key: value.to(self.device) for key, value in self.memory[index].items()}
                    logits, student_context, gate = self.policy_net(day["states"])
                    policy = Categorical(logits=logits.masked_fill(~day["masks"], -torch.inf))
                    ratio = (policy.log_prob(day["actions"]) - day["old_log_probs"]).exp()
                    advantage = advantages[index].to(self.device)
                    policy_loss = -torch.minimum(
                        ratio * advantage, ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * advantage,
                    ).mean()
                    value_loss = 0.5 * (self.value_net(day["reset_obs"]) - day["returns"]).square()
                    with torch.no_grad():
                        teacher_context = self.target_teacher(day["reset_obs"], day["states"])
                    distill_loss = F.smooth_l1_loss(student_context, teacher_context)
                    weight = len(day["actions"]) / num_decisions
                    loss = weight * (policy_loss - self.entropy_coef * policy.entropy().mean()
                                     + self.distill_weight * distill_loss)
                    loss = loss + self.value_loss_coef * value_loss / len(batch)
                    loss.backward()
                    distill_mse = (student_context.detach() - teacher_context).square().mean()
                    batch_stats += np.array([
                        loss.item(), policy_loss.item() * weight, value_loss.item() / len(batch),
                        distill_loss.item() * weight, distill_mse.item() * weight, gate.mean().item() * weight,
                    ])
                nn.utils.clip_grad_norm_(self.parameters, self.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    for target, online in zip(self.target_teacher.parameters(), self.value_net.teacher.parameters()):
                        target.lerp_(online, self.teacher_ema_tau)
                step_stats.append(batch_stats)

        mean_stats = np.mean(step_stats, axis=0)
        self.loss.append(float(mean_stats[0]))
        self.diagnostics.append(dict(zip(
            ["policy_loss", "value_loss", "distill_loss", "distill_mse", "gate"], mean_stats[1:],
        )))
        self.memory.clear()
