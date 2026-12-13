"""MAT adapted from URB's route-choice implementation; see mat.md for sources."""

import numpy as np
import torch

from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical


def linear(input_size, output_size, activate=False, bias=True):
    layer = nn.Linear(input_size, output_size, bias=bias)
    nn.init.orthogonal_(layer.weight, gain=2**0.5 if activate else 0.01)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


class Attention(nn.Module):
    def __init__(self, width, heads, causal=False):
        super().__init__()
        self.heads = heads
        self.causal = causal
        self.query = linear(width, width)
        self.key = linear(width, width)
        self.value = linear(width, width)
        self.output = linear(width, width)

    def split_heads(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, query, source, cache=None, position=None):
        q = self.split_heads(self.query(query))
        k = self.split_heads(self.key(source))
        v = self.split_heads(self.value(source))
        if cache is not None:
            keys, values = cache
            keys[:, :, position:position + 1] = k
            values[:, :, position:position + 1] = v
            k, v = keys[:, :, :position + 1], values[:, :, :position + 1]
        output = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal and cache is None)
        return self.output(output.transpose(1, 2).flatten(-2))


class EncoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention = Attention(width, heads)
        self.attention_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(linear(width, width, activate=True), nn.GELU(), linear(width, width))
        self.mlp_norm = nn.LayerNorm(width)

    def forward(self, x):
        x = self.attention_norm(x + self.attention(x, x))
        return self.mlp_norm(x + self.mlp(x))


class DecoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.action_attention = Attention(width, heads, causal=True)
        self.observation_attention = Attention(width, heads, causal=True)
        self.action_norm = nn.LayerNorm(width)
        self.observation_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(linear(width, width, activate=True), nn.GELU(), linear(width, width))
        self.mlp_norm = nn.LayerNorm(width)

    def forward(self, x, observations, cache=None, position=None):
        action_cache, observation_cache = (None, None) if cache is None else cache
        x = self.action_norm(x + self.action_attention(x, x, action_cache, position))
        x = self.observation_norm(
            observations + self.observation_attention(observations, x, observation_cache, position)
        )
        return self.mlp_norm(x + self.mlp(x))


class Transformer(nn.Module):
    def __init__(self, state_size, action_space_size, n_embd, n_head, n_block):
        super().__init__()
        self.action_size = action_space_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.encoder = nn.Sequential(
            nn.LayerNorm(state_size), linear(state_size, n_embd, activate=True),
            nn.GELU(), nn.LayerNorm(n_embd),
            *(EncoderBlock(n_embd, n_head) for _ in range(n_block)),
        )
        self.action_encoder = nn.Sequential(
            linear(action_space_size + 1, n_embd, activate=True, bias=False),
            nn.GELU(), nn.LayerNorm(n_embd),
        )
        self.decoder = nn.ModuleList(DecoderBlock(n_embd, n_head) for _ in range(n_block))
        self.value_head = nn.Sequential(
            linear(n_embd, n_embd, activate=True), nn.GELU(), nn.LayerNorm(n_embd), linear(n_embd, 1)
        )
        self.policy_head = nn.Sequential(
            linear(n_embd, n_embd, activate=True), nn.GELU(), nn.LayerNorm(n_embd),
            linear(n_embd, action_space_size),
        )
        self.live_projection = linear(state_size, n_embd, activate=True, bias=False)

    def encode(self, observations):
        scale = observations.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        return self.encoder(observations / scale), scale

    def add_live_observation(self, encoded, reset_obs, live_obs, scale):
        # Live traffic enters after fleet attention, so later departures cannot leak backwards.
        change = ((live_obs - reset_obs) / scale).asinh()
        return encoded + self.live_projection(change)

    def decode(self, observations, shifted_actions, caches=None, position=None):
        x = self.action_encoder(shifted_actions)
        for index, block in enumerate(self.decoder):
            cache = None if caches is None else caches[index]
            x = block(x, observations, cache, position)
        return self.policy_head(x)

    def forward(self, reset_obs, live_obs, actions, action_masks):
        encoded, scale = self.encode(reset_obs)
        encoded = self.add_live_observation(encoded, reset_obs, live_obs, scale)
        previous_actions = F.one_hot(actions[:, :-1], self.action_size)
        shifted_actions = F.pad(previous_actions, (1, 0, 1, 0)).to(encoded.dtype)
        shifted_actions[:, 0, 0] = 1.0
        logits = self.decode(encoded, shifted_actions)
        policy = Categorical(logits=logits.masked_fill(~action_masks, -torch.inf))
        return policy.log_prob(actions), self.value_head(encoded).squeeze(-1), policy.entropy()

    def start_decoding(self, encoded):
        batch_size, num_agents, _ = encoded.shape
        caches = encoded.new_empty(
            (len(self.decoder), 2, 2, batch_size, self.n_head, num_agents, self.n_embd // self.n_head)
        )
        token = encoded.new_zeros((batch_size, 1, self.action_size + 1))
        token[:, 0, 0] = 1.0
        return caches, token

    def act(self, observation, action_mask, token, caches, position, deterministic=False):
        logits = self.decode(observation, token, caches, position).squeeze(1)
        policy = Categorical(logits=logits.masked_fill(~action_mask, -torch.inf))
        action = policy.logits.argmax(dim=-1) if deterministic else policy.sample()
        token = F.pad(F.one_hot(action, self.action_size), (1, 0)).unsqueeze(1).to(observation.dtype)
        return action, policy.log_prob(action), token


class MAT:
    def __init__(self, state_size, action_space_size, device="cpu", batch_size=8,
                 lr=0.0003, num_epochs=3, n_embd=64, n_head=1, n_block=1,
                 clip_eps=0.2, normalize_advantage=True, entropy_coef=0.005,
                 value_loss_coef=1.0, max_grad_norm=0.5):
        self.device = device
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.clip_eps = clip_eps
        self.normalize_advantage = normalize_advantage
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.max_grad_norm = max_grad_norm
        self.policy_net = Transformer(state_size, action_space_size, n_embd, n_head, n_block).to(device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr, eps=1e-5)
        self.deterministic = False
        self.pending = set()
        self.memory = []
        self.loss = []

    @torch.no_grad()
    def start_day(self, observations, agent_ids):
        assert not self.pending, "Some AV actions did not receive rewards"
        self.agent_ids = [int(agent_id) for agent_id in agent_ids]
        self.position = 0
        self.day_records = []
        self.day_rewards = []
        self.reset_obs = self.encoded = self.scale = self.caches = self.token = None
        if not agent_ids:
            return
        self.reset_obs = torch.as_tensor(
            np.stack([observations[str(agent_id)] for agent_id in agent_ids]),
            dtype=torch.float32, device=self.device,
        ).unsqueeze(0)
        self.encoded, self.scale = self.policy_net.encode(self.reset_obs)
        self.caches, self.token = self.policy_net.start_decoding(self.encoded)

    @torch.no_grad()
    def act(self, state, agent_id, mask, record=True):
        position = self.position
        assert int(agent_id) == self.agent_ids[position], "RouteRL agent order differs from the MAT sequence"
        state = np.array(state, dtype=np.float32, copy=True)
        live_obs = torch.as_tensor(state, device=self.device).reshape(1, 1, -1)
        current = slice(position, position + 1)
        conditioned = self.policy_net.add_live_observation(
            self.encoded[:, current], self.reset_obs[:, current], live_obs, self.scale,
        )
        action_mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        action, log_prob, self.token = self.policy_net.act(
            conditioned, action_mask, self.token, self.caches, position, self.deterministic,
        )
        if record:
            self.pending.add(int(agent_id))
            value = self.policy_net.value_head(conditioned).item()
            self.day_records.append((state, action.item(), log_prob.item(), value, np.array(mask, dtype=bool, copy=True)))
        self.position += 1
        return action.item()

    def push(self, agent_id, reward):
        self.pending.remove(int(agent_id))
        self.day_rewards.append(reward)
        if not self.pending:
            assert self.position == len(self.agent_ids), "MAT day ended before every AV acted"
            states, actions, log_probs, values, masks = zip(*self.day_records)
            team_reward = sum(self.day_rewards) / len(self.day_rewards)
            # Keep completed rollouts on CPU; each entry is one whole, unpadded day.
            self.memory.append(dict(
                reset_obs=self.reset_obs.cpu(),
                live_obs=torch.as_tensor(np.stack(states)).unsqueeze(0),
                actions=torch.tensor([actions], dtype=torch.long),
                old_log_probs=torch.tensor([log_probs]),
                old_values=torch.tensor([values]),
                returns=torch.tensor([[team_reward]], dtype=torch.float32),
                masks=torch.as_tensor(np.stack(masks)).unsqueeze(0),
            ))
            self.day_records.clear()
            self.day_rewards.clear()

    def learn(self, batch_rng):
        if not self.memory:
            return
        advantages = [day["returns"] - day["old_values"] for day in self.memory]
        if self.normalize_advantage:
            all_advantages = torch.cat([advantage.flatten() for advantage in advantages])
            mean, std = all_advantages.mean(), all_advantages.std(unbiased=False)
            advantages = [(advantage - mean) / (std + 1e-8) for advantage in advantages]

        indices = list(range(len(self.memory)))
        step_loss = []
        for _ in range(self.num_epochs):
            batch_rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                num_decisions = sum(self.memory[index]["actions"].numel() for index in batch)
                self.optimizer.zero_grad()
                batch_loss = 0.0
                for index in batch:
                    day = {key: value.to(self.device) for key, value in self.memory[index].items()}
                    log_probs, values, entropy = self.policy_net(
                        day["reset_obs"], day["live_obs"], day["actions"], day["masks"],
                    )
                    ratio = (log_probs - day["old_log_probs"]).exp()
                    advantage = advantages[index].to(self.device)
                    policy_loss = -torch.minimum(
                        ratio * advantage, ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * advantage,
                    ).mean()
                    # Every action shares the terminal fleet return; no next-day bootstrap.
                    value_loss = 0.5 * (values - day["returns"]).square().mean()
                    loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
                    weight = day["actions"].numel() / num_decisions
                    (loss * weight).backward()
                    batch_loss += loss.item() * weight
                nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.optimizer.step()
                step_loss.append(batch_loss)

        self.loss.append(sum(step_loss) / len(step_loss))
        self.memory.clear()
