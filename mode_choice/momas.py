import numpy as np
from scipy.special import expit, logit


class Traveler:
    """MoMaS opinions adapted to routing, with learned human travel time as reference."""

    def __init__(self, agent_id, connections, pref_av, alpha, wom_weight, tau,
                 initial_tt_h, initial_experience, initial_wom, opinion_learning_rate, seed):
        self.rng = np.random.default_rng([agent_id + 1, seed])
        self.id = agent_id
        self.pref_av = pref_av
        self.alpha = alpha
        self.wom_weight = wom_weight
        self.connections = connections
        self.last_choice = 0
        self.cost = np.array([initial_tt_h, initial_tt_h], dtype=float)
        self.experience = initial_experience
        self.wom_signal = initial_wom
        self.opinion_learning_rate = opinion_learning_rate
        self.tried_av = False
        self.tau = tau

    def choose(self) -> int:
        u_h = self.get_utility(0)
        u_av = self.get_utility(1)

        p_av = expit((u_av - u_h) / self.tau)
        choice = int(self.rng.random() < p_av)
        self.last_choice = choice
        return choice

    def get_utility(self, mode: int) -> float:
        if mode == 0:
            return 0.5
        elif mode == 1:
            return (1 - self.wom_weight)*self.experience + self.wom_weight*self.wom_signal + self.pref_av
        else:
            raise ValueError("Mode must be 0 (conventional) or 1 (autonomous).")

    def update_opinion(self, opinion: float, signal: float) -> float:
        updated = expit(logit(opinion) + self.opinion_learning_rate * signal)
        return float(np.clip(updated, 0.01, 0.99))

    def learn(self, travel_time: float) -> None:
        if self.last_choice == 1:
            # Compare today's AV trip with the human time this traveler has learned.
            advantage = (self.cost[0] - travel_time) / self.cost[0]
            self.experience = self.update_opinion(self.experience, advantage)
            self.tried_av = True
        self.cost[self.last_choice] = (1 - self.alpha) * self.cost[self.last_choice] + self.alpha * travel_time

    def digest_wom(self, woms: dict) -> None:
        signal = sum(weight * (woms[agent_id] - self.wom_signal)
                     for agent_id, weight in self.connections.items())
        self.wom_signal = self.update_opinion(self.wom_signal, signal)

    def emit_wom(self) -> float:
        return self.get_utility(1)

    def get_state(self, mode="full") -> dict:
        if mode == "full":
            return {
                "id": self.id,
                "pref_av": self.pref_av,
                "alpha": self.alpha,
                "wom_weight": self.wom_weight,
                "connections": self.connections,
                "last_choice": self.last_choice,
                "cost": self.cost.tolist(),
                "experience": self.experience,
                "wom_signal": self.wom_signal,
                "opinion_learning_rate": self.opinion_learning_rate,
                "tried_av": self.tried_av,
                "tau": self.tau
            }
        elif mode == "short":
            return {
                "id": self.id,
                "last_choice": self.last_choice,
                "cost": self.cost.tolist(),
                "experience": self.experience,
                "wom_signal": self.wom_signal,
                "tried_av": self.tried_av
            }
        else:
            raise ValueError("Mode must be 'full' or 'short'.")
