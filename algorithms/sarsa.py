from __future__ import annotations

from .base import TabularAgent


class SarsaAgent(TabularAgent):
    """On-policy TD(0): target = r + gamma * Q(s', a') with a' the action that is really executed next.

    ``terminated`` -> target = r. Time-limit truncation keeps the bootstrap term.
    """

    name = "sarsa"

    def observe(self, state, action, reward, next_state, next_action, terminated) -> float:
        key = state + (action,)
        target = reward if terminated else reward + self.gamma * float(self.q[next_state + (next_action,)])
        td_error = target - float(self.q[key])
        self.q[key] += self.alpha * td_error
        self.visits[key] += 1
        return td_error
