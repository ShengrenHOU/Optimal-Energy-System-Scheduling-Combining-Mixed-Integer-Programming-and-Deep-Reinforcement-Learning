import numpy as np
import pytest
import torch

import MIP_DQN
from MIP_DQN import Actor_MIP
from random_generator_battery import ESSEnv


class TinyCritic(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, 1)

    def forward(self, value):
        return self.linear(value)


def test_actor_mip_missing_optional_dependencies_raise_clear_error(monkeypatch):
    env = ESSEnv()
    critic = TinyCritic(env.state_space.shape[0] + env.action_space.shape[0])
    actor_mip = Actor_MIP(
        scaled_parameters=env.get_actor_mip_config()["scaled_parameters"],
        batch_size=1,
        net=critic,
        state_dim=env.state_space.shape[0],
        action_dim=env.action_space.shape[0],
        env=env,
        constrain_on=True,
    )

    monkeypatch.setattr(MIP_DQN, "pyo", None)
    monkeypatch.setattr(MIP_DQN, "OmltBlock", None)

    with pytest.raises(RuntimeError, match="requires pyomo, omlt, and their ONNX helpers"):
        actor_mip.project_action(env.reset(), np.zeros(env.action_space.shape[0], dtype=np.float32))


def test_actor_mip_bounds_are_centered_around_actor_action():
    env = ESSEnv()
    critic = TinyCritic(env.state_space.shape[0] + env.action_space.shape[0])
    actor_mip = Actor_MIP(
        scaled_parameters=env.get_actor_mip_config()["scaled_parameters"],
        batch_size=1,
        net=critic,
        state_dim=env.state_space.shape[0],
        action_dim=env.action_space.shape[0],
        env=env,
        constrain_on=True,
        projection_radius=0.75,
    )

    bounds = actor_mip.get_input_bounds(
        env.reset(),
        np.asarray([0.5, -0.5, 0.0, 0.9], dtype=np.float32),
    )[0]

    assert bounds[env.state_space.shape[0] + 0] == (-0.25, 1.0)
    assert bounds[env.state_space.shape[0] + 1] == (-1.0, 0.25)
    assert bounds[env.state_space.shape[0] + 2] == (-0.75, 0.75)
