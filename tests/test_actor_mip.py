import numpy as np
import pytest
import torch

pyomo = pytest.importorskip("pyomo.environ")
pytest.importorskip("omlt")
pytest.importorskip("onnx")

from MIP_DQN import Actor_MIP
from random_generator_battery import ESSEnv


def _gurobi_available():
    solver = pyomo.SolverFactory("gurobi")
    return solver is not None and solver.available(exception_flag=False)


pytestmark = pytest.mark.skipif(not _gurobi_available(), reason="gurobi is required for Actor_MIP tests")


class SimpleCritic(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 1),
        )

    def forward(self, value):
        return self.net(value)


def _make_actor_mip():
    env = ESSEnv()
    critic = SimpleCritic(env.state_space.shape[0] + env.action_space.shape[0])
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.net[0].weight[0, env.state_space.shape[0] + 1] = 1.0
        critic.net[0].weight[1, env.state_space.shape[0] + 2] = 0.5
        critic.net[0].weight[2, env.state_space.shape[0] + 3] = 0.25
        critic.net[2].weight[0, 0] = 1.0
        critic.net[2].weight[0, 1] = 0.5
        critic.net[2].weight[0, 2] = 0.25

    actor_mip = Actor_MIP(
        scaled_parameters=env.get_actor_mip_config()["scaled_parameters"],
        batch_size=1,
        net=critic,
        state_dim=env.state_space.shape[0],
        action_dim=env.action_space.shape[0],
        env=env,
        constrain_on=True,
    )
    return env, actor_mip


def _projected_balance(env, state, action):
    scales = env.get_actor_mip_config()["scaled_parameters"]
    return (
        -action[0] * scales["battery_power"]
        + (action[1] * scales["dg1_ramping"] + state[4] * scales["dg1_output_scale"])
        + (action[2] * scales["dg2_ramping"] + state[5] * scales["dg2_output_scale"])
        + (action[3] * scales["dg3_ramping"] + state[6] * scales["dg3_output_scale"])
    )


def test_actor_mip_is_repeatable_and_reuses_cache():
    env, actor_mip = _make_actor_mip()
    state = env.reset()
    actor_action = np.zeros(env.action_space.shape[0], dtype=np.float32)

    action_1 = actor_mip.project_action(state, actor_action)
    cache_after_first_solve = dict(actor_mip.cache_stats)
    action_2 = actor_mip.project_action(state, actor_action)

    assert np.allclose(action_1, action_2)
    assert actor_mip.cache_stats == cache_after_first_solve

    net_load = state[3] * env.Netload_max
    projected_balance = _projected_balance(env, state, action_1)
    assert projected_balance >= net_load - env.grid.exchange_ability - 1e-5
    assert projected_balance <= net_load + env.grid.exchange_ability + 1e-5


def test_actor_mip_raises_clear_error_when_solver_is_missing():
    env, actor_mip = _make_actor_mip()
    actor_mip.solver_name = "missing_solver_for_test"

    with pytest.raises(RuntimeError, match="requires the 'missing_solver_for_test' solver"):
        actor_mip.project_action(env.reset(), np.zeros(env.action_space.shape[0], dtype=np.float32))
