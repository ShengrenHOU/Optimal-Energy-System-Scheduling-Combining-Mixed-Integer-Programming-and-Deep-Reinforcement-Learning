import os
import subprocess
import sys

import numpy as np

from MIP_DQN import AgentMIPDQN, ReplayBuffer, update_buffer
from random_generator_battery import ESSEnv


class RecordingProjector:
    def __init__(self):
        self.calls = []

    def project_action(self, state, actor_action):
        self.calls.append((np.asarray(state, dtype=np.float32), np.asarray(actor_action, dtype=np.float32)))
        return np.zeros_like(actor_action, dtype=np.float32)


def test_explore_env_uses_actor_mip_projection():
    env = ESSEnv(episode_length=2)
    agent = AgentMIPDQN()
    agent.init(8, env.state_space.shape[0], env.action_space.shape[0], learning_rate=1e-4)
    agent.state = env.reset()

    projector = RecordingProjector()
    trajectory = agent.explore_env(env, 2, actor_mip=projector)

    assert len(projector.calls) == 2
    assert len(trajectory) == 2
    assert np.allclose(np.asarray(trajectory[0][1][2:], dtype=np.float32), np.zeros(env.action_space.shape[0]))


def test_update_buffer_requires_explicit_buffer_and_gamma():
    buffer = ReplayBuffer(max_len=8, state_dim=7, action_dim=4)
    trajectory = [
        (np.zeros(7, dtype=np.float32), (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        (np.ones(7, dtype=np.float32), (0.5, 1.0, 0.1, 0.2, 0.3, 0.4)),
    ]

    steps, reward_mean = update_buffer(buffer, trajectory, gamma=0.99)
    buffer.update_now_len()

    assert steps == 2
    assert reward_mean.item() > 0
    assert buffer.now_len == 2


def test_script_smoke_runs_with_small_configuration(tmp_path):
    repo_root = os.path.dirname(os.path.dirname(__file__))
    script_path = os.path.join(repo_root, "MIP_DQN.py")
    env = os.environ.copy()
    env.update(
        {
            "MIP_DQN_RANDOM_SEEDS": "1234",
            "MIP_DQN_NUM_EPISODES": "1",
            "MIP_DQN_TARGET_STEP": "2",
            "MIP_DQN_INITIAL_BUFFER_SIZE": "2",
            "MIP_DQN_BATCH_SIZE": "1",
            "MIP_DQN_REPEAT_TIMES": "1",
            "MIP_DQN_MAX_MEMO": "32",
            "MIP_DQN_ENABLE_WANDB": "0",
            "MIP_DQN_USE_ACTOR_MIP": "0",
            "MIP_DQN_SAVE_NETWORK": "0",
            "MIP_DQN_SAVE_RECORDS": "0",
            "MIP_DQN_RUN_NAME": "pytest_smoke",
        }
    )

    result = subprocess.run(
        [sys.executable, script_path],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "training data have been saved" in result.stdout

