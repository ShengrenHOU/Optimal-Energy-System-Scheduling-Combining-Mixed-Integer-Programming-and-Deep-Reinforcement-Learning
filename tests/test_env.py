import numpy as np

from random_generator_battery import ESSEnv


def test_reset_and_step_contract():
    env = ESSEnv(episode_length=2)
    state = env.reset()

    assert state.shape == env.state_space.shape

    current_state, next_state, reward, done = env.step(np.zeros(env.action_space.shape[0], dtype=np.float32))

    assert current_state.shape == env.state_space.shape
    assert next_state.shape == env.state_space.shape
    assert isinstance(reward, float)
    assert done is False


def test_environment_uses_module_relative_data_paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    env = ESSEnv()
    state = env.reset()

    assert state.shape == env.state_space.shape
    assert env.DATA_DIR.name == "data"


def test_actor_mip_config_matches_environment_scaling():
    env = ESSEnv()
    config = env.get_actor_mip_config()

    assert config["state_names"] == env.state_names
    assert config["action_names"] == env.action_names
    assert config["scaled_parameters"]["battery_power"] == env.battery.max_charge
    assert config["scaled_parameters"]["dg3_output_scale"] == env.DG3_max


def test_state_space_allows_negative_net_load():
    env = ESSEnv()

    assert env.state_space.low[env.state_names.index("net_load")] == -1.0
