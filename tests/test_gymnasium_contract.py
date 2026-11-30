"""Official Gymnasium API checks and dynamics parity against the prior archive."""
import hashlib
import json
import numpy as np
import pytest
from environment import GridWorld, LAYOUTS, generate_training_pool


def dynamics_digest():
    """Hash every one-step outcome from every reachable cell of six layouts
    and three generated maps, plus seeded resets and truncation checks.
    The reference hash was obtained from the unmodified fallback environment.
    """
    h = hashlib.sha256()
    def record(value):
        h.update(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())
        h.update(b'\n')
    envs = [(name, GridWorld(layout=name, observation_mode='map')) for name in sorted(LAYOUTS)]
    envs.extend(generate_training_pool(n=3, seed=293))
    for name, env in envs:
        record([name, env.size, sorted(env.obstacles), env.goal, env.starts])
        for seed in range(20):
            for selected_seed in (seed, None, None):
                obs, info = env.reset(seed=selected_seed)
                record([obs.tolist(), info])
        for pos in sorted(set(env.distances_to_goal()) - {env.goal}):
            for a in range(4):
                obs, info = env.reset(options={'start': pos})
                record([obs.tolist(), info, env.safe_actions(), a])
                obs, reward, terminated, truncated, info = env.step(a)
                record([obs.tolist(), reward, terminated, truncated, info])
    for mode in ('map', 'position'):
        env = GridWorld(size=3, obstacles=set(), max_steps=1, observation_mode=mode)
        env.reset(seed=42)
        obs, reward, terminated, truncated, info = env.step(1)
        record([obs.tolist(), reward, terminated, truncated, info])
    return h.hexdigest()


def test_prior_dynamics_unchanged():
    assert dynamics_digest() == '6f0ba5aaa4dd452c0a7c9fbdb20a8d4914a516295bef97daacae1908cb71dbae'


@pytest.mark.parametrize('mode', ['position', 'map'])
@pytest.mark.parametrize('layout', ['default_6x6', 'rooms', 'zigzag'])
def test_official_gymnasium_checker(mode, layout):
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env
    env = GridWorld(layout=layout, observation_mode=mode)
    assert isinstance(env, gym.Env)
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert isinstance(env.observation_space, gym.spaces.Box)
    check_env(env, skip_render_check=True)
    env.close()


def test_generated_layout_gymnasium_checker():
    from gymnasium.utils.env_checker import check_env
    _, env = generate_training_pool(n=1, seed=293)[0]
    check_env(env, skip_render_check=True)
    env.close()


def test_invalid_action_is_not_silently_coerced():
    env = GridWorld()
    env.reset(seed=0)
    for action in (1.5, '1', -1, 4):
        with pytest.raises(ValueError):
            env.step(action)
    assert env.steps == 0
    assert env.action_space.contains(np.int64(1))
