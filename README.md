# Gimitest
Gimitest tests Reinforcement Learning (RL) agents by hooking into their environment. You write a small test class, and Gimitest runs its methods before and after every `reset()` and `step()`, during training or evaluation. A test can change the environment (e.g. its physics or initial state), check or alter what the agent sees and does, and log every step into a database that you analyze with pandas.

Gimitest works with [Gymnasium](https://gymnasium.farama.org/) and [PettingZoo](https://pettingzoo.farama.org/) environments (single-agent, turn-based and parallel multi-agent, vectorized) and with agents from any library, e.g. [Stable-Baselines3](https://stable-baselines3.readthedocs.io/). Typical uses are search-based, adversarial, metamorphic and automated testing. Watch the [video](https://youtu.be/9WiWZyrUhLw) for a demonstration.


## 🚀 Installation
Requires Python 3.12 or newer:
```
pip install git+https://github.com/DennisGross/gimitest.git
```


## ⚡ Quick Start
Test a CartPole agent under random gravity and log the results:
```python
import random
import gymnasium as gym
from gimitest.env_decorator import EnvDecorator
from gimitest.gtest import GTest
from gimitest.gtest_decorator import GTestDecorator
from gimitest.glogger import GLogger

class GravityTest(GTest):
    def pre_reset_configuration(self):
        # Before every episode: a random gravity, stored with the episode
        self.episode_data["gravity"] = random.uniform(5.0, 15.0)
        self.env.unwrapped.gravity = self.episode_data["gravity"]

    def post_step_test(self, state, action, next_state, reward, terminated, truncated, info, agent_selection):
        # After every step: store the pole angle with the step
        self.step_data["pole_angle"] = float(next_state[2])
        return state, action, next_state, reward, terminated, truncated, info

env = gym.make("CartPole-v1")
m_gtest = GravityTest(env)
EnvDecorator.decorate(env, m_gtest)                     # run the test in this environment
m_logger = GLogger("cartpole_log")
GTestDecorator.decorate_with_logger(m_gtest, m_logger)  # log everything into "cartpole_log"

for episode in range(10):                               # your usual loop, unchanged
    state, info = env.reset()
    done = False
    while not done:
        action = env.action_space.sample()              # or your agent, e.g. model.predict(state)[0]
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

print(m_logger.create_episode_dataset(["gravity", "collected_reward"]))
m_logger.delete_database()
```
After `decorate(...)`, the rest of your code stays the same, also inside training libraries such as Stable-Baselines3.


## 👮🏼‍♂️ Writing Tests
Subclass `GTest` and override only the methods you need. They run in this order:

| Method | Runs | Return value |
|---|---|---|
| `pre_reset_test()` | before `reset()` | – |
| `pre_reset_configuration()` | before `reset()` | optional dict of extra `reset()` arguments, e.g. `{"seed": 7}` |
| `post_reset_test()` | after `reset()` | optional replacement for the initial observation |
| `post_reset_configuration(state)` | after `reset()` | optional replacement for the initial observation |
| `pre_step_configuration()` | before `step()` | – |
| `pre_step_test(agent_selection, action)` | before `step()` | optional replacement for the action |
| `post_step_configuration()` | after `step()` | – |
| `post_step_test(state, action, next_state, reward, terminated, truncated, info, agent_selection)` | after `step()` | these 7 values; the agent receives the ones you return |
| `post_render()` | after `render()` | – (`self.current_image` holds the frame as a PIL image) |

By convention, *configuration* methods change the environment and *test* methods check or change what the agent sees and does. `agent_selection` is the agent whose turn it is in PettingZoo turn-based environments, otherwise `None`.

Inside the methods you can use:
- `self.env`, the environment. Change its internals via `self.env.unwrapped`, e.g. `self.env.unwrapped.gravity = 5.0`. If you do not know where an attribute lives, `self.set_attribute(self.env, "gravity", 5.0)` and `self.get_attribute(self.env, "gravity")` find it in all wrappers and nested objects (e.g. MuJoCo's `model.opt`); `self.set_module_attribute(name, value)` changes a constant of the environment's module.
- `self.episode_data` and `self.step_data`, dicts that the logger stores with the current episode and step.
- `self.episode` and `self.step`, the current episode and step number (counted while a `GLogger` is attached).
- `self.agents` and `self.parameters`, whatever you passed to `GTest(env, agents=..., parameters=...)`, e.g. the agent's model for an adversarial test.

Set `m_gtest.decorated = False` to pause a test and `True` to resume it. Two helpers are ready to use: `gimitest.testing.random_search_based_state_independent_testing.RandomSearchBasedStateIndependentTesting(env, parameters={"gravity": {"lower_bound": 5.0, "upper_bound": 15.0, "type": "float"}})` samples environment parameters for every episode, and `gimitest.inspecting.inspect.get_environment_attributes(env, (int, float, bool), include_values=True)` lists the parameters an environment offers.


## 📊 Logging and Results
`GLogger` stores every step (state, action, next state, reward, `terminated`, `truncated`, info and `step_data`) and every episode (`episode_data` plus `collected_reward`, `number_of_states`, `entropy_of_actions`, `number_of_unique_actions` and `avg_time_per_step`) in an SQLite database.
- `m_logger.create_episode_dataset(keys)` and `m_logger.create_step_dataset()` return pandas DataFrames (with `filepath=...`, also a CSV file). `load_episode(i)`, `load_episode_step(i, t)` and `count_episodes()` read single entries. To analyze a log in another script, open it with `GLogger("cartpole_log")`.
- Episodes are numbered like the test's episodes (0, 1, 2, ...). Use a new database for every run, or call `m_logger.delete_database()`: logging a single environment into a database that already contains these episodes raises an error.
- To store results elsewhere as well, subclass `GLogger` and override `own_step_storage(...)` and `own_episode_storage(...)`.
- Logging is fast because it is buffered: data is written at the end of every episode, every `commit_interval` steps (`GLogger(path, commit_interval=100)`), before reading, and at exit. `m_logger.flush()` writes immediately.


## 🤖 Multi-Agent and Parallel Environments
**PettingZoo:** decorate turn-based (`env_fn.env()`) and parallel (`env_fn.parallel_env()`) environments the same way. In parallel environments, the methods receive dicts with one entry per agent.

**Vectorized environments**, which run many environments in parallel (e.g. for faster training), need no extra setup. Decorate them like a single environment:
```python
if __name__ == "__main__":  # Python needs this when environments run in worker processes
    envs = gym.make_vec("CartPole-v1", num_envs=8, vectorization_mode="async")  # or SB3's make_vec_env(..., vec_env_cls=SubprocVecEnv)
    m_gtest = GravityTest(envs)
    EnvDecorator.decorate(envs, m_gtest)
    m_logger = GLogger("cartpole_log")
    GTestDecorator.decorate_with_logger(m_gtest, m_logger)
    # ... train or evaluate as usual, e.g. PPO("MlpPolicy", envs).learn(100_000)
```
- At the first `reset()`, every sub-environment gets its own copy of your test and logger; inside the methods, `self.env` is that sub-environment. All copies log into the same database (in a new run, their episodes are added after the existing ones).
- With worker processes (`"async"`, SB3's `SubprocVecEnv`), the copies run in the workers. Keep your results in `episode_data` and `step_data` (attributes that a copy sets are not visible in your script), and keep your test picklable.
- Every copy starts identical, including random generators that your test creates in `__init__`. Draw random values from Python's `random` module (or create generators inside the methods), so that the sub-environments test different values.
- Supported are Gymnasium's `SyncVectorEnv` and `AsyncVectorEnv` (`vectorization_mode="sync"` or `"async"`) and SB3's `DummyVecEnv` and `SubprocVecEnv`, also inside wrappers like `VecNormalize`. Without `vectorization_mode`, `gym.make_vec` may create one batched environment, which is then tested as a whole (with a warning).
- With SuperSuit, decorate the PettingZoo environment, then convert it as usual (e.g. with `concat_vec_envs_v1`).


## 📚 Examples
The [`examples`](examples) folder contains complete use cases (see [examples/README.md](examples/README.md)): search-based and fuzz testing of Lunar Lander (`sbt/`), adversarial attacks on Mountain Car (`at/`), metamorphic testing of CartPole (`mt/`), turn-based (`tmarl_testing/`) and parallel (`pmarl_testing/`) multi-agent testing, LLM-based automated testing (`automated_testing/`), explanations of failed tests (`explaining_failed_tests/`), and short scripts for logging, rendering and inspecting environments.


## 🛠️ Development
```
git clone https://github.com/DennisGross/gimitest.git
cd gimitest
pip install -r requirements.txt
```


## 📜 Citation
If you use Gimitest in your research, please cite:
```
@software{Gross_gimitest_2025,
  author = {Gross, Dennis and Mazouni, Quentin and Spieker, Helge},
  license = {MIT},
  month = may,
  title = {{Gimitest: A Comprehensive Tool for Testing Reinforcement Learning Policies}},
  url = {https://github.com/DennisGross/gimitest},
  version = {1.0},
  year = {2025}
}
```
