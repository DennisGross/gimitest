import atexit
import warnings

import cloudpickle
import gymnasium as gym  # Importing gymnasium as gym to work as the base for the decorator
from PIL import Image
import numpy as np
class EnvDecorator:

    @staticmethod
    def check_return_values(func):
        # Call the function and capture its return value
        result = func()
        # Check if the result is a tuple (multiple return values)
        if isinstance(result, tuple):
            return len(result)
        elif result is None:
            return 0
        else:
            # If it's a single value
            return 1

    @staticmethod
    def is_turn_based(env):
        """Returns True for turn-based (PettingZoo AEC) environments, which expose `agent_selection`."""
        try:
            env.agent_selection
            return True
        except Exception:
            return False

    @staticmethod
    def decorate(env, gtest):
        if _is_vector_env(env):
            base = _innermost_vector_env(env)
            install = _vector_installer(base)
            if install is not None:
                # Parallel environments: every sub-environment gets its own copy of gtest
                return _decorate_vector_env(env, base, install, gtest)
            if _is_sb3(env, "VecEnv"):
                raise TypeError(f"Gimitest does not support {type(base).__name__}. Supported are Gymnasium's "
                                "SyncVectorEnv and AsyncVectorEnv and Stable-Baselines3's DummyVecEnv and "
                                "SubprocVecEnv. For SuperSuit, decorate the PettingZoo environment before converting it.")
            warnings.warn(f"{type(base).__name__} has no separate sub-environments, so it is tested as one environment "
                          "and the GTest methods receive batched values. For a GTest copy per sub-environment, create "
                          "it with gymnasium.make_vec(..., vectorization_mode='sync') or vectorization_mode='async'.",
                          stacklevel=2)
        number_of_return_values = EnvDecorator.check_return_values(env.reset)
        old_style = False
        if number_of_return_values == 1:
            old_style = True
        # Checked once here (the env has just been reset) instead of probing on every step/reset
        turn_based = EnvDecorator.is_turn_based(env)
        env.tmp_storage_of_state = None
        env.step = EnvDecorator.__decorate_step_function(env, env.step, gtest, old_style, turn_based)
        env.reset = EnvDecorator.__decorate_reset_function(env, env.reset, gtest, old_style, turn_based)
        env.render = EnvDecorator.__decorate_render_function(env, env.render, gtest)
        gtest.env = env
        return env

    @staticmethod
    def __decorate_step_function(env, original_step_function, gtest, old_style, turn_based):
        def wrapper(*action_args, **kwargs):
            if gtest.decorated:
                gtest.pre_step_configuration()
                # Agent selection in turn-based games, None otherwise
                agent_selection = env.agent_selection if turn_based else None

                # Makes it possible to test, for instance, alternative actions
                action = gtest.pre_step_test( agent_selection, action_args[0])
                if action is not None:
                    action_args = list(action_args)
                    action_args[0] = action
                    action_args = tuple(action_args)

                # Call the original step function
                if agent_selection is None:
                    if old_style:
                        original_next_state, original_reward, original_terminated, original_info = original_step_function(*action_args, **kwargs)
                        original_truncated = False
                    else:
                        original_next_state, original_reward, original_terminated, original_truncated, original_info = original_step_function(*action_args, **kwargs)
                else:
                    # A None action removes a finished agent from the game; keep what it last observed
                    leaving_agent_values = env.last() if action_args[0] is None else None
                    original_step_function(*action_args, **kwargs)
                    if not env.agents and leaving_agent_values is not None:
                        # The last agent left the game, nobody is left to observe
                        original_next_state, original_reward, original_terminated, original_truncated, original_info = leaving_agent_values
                    else:
                        original_next_state, original_reward, original_terminated, original_truncated, original_info = env.last()

                gtest.post_step_configuration()
                tmp_next_state = original_next_state
                tmp_reward = original_reward
                tmp_terminated = original_terminated
                tmp_truncated = original_truncated
                tmp_info = original_info
                tmp_state, tmp_action_args, tmp_next_state, tmp_reward, tmp_terminated, tmp_truncated, tmp_info = gtest.post_step_test(env.tmp_storage_of_state, action_args, original_next_state, original_reward, original_terminated, original_truncated, tmp_info, agent_selection)
                env.tmp_storage_of_state = original_next_state
                return tmp_next_state, tmp_reward, tmp_terminated, tmp_truncated, tmp_info
            else:
                return original_step_function(*action_args, **kwargs)


        return wrapper

    @staticmethod
    def __decorate_reset_function(env, original_reset_function, gtest, old_style, turn_based):
        def wrapper(*args, **kwargs):
            if gtest.decorated:
                gtest.pre_reset_test()
                more_args = gtest.pre_reset_configuration()
                # Check if more_args is instance
                if isinstance(more_args, dict)==False:
                    more_args = {}
                # update kwars with more_args
                kwargs.update(more_args)

                if turn_based:
                    # AEC reset() returns None; the first observation comes from last()
                    original_reset_function(*args, **kwargs)
                    next_state, reward, done, truncated, info = env.last()
                elif old_style:
                    next_state = original_reset_function(*args, **kwargs)
                    info = {}
                else:
                    next_state, info = original_reset_function(*args, **kwargs)


                tmp_next_state = gtest.post_reset_test()
                if tmp_next_state is not None:
                    next_state = tmp_next_state

                env.tmp_storage_of_state = next_state


                tmp_state = gtest.post_reset_configuration(next_state)
                if tmp_state is not None:
                    env.tmp_storage_of_state = tmp_state

                return env.tmp_storage_of_state, info
            else:
                return original_reset_function(*args, **kwargs)
        return wrapper

    @staticmethod
    def __decorate_render_function(env, original_render_function, gtest):
        def wrapper(*args, **kwargs):
            if gtest.decorated:
                # Call the original render function and get the image
                render_result = original_render_function(*args, **kwargs)

                if isinstance(render_result, np.ndarray):
                    # If the render result is a numpy array, convert it to a PIL Image
                    gtest.current_image = Image.fromarray(render_result)

                gtest.post_render()

                return render_result
            else:
                return original_render_function(*args, **kwargs)

        return wrapper


# Vectorized (parallel) environments
#
# Every sub-environment gets its own copy of the GTest (including its GLogger), so GTest subclasses
# work unchanged and all copies log into the same database. The copies are made when the vector
# environment is reset for the first time, so a GLogger added after decorate() is included.

def _is_vector_env(env):
    """Returns True for Gymnasium vector environments and Stable-Baselines3 VecEnvs."""
    return isinstance(env, gym.vector.VectorEnv) or _is_sb3(env, "VecEnv")


def _is_sb3(obj, class_name):
    return any(cls.__name__ == class_name and cls.__module__.startswith("stable_baselines3.")
               for cls in type(obj).__mro__)


def _innermost_vector_env(env):
    """Returns the vector environment below all vector wrappers (e.g. VecNormalize)."""
    while isinstance(env, gym.vector.VectorWrapper) or _is_sb3(env, "VecEnvWrapper"):
        env = env.env if isinstance(env, gym.vector.VectorWrapper) else env.venv
    return env


def _vector_installer(base):
    """Returns the function that installs GTest copies in the sub-environments of base, or None."""
    if isinstance(base, gym.vector.SyncVectorEnv) or _is_sb3(base, "DummyVecEnv"):
        return _install_in_process
    if isinstance(base, gym.vector.AsyncVectorEnv) or _is_sb3(base, "SubprocVecEnv"):
        return _install_in_workers
    return None


def _decorate_vector_env(vector_env, base, install, gtest):
    def reset(*args, **kwargs):
        gtest_bytes = _copyable_gtest(gtest)  # If this raises, the next reset() tries again
        del base.reset  # Back to the class's reset()
        install(base, gtest_bytes)
        return base.reset(*args, **kwargs)

    base.reset = reset
    gtest.env = vector_env
    return vector_env


def _copyable_gtest(gtest):
    """Returns the GTest pickled without its environment; every sub-environment unpickles its own copy."""
    env, gtest.env = gtest.env, None
    try:
        return cloudpickle.dumps(gtest)
    except Exception as e:
        raise TypeError(f"Every sub-environment gets its own copy of the GTest, but {type(gtest).__name__} "
                        f"cannot be copied (pickled): {e}") from e
    finally:
        gtest.env = env


def _decorate_sub_env(env, gtest_bytes):
    gtest = cloudpickle.loads(gtest_bytes)
    gtest.episode, gtest.step = -1, 0  # The copy starts with its own episodes
    return EnvDecorator.decorate(env, gtest)


def _install_in_process(base, gtest_bytes):
    for env in base.envs:
        _decorate_sub_env(env, gtest_bytes)


def _install_in_workers(base, gtest_bytes):
    """Installs a GTest copy in every sub-environment that runs in a worker process.

    Workers only run their own commands, but both vector environments can set an attribute of
    their sub-environments. The value is unpickled in the worker by _prepare_worker(), which gives
    gymnasium.Env a property whose setter installs the copy in the environment it is set on.
    """
    base.set_attr("_gimitest_gtest", _GTestForWorkers(gtest_bytes))
    installed = (base.call if isinstance(base, gym.vector.AsyncVectorEnv) else base.get_attr)("_gimitest_gtest")
    if not all(value is True for value in installed):
        raise TypeError("Gimitest could not install the GTest copies in the worker processes: "
                        "their environments must be gymnasium.Env instances.")
    _close_at_exit(base)


class _GTestForWorkers:
    """The GTest copy sent to the workers; unpickled there by _prepare_worker()."""

    def __init__(self, gtest_bytes):
        self.gtest_bytes = gtest_bytes

    def __reduce__(self):
        return _prepare_worker, (self.gtest_bytes,)


def _prepare_worker(gtest_bytes):
    if not isinstance(gym.Env.__dict__.get("_gimitest_gtest"), property):
        gym.Env._gimitest_gtest = property(_is_gtest_installed, _install_gtest_copy)
    return gtest_bytes


def _is_gtest_installed(env):
    return env.__dict__.get("_gimitest_installed", False)


def _install_gtest_copy(env, gtest_bytes):
    _decorate_sub_env(env, gtest_bytes)
    env.__dict__["_gimitest_installed"] = True


# Vector environments with worker processes are closed when the program exits. Otherwise
# multiprocessing would terminate their workers before the GLogger copies write their last steps.
_WORKER_VECTOR_ENVS = []


def _close_at_exit(base):
    if not _WORKER_VECTOR_ENVS:
        # Registered after multiprocessing's exit handler, so it runs before it
        atexit.register(_close_worker_vector_envs)
    _WORKER_VECTOR_ENVS[:] = [env for env in _WORKER_VECTOR_ENVS if not env.closed] + [base]


def _close_worker_vector_envs():
    for env in _WORKER_VECTOR_ENVS:
        if not env.closed:
            try:
                env.close(**({"timeout": 30} if isinstance(env, gym.vector.AsyncVectorEnv) else {}))
            except Exception:
                pass
