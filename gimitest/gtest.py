import gymnasium as gym
import numpy as np
from collections import deque
import importlib
import copy
import inspect
import types

class GTest:

    def __init__(self, env, agents = None, parameters={}):
        self.env = env
        self.agents = agents
        self.episode = -1
        self.step = 0
        self.step_data = {}
        self.episode_data = {}
        self.parameters = parameters
        self.current_image = None
        self.decorated = True


    def pre_step_configuration(self):
        return None

    def pre_step_test(self, agent_selection, action):
        return None
    
    def post_step_configuration(self):
        return None
    
    def post_step_test(self, state, action, next_state, reward, terminated, truncated, info, agent_selection):
        return state, action, next_state, reward, terminated, truncated, info
    
    def pre_reset_configuration(self):
        return None
    
    def pre_reset_test(self):
        return None

    def post_reset_configuration(self, next_state):
        return None
    
    def post_reset_test(self):
        return None
    
    def post_render(self):
        return None

    def step_increment(self):
        self.step += 1

    def episode_increment(self):
        self.episode += 1
        self.step = 0
        self.step_data = {}
        self.episode_data = {}

    def set_module_attribute(self, attribute_name, n_value):
        """
        Sets the value of a specified attribute in the module where the current environment's class is defined.

        This method dynamically imports the module containing the environment's class and updates the specified attribute
        with a new value. It is useful for modifying global settings or constants that affect the behavior of the
        environment.

        Parameters:
        - attribute_name (str): The name of the attribute to modify in the module.
        - n_value: The new value to assign to the attribute. The type of this value depends on the attribute being modified.

        Returns:
            None
        """
        env_class = self.env.unwrapped.__class__
        module_name = env_class.__module__
        module = importlib.import_module(module_name)
        setattr(module, attribute_name, n_value)
        
    def get_module_attribute(self, attribute_name):
        """
        Retrieves the value of a specified attribute from the module where the current environment's class is defined.

        This method dynamically imports the module containing the environment's class and accesses the value of the
        specified attribute. It is useful for obtaining configuration settings or constants from the module that may
        influence the behavior of the environment.

        Parameters:
        - attribute_name (str): The name of the attribute to access in the module.

        Returns:
        The value of the specified attribute. The type of the return value depends on the attribute being accessed.
        If the attribute does not exist, an AttributeError will be raised.
        """
        env_class = self.env.unwrapped.__class__
        module_name = env_class.__module__
        module = importlib.import_module(module_name)
        return getattr(module, attribute_name)

    # Objects whose attributes are not searched
    _SEARCH_LEAF_TYPES = (type, types.ModuleType, str, bytes, bytearray, int, float, complex,
                          list, tuple, dict, set, frozenset, np.ndarray, np.generic)

    @staticmethod
    def __find_attribute_owner(root_obj, attribute_name, max_depth=10):
        """Finds the object that defines attribute attribute_name using breadth-first search.

        The search follows the objects stored in instance attributes (e.g. a wrapper's `env`,
        PettingZoo's `aec_env`, Box2D's `world`) and, for objects without instance attributes
        (C extensions like MuJoCo's `model.opt`, classes with __slots__), their public data
        attributes. Every object is visited at most once, and the search goes at most max_depth
        data attributes deep (they can create a new object on every access), so it always
        terminates. An object only counts if it defines the attribute itself (instance attribute,
        class attribute or property). Objects that merely forward it via __getattr__, like
        PettingZoo wrappers, are searched through: setting the attribute on such a wrapper would
        create a new attribute on the wrapper and leave the environment unchanged.

        Args:
            root_obj (object): The object to start the search from.
            attribute_name (str): The name of the attribute to find.
            max_depth (int): How many data attributes deep the search goes.

        Returns:
            object: The first object found that defines the attribute, otherwise None.
        """
        queue = deque([(root_obj, 0)])  # (object, number of data attributes on its path)
        visited = {id(root_obj): root_obj}  # Keeps the objects alive, so that their ids stay unique
        while queue:
            obj, depth = queue.popleft()
            try:
                inspect.getattr_static(obj, attribute_name)
                return obj
            except AttributeError:
                pass
            if isinstance(obj, GTest._SEARCH_LEAF_TYPES):
                continue
            values, from_data_attributes = GTest.__attribute_values(obj)
            if from_data_attributes and depth == max_depth:
                continue
            for child in values:
                if id(child) not in visited:
                    visited[id(child)] = child
                    queue.append((child, depth + from_data_attributes))
        return None

    @staticmethod
    def __attribute_values(obj):
        """Returns the values of obj's instance attributes, or else of its public data attributes.

        Returns:
            tuple: The values, and whether they come from data attributes.
        """
        try:
            attributes = vars(obj)
            return [attributes[name] for name in sorted(attributes, key=str)], False  # Alphabetical, like dir()
        except TypeError:
            pass  # No instance attributes (C extension or __slots__)
        values = []
        for name in dir(type(obj)):
            if not name.startswith("_") and inspect.isdatadescriptor(inspect.getattr_static(type(obj), name, None)):
                try:
                    values.append(getattr(obj, name))
                except Exception:
                    pass
        return values, True

    def set_attribute(self, env, attribute_name, n_value):
        """Sets the value of attribute attribute_name of the environment.
        
        Args:
            env (object): The gym environment object whose attribute needs to be modified.
            attribute_name (str): The name of the attribute to modify.
            n_value (object): The new value to set.

        Returns:
            None: Modifies the attribute of the environment in place.
        
        Raises:
            AttributeError: If attribute name does not exist in the environment.
        """
        owner = self.__find_attribute_owner(env, attribute_name)
        if owner is None:
            raise AttributeError(f"Attribute {attribute_name} does not exist in environment.")
        setattr(owner, attribute_name, n_value)

    def get_attribute(self, env, attribute_name):
        """Fetches the current attribute value of the environment.
        
        Args:
            env (object): The gym environment object whose state needs to be fetched.
            attribute_name (str): The name of the attribute to fetch.

        Returns:
            object: The attribute value of the environment.
        
        Raises:
            AttributeError: If attribute name does not exist in the environment.
        """
        owner = self.__find_attribute_owner(env, attribute_name)
        if owner is None:
            raise AttributeError(f"Attribute {attribute_name} does not exist in environment.")
        return getattr(owner, attribute_name)

    def clean_up(self):
        self.env.reset()