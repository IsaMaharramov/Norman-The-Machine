from importlib.metadata import version

from gymnasium.envs.registration import register

__version__ = version("norman-reactor")

register(id="Norman/LoadFollow-v1", entry_point="norman.envs.load_follow:LoadFollowEnv")
register(id="Norman/AxialLoadFollow-v1", entry_point="norman.envs.load_follow:LoadFollowEnv",
         kwargs={"core": "axial"})
register(id="Norman/PlantLoadFollow-v1", entry_point="norman.envs.load_follow:LoadFollowEnv",
         kwargs={"secondary": True})
register(id="Norman/SMRLoadFollow-v1", entry_point="norman.envs.load_follow:LoadFollowEnv",
         kwargs={"design": "SMR"})
register(id="Norman/SMRAxialLoadFollow-v1", entry_point="norman.envs.load_follow:LoadFollowEnv",
         kwargs={"design": "SMR", "core": "axial"})
