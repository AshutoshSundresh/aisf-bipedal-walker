import gymnasium as gym

env = gym.make("BipedalWalker-v3", render_mode="human")
observation, info = env.reset()
print("Environment loaded successfully!")
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")
env.close()

