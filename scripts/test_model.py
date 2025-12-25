import gymnasium as gym
from stable_baselines3 import PPO
import imageio
import numpy as np
import os

# Create results directory if it doesn't exist
os.makedirs("results", exist_ok=True)

# Check if model exists
model_path = "models/exp5_alternating_gait/ppo_1m"
if not os.path.exists(f"{model_path}.zip"):
    print(f"Error: Model not found at {model_path}.zip")
    print("Please train the model first by running: python src/training/train_exp5_alternating_gait.py")
    exit(1)

# Load trained model
print(f"Loading model from {model_path}...")
model = PPO.load(model_path)

# Create environment with rendering
print("Creating environment...")
env = gym.make("BipedalWalker-v3", render_mode="rgb_array")

# Record episode
print("Running episode and recording frames...")
frames = []
obs, info = env.reset()
done = False
total_reward = 0
steps = 0

while not done:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    total_reward += reward
    steps += 1
    
    # Capture frame
    frame = env.render()
    frames.append(frame)
    
    # Print progress every 100 steps
    if steps % 100 == 0:
        print(f"  Step {steps}, Reward so far: {total_reward:.2f}")

env.close()

# Save as GIF
print(f"\nSaving GIF with {len(frames)} frames...")
imageio.mimsave('results/alternating_gait_walker.gif', frames, fps=30)
print(f"Total reward: {total_reward:.2f}")
print(f"Total steps: {steps}")
print(f"GIF saved to: results/alternating_gait_walker.gif")
