import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import imageio
import os

# Create results directory if it doesn't exist
os.makedirs("results", exist_ok=True)

# Check if model exists
model_path = "models/exp7_obs_norm/ppo_1m"
normalize_path = "models/exp7_obs_norm/vec_normalize.pkl"

if not os.path.exists(f"{model_path}.zip"):
    print(f"Error: Model not found at {model_path}.zip")
    print("Please train the model first by running: python src/training/train_exp7_obs_norm.py")
    exit(1)

if not os.path.exists(normalize_path):
    print(f"Error: Normalization stats not found at {normalize_path}")
    print("Please train the model first by running: python src/training/train_exp7_obs_norm.py")
    exit(1)

# Create environment with proper lambda
def make_env():
    return gym.make("BipedalWalker-v3", render_mode="rgb_array")

print("Creating environment...")
env = DummyVecEnv([make_env])

# CRITICAL: Load normalization statistics
print("Loading normalization statistics...")
env = VecNormalize.load(normalize_path, env)
env.training = False  # Don't update stats during evaluation
env.norm_reward = False  # Don't normalize rewards during eval

# Load model
print(f"Loading model from {model_path}...")
model = PPO.load(model_path)

# Test the model
print("Running episode and recording frames...")
obs = env.reset()
frames = []
total_reward = 0
steps = 0

for _ in range(2000):
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, dones, infos = env.step(action)
    
    # Get frame from underlying environment
    frame = env.envs[0].render()
    if frame is not None:
        frames.append(frame)
    
    total_reward += rewards[0]  # rewards is array
    steps += 1
    
    # Print progress every 100 steps
    if steps % 100 == 0:
        print(f"  Step {steps}, Reward so far: {total_reward:.2f}")
    
    if dones[0]:  # dones is array
        break

env.close()

print(f"\nTest Results:")
print(f"Total reward: {total_reward:.2f}")
print(f"Total steps: {steps}")

# Save as GIF
print(f"\nSaving GIF with {len(frames)} frames...")
imageio.mimsave("results/obs_norm_walker.gif", frames, fps=30)
print(f"GIF saved to: results/obs_norm_walker.gif")

