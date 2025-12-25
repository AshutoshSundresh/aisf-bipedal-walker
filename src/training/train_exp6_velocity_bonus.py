from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.wrappers.reward_wrapper import VelocityBonusWrapper
import gymnasium as gym
import time
from datetime import datetime

# Create directories
os.makedirs("models/exp6_velocity_bonus", exist_ok=True)
os.makedirs("logs/exp6_velocity_bonus", exist_ok=True)

# Create environment with custom reward
def make_env():
    env = gym.make("BipedalWalker-v3")
    env = VelocityBonusWrapper(env, velocity_bonus=1.0)
    return env

print("=" * 60)
print("Experiment 6: Velocity Bonus Reward")
print("=" * 60)
print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Create vectorized environment
print("Creating vectorized environment with velocity bonus reward...")
env = make_vec_env(make_env, n_envs=4)
print(f"Environment created: {env.num_envs} parallel environments")
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")
print(f"Reward shaping: Bonus for forward velocity (encourages faster movement)")
print(f"  - Velocity bonus: 1.0")
print()

# Create PPO model
print("Initializing PPO model...")
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    tensorboard_log="./logs/exp6_velocity_bonus/",
    device="cpu"
)
print("Model initialized successfully!")
print()

# Start training timer
start_time = time.time()
print("Starting training with velocity bonus reward...")
print(f"Total timesteps: 1,000,000")
print("-" * 60)

# Train the model
model.learn(total_timesteps=1_000_000)

# Calculate training time
end_time = time.time()
training_duration = end_time - start_time
hours = int(training_duration // 3600)
minutes = int((training_duration % 3600) // 60)
seconds = int(training_duration % 60)

print("-" * 60)
print("Training complete!")
print()

# Display statistics
print("=" * 60)
print("Training Statistics")
print("=" * 60)
print(f"Total timesteps: 1,000,000")
print(f"Training duration: {hours}h {minutes}m {seconds}s ({training_duration:.2f} seconds)")
print(f"Timesteps per second: {1_000_000 / training_duration:.2f}")
print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Save model
print("Saving model...")
model.save("models/exp6_velocity_bonus/ppo_1m")
print("Model saved to: models/exp6_velocity_bonus/ppo_1m")
print()

# Display model info
print("=" * 60)
print("Model Information")
print("=" * 60)
print(f"Policy: {model.policy}")
print(f"Learning rate: {model.learning_rate}")
print(f"Batch size: {model.batch_size}")
print(f"Number of environments: {env.num_envs}")
print(f"Reward shaping: Velocity bonus")
print(f"  - Velocity bonus: 1.0")
print()

print("=" * 60)
print("Next steps:")
print("  - View training logs: tensorboard --logdir=./logs/exp6_velocity_bonus/")
print("  - Load model: model = PPO.load('models/exp6_velocity_bonus/ppo_1m')")
print("  - Test model: Update test_model.py to load this model")
print("=" * 60)

