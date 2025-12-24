from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.wrappers.reward_wrapper import LegLiftRewardWrapper
import gymnasium as gym
import time
from datetime import datetime

# Create directories
os.makedirs("models/exp3_reward_shaping", exist_ok=True)
os.makedirs("logs/exp3_reward_shaping", exist_ok=True)

# Create environment with custom reward
def make_env():
    env = gym.make("BipedalWalker-v3")
    env = LegLiftRewardWrapper(env, scraping_penalty=0.2, scraping_threshold=10)  # Penalize scraping only
    return env

print("=" * 60)
print("Experiment 3: Fixed Reward Shaping (Penalize Scraping Only)")
print("=" * 60)
print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Create vectorized environment
print("Creating vectorized environment with reward shaping...")
env = make_vec_env(make_env, n_envs=4)
print(f"Environment created: {env.num_envs} parallel environments")
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")
print(f"Reward shaping: Penalize scraping (continuous contact > 10 steps)")
print(f"  - Scraping penalty: 0.2")
print(f"  - Scraping threshold: 10 consecutive steps")
print()

# Create PPO model
print("Initializing PPO model...")
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    tensorboard_log="./logs/exp3_reward_shaping/",
    device="cpu"
)
print("Model initialized successfully!")
print()

# Start training timer
start_time = time.time()
print("Starting training with FIXED reward shaping...")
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
model.save("models/exp3_reward_shaping/ppo_1m")
print("Model saved to: models/exp3_reward_shaping/ppo_1m")
print()

# Display model info
print("=" * 60)
print("Model Information")
print("=" * 60)
print(f"Policy: {model.policy}")
print(f"Learning rate: {model.learning_rate}")
print(f"Batch size: {model.batch_size}")
print(f"Number of environments: {env.num_envs}")
print(f"Reward shaping: Penalize scraping (contact > 10 steps)")
print(f"  - Scraping penalty: 0.2")
print(f"  - Scraping threshold: 10 steps")
print()

print("=" * 60)
print("Next steps:")
print("  - View training logs: tensorboard --logdir=./logs/exp3_reward_shaping/")
print("  - Load model: model = PPO.load('models/exp3_reward_shaping/ppo_1m')")
print("  - Test model: Update test_model.py to load this model")
print("=" * 60)

