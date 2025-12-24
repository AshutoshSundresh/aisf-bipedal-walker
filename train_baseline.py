from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import gymnasium as gym
import os
import time
from datetime import datetime

# Create directories
os.makedirs("models", exist_ok=True)
os.makedirs("logs/baseline_1m", exist_ok=True)

print("=" * 60)
print("BipedalWalker Baseline Training")
print("=" * 60)
print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Create vectorized environment (4 parallel envs for faster training)
print("Creating vectorized environment...")
env = make_vec_env("BipedalWalker-v3", n_envs=4)
print(f"Environment created: {env.num_envs} parallel environments")
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")
print()

# Create PPO with default hyperparameters
print("Initializing PPO model...")
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    tensorboard_log="./logs/baseline_1m/",
    device="cpu"  # Explicitly use CPU
)
print("Model initialized successfully!")
print()

# Start training timer
start_time = time.time()
print("Starting baseline training...")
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
model.save("models/baseline_ppo_1m")
print("Model saved to: models/baseline_ppo_1m")
print()

# Display model info
print("=" * 60)
print("Model Information")
print("=" * 60)
print(f"Policy: {model.policy}")
print(f"Learning rate: {model.learning_rate}")
print(f"Batch size: {model.batch_size}")
print(f"Number of environments: {env.num_envs}")
print()

print("=" * 60)
print("Next steps:")
print("  - View training logs: tensorboard --logdir=./logs/baseline_1m/")
print("  - Load model: model = PPO.load('models/baseline_ppo_1m')")
print("  - Test model: python test_model.py")
print("=" * 60)

