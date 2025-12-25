from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
import sys
import os
import time
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Create directories
os.makedirs("models/exp7_obs_norm", exist_ok=True)
os.makedirs("logs/exp7_obs_norm", exist_ok=True)

print("=" * 60)
print("Experiment 7: Observation Normalization")
print("=" * 60)
print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Create vectorized environment
print("Creating vectorized environment...")
env = make_vec_env("BipedalWalker-v3", n_envs=4)
print(f"Environment created: {env.num_envs} parallel environments")
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")
print()

# Add observation normalization wrapper
print("Adding observation normalization wrapper...")
env = VecNormalize(
    env,
    norm_obs=True,       # Normalize observations (CRITICAL)
    norm_reward=False,   # Don't normalize rewards (based on literature)
    clip_obs=10.0,       # Clip normalized obs to [-10, 10]
    clip_reward=10.0     # Not used since norm_reward=False
)
print("Normalization settings:")
print("  - norm_obs: True")
print("  - norm_reward: False")
print("  - clip_obs: 10.0")
print()

# Create PPO model
print("Initializing PPO model...")
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    tensorboard_log="./logs/exp7_obs_norm/",
    device="cpu"
)
print("Model initialized successfully!")
print()

# Start training timer
start_time = time.time()
print("Starting training with observation normalization...")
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

# Save model and normalization statistics
print("Saving model and normalization statistics...")
model.save("models/exp7_obs_norm/ppo_1m")
env.save("models/exp7_obs_norm/vec_normalize.pkl")
print("Model saved to: models/exp7_obs_norm/ppo_1m")
print("Normalization stats saved to: models/exp7_obs_norm/vec_normalize.pkl")
print()

# Display model info
print("=" * 60)
print("Model Information")
print("=" * 60)
print(f"Policy: {model.policy}")
print(f"Learning rate: {model.learning_rate}")
print(f"Batch size: {model.batch_size}")
print(f"Number of environments: {env.num_envs}")
print(f"Observation normalization: Enabled")
print(f"  - norm_obs: True")
print(f"  - norm_reward: False")
print(f"  - clip_obs: 10.0")
print()

print("=" * 60)
print("Next steps:")
print("  - View training logs: tensorboard --logdir=./logs/exp7_obs_norm/")
print("  - Load model: model = PPO.load('models/exp7_obs_norm/ppo_1m')")
print("  - Load normalization: env = VecNormalize.load('models/exp7_obs_norm/vec_normalize.pkl', env)")
print("  - Test model: Update test_model.py to load this model with normalization")
print("=" * 60)

