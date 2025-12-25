from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import sys
import os
import time
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Create directories
os.makedirs("models/exp9_clip_range", exist_ok=True)
os.makedirs("logs/exp9_clip_range", exist_ok=True)

print("=" * 60)
print("Experiment 9: Modified Clip Range (clip_range=0.1)")
print("=" * 60)
print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Create vectorized environment (no normalization - testing clip_range alone)
print("Creating vectorized environment...")
env = make_vec_env("BipedalWalker-v3", n_envs=4)
print(f"Environment created: {env.num_envs} parallel environments")
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")
print()

# Create PPO model with modified clip range
print("Initializing PPO model with modified clip_range (clip_range=0.1)...")
print("Note: Default clip_range is 0.2. Using 0.1 for more conservative policy updates.")
print("This limits policy changes to max ±10% per update instead of ±20%")
print("Expected: More stable, gradual learning but potentially slower convergence")
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    tensorboard_log="./logs/exp9_clip_range/",
    device="cpu",
    clip_range=0.1  # CHANGE: 0.2 (default) → 0.1 (more conservative updates)
)
print("Model initialized successfully!")
print()

# Start training timer
start_time = time.time()
print("Starting training with clip_range=0.1...")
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
model.save("models/exp9_clip_range/ppo_1m")
print("Model saved to: models/exp9_clip_range/ppo_1m")
print()

# Display model info
print("=" * 60)
print("Model Information")
print("=" * 60)
print(f"Policy: {model.policy}")
print(f"Learning rate: {model.learning_rate}")
print(f"Batch size: {model.batch_size}")
print(f"Clip range: {model.clip_range}")
print(f"Number of environments: {env.num_envs}")
print()

print("=" * 60)
print("Next steps:")
print("  - View training logs: tensorboard --logdir=./logs/exp9_clip_range/")
print("  - Load model: model = PPO.load('models/exp9_clip_range/ppo_1m')")
print("  - Test model: python scripts/test_exp9_clip_range.py")
print("=" * 60)

