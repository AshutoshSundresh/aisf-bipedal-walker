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
os.makedirs("models/exp8_gae_lambda", exist_ok=True)
os.makedirs("logs/exp8_gae_lambda", exist_ok=True)

print("=" * 60)
print("Experiment 8: Modified GAE Lambda (gae_lambda=0.99)")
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

# Create PPO model with modified GAE lambda
print("Initializing PPO model with modified GAE lambda (gae_lambda=0.99)...")
print("Note: Default gae_lambda is 0.95. Higher value (0.99) reduces bias in advantage estimation.")
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    tensorboard_log="./logs/exp8_gae_lambda/",
    device="cpu",
    gae_lambda=0.99  # THE ONLY CHANGE - higher than default 0.95
)
print("Model initialized successfully!")
print()

# Start training timer
start_time = time.time()
print("Starting training with modified GAE lambda...")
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
model.save("models/exp8_gae_lambda/ppo_1m")
print("Model saved to: models/exp8_gae_lambda/ppo_1m")
print()

# Display model info
print("=" * 60)
print("Model Information")
print("=" * 60)
print(f"Policy: {model.policy}")
print(f"Learning rate: {model.learning_rate}")
print(f"Batch size: {model.batch_size}")
print(f"GAE Lambda: {model.gae_lambda}")
print(f"Number of environments: {env.num_envs}")
print()

print("=" * 60)
print("Next steps:")
print("  - View training logs: tensorboard --logdir=./logs/exp8_gae_lambda/")
print("  - Load model: model = PPO.load('models/exp8_gae_lambda/ppo_1m')")
print("  - Test model: Update test_model.py to load this model")
print("=" * 60)

