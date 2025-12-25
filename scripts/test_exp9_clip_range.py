import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import imageio
import os

# Create results directory if it doesn't exist
os.makedirs("results", exist_ok=True)

# Check if model exists
model_path = "models/exp9_clip_range/ppo_1m"
if not os.path.exists(f"{model_path}.zip"):
    print(f"Error: Model not found at {model_path}.zip")
    print("Please train the model first by running: python src/training/train_exp9_clip_range.py")
    exit(1)

def make_env():
    return gym.make("BipedalWalker-v3", render_mode="rgb_array")

env = DummyVecEnv([make_env])
model = PPO.load(model_path)

print("=" * 60)
print("Testing Experiment 9: clip_range=0.1")
print("=" * 60)
print("Running 3 evaluation episodes...\n")

rewards = []
steps_list = []

for run in range(1, 4):
    print(f"\n{'='*60}")
    print(f"Starting Run {run}/3")
    print(f"{'='*60}")
    obs = env.reset()
    frames = []
    total_reward = 0
    steps = 0
    terminated = False
    truncated = False
    
    print(f"Episode started...")
    for step in range(2000):
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards_step, dones, infos = env.step(action)
        
        frame = env.envs[0].render()
        if frame is not None:
            frames.append(frame)
        
        total_reward += rewards_step[0]
        steps += 1
        
        # Check termination reason
        if dones[0]:
            if 'TimeLimit.truncated' in str(infos[0]) or infos[0].get('TimeLimit.truncated', False):
                truncated = True
            else:
                terminated = True
            break
        
        # Print progress every 100 steps
        if steps % 100 == 0:
            print(f"  Step {steps}: Reward so far = {total_reward:.2f}")
    
    # Determine termination reason
    if terminated:
        termination_reason = "Terminated (agent fell/failed)"
    elif truncated:
        termination_reason = "Truncated (time limit reached)"
    else:
        termination_reason = "Max steps reached"
    
    rewards.append(total_reward)
    steps_list.append(steps)
    print(f"\nRun {run} Complete:")
    print(f"  Total Reward: {total_reward:.2f}")
    print(f"  Total Steps: {steps}")
    print(f"  Termination: {termination_reason}")
    print(f"  Average Reward per Step: {total_reward/steps:.4f}")
    
    if run == 1:
        print(f"\nSaving GIF with {len(frames)} frames...")
        imageio.mimsave("results/clip_range_walker.gif", frames, fps=30)
        print(f"GIF saved to: results/clip_range_walker.gif")

env.close()

print(f"\n{'='*60}")
print("Summary Statistics")
print("=" * 60)
avg_reward = sum(rewards) / len(rewards)
print(f"Average reward: {avg_reward:.2f}")
print(f"Best reward: {max(rewards):.2f} (Run {rewards.index(max(rewards)) + 1})")
print(f"Worst reward: {min(rewards):.2f} (Run {rewards.index(min(rewards)) + 1})")
print(f"Reward range: {max(rewards) - min(rewards):.2f}")
print(f"Reward std dev: {(sum((r - avg_reward)**2 for r in rewards) / len(rewards))**0.5:.2f}")
print(f"\nAverage steps: {sum(steps_list) / len(steps_list):.0f}")
print(f"Best steps: {max(steps_list)} (Run {steps_list.index(max(steps_list)) + 1})")
print(f"Worst steps: {min(steps_list)} (Run {steps_list.index(min(steps_list)) + 1})")
print("=" * 60)
print("\nTest complete!")

