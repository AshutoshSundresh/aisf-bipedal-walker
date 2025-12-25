# BipedalWalker RL Experiments

Experiments with PPO on BipedalWalker-v3 using Stable-Baselines3.

## Setup

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
```

## Experiments

| Exp | Description | Training Script | Model Location |
|-----|------------|----------------|----------------|
| 1 | Baseline (500k/1M) | `src/training/train_baseline.py` | `models/baseline_ppo_*.zip` |
| 2 | High Entropy (ent_coef=0.01) | `src/training/train_baseline.py` | `models/baseline_ppo_1m_entropy.zip` |
| 3 | Reward Shaping (penalize scraping) | `src/training/train_exp3_reward_shaping.py` | `models/exp3_reward_shaping/` |
| 4 | Higher Gamma (γ=0.999) | `src/training/train_exp4_gamma.py` | `models/exp4_gamma/` |
| 5 | Alternating Gait Reward | `src/training/train_exp5_alternating_gait.py` | `models/exp5_alternating_gait/` |
| 6 | Velocity Bonus | `src/training/train_exp6_velocity_bonus.py` | `models/exp6_velocity_bonus/` |
| 7 | Observation Normalization | `src/training/train_exp7_obs_norm.py` | `models/exp7_obs_norm/` |
| 8 | GAE Lambda (0.99) | `src/training/train_exp8_gae_lambda.py` | `models/exp8_gae_lambda/` |
| 9 | Clip Range (0.1) | `src/training/train_exp9_clip_range.py` | `models/exp9_clip_range/` |

## Training

```bash
python src/training/train_[experiment_name].py
```

All experiments train for 1M timesteps and save to `models/`.

## Testing

**Most models:**
```bash
# Edit model_path in scripts/test_model.py, then:
python scripts/test_model.py
```

**Observation Normalization:**
```bash
python scripts/test_exp7_obs_norm.py
```

**Clip Range (with stats):**
```bash
python scripts/test_exp9_clip_range.py
```

## Results

| Model | Test Reward | Notes |
|-------|-------------|-------|
| Observation Normalization | 312-314 | Best performance, slower training |
| Baseline 1M | 300.19 | Solid baseline |
| Velocity Bonus | 290-293 | Good balance |
| Alternating Gait | -24 | Poor generalization |
| GAE Lambda | -34 to 263 | High variance |
| Clip Range | -30 avg | Unreliable |

## Files

- **Training scripts**: `src/training/train_*.py`
- **Wrappers**: `src/wrappers/reward_wrapper.py` (LegLiftRewardWrapper, AlternatingGaitWrapper, VelocityBonusWrapper)
- **Test scripts**: `scripts/test_*.py`
- **Models**: `models/` (ZIP files)
- **Logs**: `logs/` (TensorBoard)
- **GIFs**: `results/` (performance visualizations)

## View Logs

```bash
tensorboard --logdir=./logs/
```
