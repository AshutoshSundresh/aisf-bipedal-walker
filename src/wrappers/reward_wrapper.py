import gymnasium as gym
import numpy as np

class LegLiftRewardWrapper(gym.Wrapper):
    def __init__(self, env, scraping_penalty=0.1, scraping_threshold=10):
        super().__init__(env)
        self.scraping_penalty = scraping_penalty
        self.scraping_threshold = scraping_threshold  # How many consecutive steps = scraping
        
        # Track continuous contact duration for each leg
        self.leg1_contact_duration = 0
        self.leg2_contact_duration = 0
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Get leg contact sensors (binary: 0 = not touching, 1 = touching)
        leg1_contact = obs[8]   # First leg
        leg2_contact = obs[13]  # Second leg
        
        # Track how long each leg has been continuously touching ground
        if leg1_contact > 0.5:  # Touching
            self.leg1_contact_duration += 1
        else:
            self.leg1_contact_duration = 0
            
        if leg2_contact > 0.5:  # Touching
            self.leg2_contact_duration += 1
        else:
            self.leg2_contact_duration = 0
        
        # Only penalize if SCRAPING (continuous contact beyond threshold)
        penalty = 0
        if self.leg1_contact_duration > self.scraping_threshold:
            penalty += self.scraping_penalty
        if self.leg2_contact_duration > self.scraping_threshold:
            penalty += self.scraping_penalty
        
        shaped_reward = reward - penalty
        
        return obs, shaped_reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        # Reset contact duration trackers
        self.leg1_contact_duration = 0
        self.leg2_contact_duration = 0
        return self.env.reset(**kwargs)


class AlternatingGaitWrapper(gym.Wrapper):
    def __init__(self, env, alternating_bonus=0.5):
        super().__init__(env)
        self.alternating_bonus = alternating_bonus
        self.prev_leg1_contact = 0
        self.prev_leg2_contact = 0
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Get current leg contacts
        leg1_contact = obs[8]   # First leg ground contact
        leg2_contact = obs[13]  # Second leg ground contact
        
        # Reward if legs are alternating (one on ground, one in air)
        # This encourages proper bipedal gait
        if (leg1_contact > 0.5 and leg2_contact < 0.5) or \
           (leg1_contact < 0.5 and leg2_contact > 0.5):
            shaped_reward = reward + self.alternating_bonus
        else:
            shaped_reward = reward  # No bonus if both or neither touching
            
        return obs, shaped_reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        self.prev_leg1_contact = 0
        self.prev_leg2_contact = 0
        return self.env.reset(**kwargs)


class VelocityBonusWrapper(gym.Wrapper):
    def __init__(self, env, velocity_bonus=1.0):
        super().__init__(env)
        self.velocity_bonus = velocity_bonus
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # obs[2] is horizontal velocity (vel_x)
        # Bonus for moving forward fast
        forward_velocity = max(0, obs[2])  # Only reward forward, not backward
        shaped_reward = reward + (self.velocity_bonus * forward_velocity)
        
        return obs, shaped_reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)