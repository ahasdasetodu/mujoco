"""
MuJoCo + Gymnasium Simulation
Interactive control in 2D and 3D environments
"""

import gymnasium as gym
import numpy as np
import pygame
from pygame.locals import QUIT, KEYDOWN, KEYUP
import mujoco


def run_2d_control(env_name: str = "Reacher-v5", num_episodes: int = 1, render: bool = True):
    """
    Run control in a 2D MuJoCo environment (Reacher-v5).
    
    The Reacher environment: 2-joint arm reaching a target in 2D space.
    Action space: 2 continuous values (joint torques)
    Observation space: 10 values (joint angles/velocities, target position, etc.)
    """
    print("\n" + "="*60)
    print(f"2D ENVIRONMENT: {env_name}")
    print("="*60)
    
    # Create environment
    render_mode = "human" if render else None
    env = gym.make(env_name, render_mode=render_mode)
    
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    for episode in range(num_episodes):
        observation, info = env.reset()
        print(f"\nEpisode {episode + 1}")
        print(f"Initial observation shape: {observation.shape}")
        
        episode_reward = 0
        steps = 0
        done = False
        
        while not done:
            # Sample random action
            action = env.action_space.sample()
            
            # Step environment
            observation, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            done = terminated or truncated
        
        print(f"Episode completed - Total reward: {episode_reward:.2f}, Steps: {steps}")
    
    env.close()
    print(f"2D environment closed.\n")


def run_3d_control(env_name: str = "Ant-v5", num_episodes: int = 1, render: bool = True):
    """
    Run control in a 3D MuJoCo environment (Ant-v5).
    
    The Ant environment: 4-legged ant running in 3D space.
    Action space: 8 continuous values (leg joint torques)
    Observation space: 105+ values (joint positions/velocities, accelerations, forces, etc.)
    """
    print("\n" + "="*60)
    print(f"3D ENVIRONMENT: {env_name}")
    print("="*60)
    
    # Create environment
    render_mode = "human" if render else None
    env = gym.make(env_name, render_mode=render_mode)
    
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    for episode in range(num_episodes):
        observation, info = env.reset()
        print(f"\nEpisode {episode + 1}")
        print(f"Initial observation shape: {observation.shape}")
        
        episode_reward = 0
        steps = 0
        done = False
        
        while not done:
            # Sample random action
            action = env.action_space.sample()
            
            # Step environment
            observation, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            done = terminated or truncated
        
        print(f"Episode completed - Total reward: {episode_reward:.2f}, Steps: {steps}")
    
    env.close()
    print(f"3D environment closed.\n")




def main():
    """
    Main function: Run control demonstrations
    """
    print("\n" + "="*60)
    print("MuJoCo + Gymnasium Control Simulation")
    print("="*60)
    print("\nChoose mode:")
    print("1. 2D environment (automated)")
    print("2. 3D environment (automated)")
    print("3. All")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice in ["1", "3"]:
        run_2d_control(env_name="Reacher-v5", num_episodes=1, render=True)
    
    if choice in ["2", "3"]:
        run_3d_control(env_name="Ant-v5", num_episodes=1, render=True)
    
    print("\n" + "="*60)
    print("Done!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
