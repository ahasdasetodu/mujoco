"""
MuJoCo + Gymnasium RL Training
Punkt 2 (4pkt): Trenowanie modelu w 2D - Reacher (ramię robota)
Punkt 3 (5pkt): Trenowanie modelu w 3D - Ant (chodzący robot)
"""

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
import os
from datetime import datetime
import warnings

# Wyłączyć CUDA warnings
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Wymuszenie użycia CPU


def train_2d_model(env_name: str = "Reacher-v5", total_timesteps: int = 100000):
    """
    PUNKT 2 (4pkt): Trenowanie PPO w środowisku 2D - Reacher.
    
    Reacher: 2-joint arm that learns to reach target positions.
    - Action space: 2 continuous values (joint torques)
    - Observation: joint angles, velocities, target position
    - Goal: Reach target with minimal distance error
    """
    print("\n" + "="*70)
    print(f"PUNKT 2 (4pkt): TRENOWANIE MODELU W ŚRODOWISKU 2D")
    print(f"Środowisko: {env_name} (Ramię robota)")
    print("="*70)
    
    # Tworzymy wektoryzowane środowisko (4 równoległe instancje)
    print(f"\nTworzenie {4} równoległych instancji środowiska...")
    env = make_vec_env(env_name, n_envs=4)
    
    # Środowisko do ewaluacji
    eval_env = gym.make(env_name)
    
    # Katalog dla logów i modeli
    log_dir = "./models/reacher_2d"
    os.makedirs(log_dir, exist_ok=True)
    
    # Callback do ewaluacji podczas treningiem
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=log_dir,
        log_path=log_dir,
        eval_freq=10000,
        deterministic=True,
        render=False,
        n_eval_episodes=5
    )
    
    print(f"\n📊 Konfiguracja treningiem:")
    print(f"  - Całkowite timestepy: {total_timesteps}")
    print(f"  - Równoległa liczba env: 4")
    print(f"  - Ewaluacja co: 10000 timestepów")
    print(f"  - Algorytm: PPO (Proximal Policy Optimization)")
    
    # Tworzenie i trenowanie modelu PPO
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=2048,
        batch_size=64,
        learning_rate=3e-4,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        device="cuda",
        tensorboard_log=log_dir
    )
    
    print(f"\n🚀 Rozpoczęcie treningiem...\n")
    start_time = datetime.now()
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True
    )
    
    elapsed = datetime.now() - start_time
    print(f"\n✓ Trening zakończony w {elapsed}")
    
    # Zapis modelu
    model_path = os.path.join(log_dir, "ppo_reacher_final")
    model.save(model_path)
    print(f"✓ Model zapisany: {model_path}")
    
    # Test wytrenowanego modelu
    print(f"\n🧪 Test wytrenowanego modelu (10 epizodów)...")
    test_rewards = []
    
    for episode in range(10):
        obs, _ = eval_env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        test_rewards.append(episode_reward)
        print(f"  Epizod {episode+1}: nagroda = {episode_reward:.2f}")
    
    avg_reward = np.mean(test_rewards)
    print(f"\n📈 Średnia nagroda: {avg_reward:.2f}")
    print(f"📈 Min: {np.min(test_rewards):.2f}, Max: {np.max(test_rewards):.2f}")
    
    eval_env.close()
    env.close()
    
    return model_path


def train_3d_model(env_name: str = "Ant-v5", total_timesteps: int = 300000):
    """
    PUNKT 3 (5pkt): Trenowanie PPO w środowisku 3D - Ant.
    
    Ant: 4-legged robot that learns to walk/run forward.
    - Action space: 8 continuous values (leg joint torques)
    - Observation: 105+ values (joint pos/vel, accelerations, contact forces)
    - Goal: Maximize forward velocity and minimize energy
    """
    print("\n" + "="*70)
    print(f"PUNKT 3 (5pkt): TRENOWANIE MODELU W ŚRODOWISKU 3D")
    print(f"Środowisko: {env_name} (Chodzący robot - mrówka)")
    print("="*70)
    
    # Tworzymy wektoryzowane środowisko
    print(f"\nTworzenie {4} równoległych instancji środowiska...")
    env = make_vec_env(env_name, n_envs=4)
    
    # Środowisko do ewaluacji
    eval_env = gym.make(env_name)
    
    # Katalog dla logów i modeli
    log_dir = "./models/ant_3d"
    os.makedirs(log_dir, exist_ok=True)
    
    # Callback do ewaluacji
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=log_dir,
        log_path=log_dir,
        eval_freq=50000,
        deterministic=True,
        render=False,
        n_eval_episodes=5
    )
    
    print(f"\n📊 Konfiguracja treningiem:")
    print(f"  - Całkowite timestepy: {total_timesteps}")
    print(f"  - Równoległa liczba env: 4")
    print(f"  - Ewaluacja co: 50000 timestepów")
    print(f"  - Algorytm: PPO (Proximal Policy Optimization)")
    
    # Tworzenie i trenowanie modelu PPO
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=2048,
        batch_size=64,
        learning_rate=3e-4,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        device="cuda",
        tensorboard_log=log_dir
    )
    
    print(f"\n🚀 Rozpoczęcie treningiem (to może chwilę potrwać...)...\n")
    start_time = datetime.now()
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True
    )
    
    elapsed = datetime.now() - start_time
    print(f"\n✓ Trening zakończony w {elapsed}")
    
    # Zapis modelu
    model_path = os.path.join(log_dir, "ppo_ant_final")
    model.save(model_path)
    print(f"✓ Model zapisany: {model_path}")
    
    # Test wytrenowanego modelu
    print(f"\n🧪 Test wytrenowanego modelu (10 epizodów)...")
    test_rewards = []
    
    for episode in range(10):
        obs, _ = eval_env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        test_rewards.append(episode_reward)
        print(f"  Epizod {episode+1}: nagroda = {episode_reward:.2f}")
    
    avg_reward = np.mean(test_rewards)
    print(f"\n📈 Średnia nagroda: {avg_reward:.2f}")
    print(f"📈 Min: {np.min(test_rewards):.2f}, Max: {np.max(test_rewards):.2f}")
    
    eval_env.close()
    env.close()
    
    return model_path


def main():
    """
    Główna funkcja: Trening modeli RL
    """
    print("\n" + "="*70)
    print("MuJoCo + Gymnasium - TRENING MODELI RL")
    print("="*70)
    print("\nWybierz trening:")
    print("1. 2D - Reacher (ramię robota) - 100k timestepów (~5 min)")
    print("2. 3D - Ant (chodzący robot) - 300k timestepów (~15 min)")
    print("3. Oba treningi")
    
    choice = input("\nWybór (1-3): ").strip()
    
    models = {}
    
    if choice in ["1", "3"]:
        print("\n" + "-"*70)
        model_2d = train_2d_model(total_timesteps=100000)
        models["2D"] = model_2d
    
    if choice in ["2", "3"]:
        print("\n" + "-"*70)
        model_3d = train_3d_model(total_timesteps=300000)
        models["3D"] = model_3d
    
    print("\n" + "="*70)
    print("PODSUMOWANIE TRENINGÓW")
    print("="*70)
    for dim, path in models.items():
        print(f"✓ {dim} model: {path}")
    
    print("\n💡 Aby obejrzeć treningu na Tensorboard:")
    print("   tensorboard --logdir ./models")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
