"""
Wizualizacja wytrenowanych modeli w akcji
Wyświetlanie animacji ramienia 2D i pająka 3D
"""

import gymnasium as gym
from stable_baselines3 import PPO
import os


def test_2d_model(model_path: str = "./models/reacher_2d/best_model", num_episodes: int = 3):
    """
    Test wytrenowanego modelu w środowisku 2D (Reacher).
    Wizualizacja: ruszające się ramię sięgające celu.
    """
    print("\n" + "="*70)
    print("🎬 WIZUALIZACJA MODELU 2D - REACHER (Ramię robota)")
    print("="*70)
    
    if not os.path.exists(f"{model_path}.zip"):
        print(f"❌ Model nie znaleziony: {model_path}")
        print("   Dostępne modele:")
        if os.path.exists("./models/reacher_2d"):
            files = os.listdir("./models/reacher_2d")
            for f in files:
                print(f"   - {f}")
        return
    
    env = gym.make("Reacher-v5", render_mode="human")
    model = PPO.load(model_path)
    
    print(f"\n🎮 Symulacja {num_episodes} epizodów:\n")
    
    for episode in range(num_episodes):
        observation, _ = env.reset()
        episode_reward = 0.0
        done = False
        steps = 0
        
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps += 1
            done = terminated or truncated
        
        print(f"  Epizod {episode + 1}: Nagroda: {episode_reward:.2f}, Kroki: {steps}")
    
    env.close()
    print(f"\n✓ Test 2D zakończony!\n")


def test_3d_model(model_path: str = "./models/ant_3d/best_model", num_episodes: int = 2):
    """
    Test wytrenowanego modelu w środowisku 3D (Ant).
    Wizualizacja: chodzący pająk (mrówka).
    """
    print("\n" + "="*70)
    print("🎬 WIZUALIZACJA MODELU 3D - ANT (Chodzący robot/pająk)")
    print("="*70)
    
    if not os.path.exists(f"{model_path}.zip"):
        print(f"❌ Model nie znaleziony: {model_path}")
        print("   Dostępne modele:")
        if os.path.exists("./models/ant_3d"):
            files = os.listdir("./models/ant_3d")
            for f in files:
                print(f"   - {f}")
        return
    
    env = gym.make("Ant-v5", render_mode="human")
    model = PPO.load(model_path)
    
    print(f"\n🎮 Symulacja {num_episodes} epizodów:\n")
    
    for episode in range(num_episodes):
        observation, _ = env.reset()
        episode_reward = 0.0
        done = False
        steps = 0
        
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps += 1
            done = terminated or truncated
        
        print(f"  Epizod {episode + 1}: Nagroda: {episode_reward:.2f}, Kroki: {steps}")
    
    env.close()
    print(f"\n✓ Test 3D zakończony!\n")


def test_random_baseline(env_name: str = "Reacher-v5", num_episodes: int = 3):
    """
    Porównanie: losowe akcje vs wytrenowany model.
    """
    print("\n" + "="*70)
    print(f"📊 PORÓWNANIE: Losowe akcje vs Wytrenowany model ({env_name})")
    print("="*70)
    
    # Test z losowymi akcjami
    print("\n1️⃣  Losowe akcje (baseline):")
    env = gym.make(env_name)
    random_rewards = []
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        ep_reward = 0
        done = False
        while not done:
            action = env.action_space.sample()  # Losowa akcja
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        random_rewards.append(ep_reward)
    
    env.close()
    
    avg_random = sum(random_rewards) / len(random_rewards)
    print(f"   Średnia nagroda (losowe): {avg_random:.2f}")
    
    # Test z wytrenowanym modelem
    print("\n2️⃣  Wytrenowany model:")
    
    if "Reacher" in env_name:
        model_path = "./models/reacher_2d/best_model"
    else:
        model_path = "./models/ant_3d/best_model"
    
    if not os.path.exists(f"{model_path}.zip"):
        print(f"   ❌ Model nie znaleziony")
        return
    
    env = gym.make(env_name)
    model = PPO.load(model_path)
    trained_rewards = []
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        ep_reward = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        trained_rewards.append(ep_reward)
    
    env.close()
    
    avg_trained = sum(trained_rewards) / len(trained_rewards)
    print(f"   Średnia nagroda (model): {avg_trained:.2f}")
    
    # Porównanie
    improvement = ((avg_trained - avg_random) / abs(avg_random)) * 100 if avg_random != 0 else 0
    print(f"\n📈 Poprawa: {improvement:.1f}%")
    if improvement > 0:
        print(f"   ✓ Model jest {abs(improvement):.0f}% lepszy od losowych akcji!")
    else:
        print(f"   ⚠️  Model potrzebuje więcej treningiem")
    
    print("\n" + "="*70 + "\n")


def main():
    """
    Główna funkcja - menu testowania
    """
    print("\n" + "="*70)
    print("WIZUALIZACJA WYTRENOWANYCH MODELI")
    print("="*70)
    print("\nWybierz co chcesz zobaczyć:")
    print("1. Ramię robota 2D (Reacher) w akcji")
    print("2. Pająk 3D (Ant) chodzący")
    print("3. Porównanie: losowe vs wytrenowany (Reacher)")
    print("4. Porównanie: losowe vs wytrenowany (Ant)")
    print("5. Wszystkie wizualizacje")
    
    choice = input("\nWybór (1-5): ").strip()
    
    if choice in ["1", "5"]:
        test_2d_model(num_episodes=3)
    
    if choice in ["2", "5"]:
        test_3d_model(num_episodes=2)
    
    if choice in ["3", "5"]:
        test_random_baseline(env_name="Reacher-v5", num_episodes=3)
    
    if choice in ["4", "5"]:
        test_random_baseline(env_name="Ant-v5", num_episodes=3)
    
    print("\n" + "="*70)
    print("Koniec!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
