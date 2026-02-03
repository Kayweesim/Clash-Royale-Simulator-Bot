#!/usr/bin/env python3
"""
Example: Training a PPO agent on ClashRoyaleGymEnv using Stable-Baselines3

This demonstrates how to train a reinforcement learning agent to play Clash Royale.
"""

import sys
import os
import glob
sys.path.append('src')

from src.clasher.gym_env import ClashRoyaleGymEnv
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
import multiprocessing as mp
from stable_baselines3.common.monitor import Monitor


def get_next_model_number(save_dir: str, prefix: str) -> int:
    """Get the next available model number"""
    pattern = os.path.join(save_dir, f"{prefix}*.zip")
    existing = glob.glob(pattern)
    if not existing:
        return 1
    
    numbers = []
    for path in existing:
        basename = os.path.basename(path)
        # Extract number from filenames like "model1.zip" or "interrupted1.zip"
        try:
            num_str = basename[len(prefix):-4]  # Remove prefix and .zip
            numbers.append(int(num_str))
        except ValueError:
            continue
    
    return max(numbers) + 1 if numbers else 1


def make_env(rank: int, seed: int = 0):
    """
    Create a single ClashRoyaleGymEnv instance.
    
    Args:
        rank: Process rank (for multi-processing)
        seed: Random seed
    """
    def _init():
        env = ClashRoyaleGymEnv(
            speed_factor=10.0,  # 10x speed for faster training
            max_steps=2200,     # Allow full 6 minutes (360s / 0.33s per tick / 10 ticks per action = ~109 actions = 1090, but buffer for safety)
            fixed_deck=[
                #Hog 2.6 Deck
                "Cannon", "Fireball", "HogRider", "IceGolem",
                  "IceSpirit", "Musketeer", "Skeletons", "Log"
            ]
        )
        env = Monitor(env)  # Wrap with Monitor for logging
        env.reset(seed=seed + rank)
        return env
    return _init


def train_ppo_agent(
    total_timesteps: int = 100_000,
    n_envs: int = 4,
    save_dir: str = "./models/clash_ppo",
    log_dir: str = "./logs/clash_ppo",
    resume_path: str = None
):
    """
    Train a PPO agent on Clash Royale environment.
    
    Args:
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        save_dir: Directory to save model checkpoints
        log_dir: Directory for TensorBoard logs
        resume_path: Path to existing model to resume training (optional)
    """
    print("=" * 70)
    print("TRAINING CLASH ROYALE RL AGENT WITH PPO")
    print("=" * 70)
    
    # Create directories
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Check if resuming from existing model
    is_resuming = resume_path is not None
    
    print(f"\n📁 Setup:")
    print(f"  - Model directory: {save_dir}")
    print(f"  - Log directory: {log_dir}")
    print(f"  - Parallel environments: {n_envs}")
    print(f"  - Total timesteps: {total_timesteps:,}")
    if is_resuming:
        print(f"  - Resuming from: {resume_path}")
    
    # Create vectorized environment for parallel training
    print(f"\n🎮 Creating {n_envs} parallel environments...")
    
    # Always use SubprocVecEnv for true parallelism
    # With proper multiprocessing setup (freeze_support), this works on Windows too
    env = SubprocVecEnv(
        [make_env(i) for i in range(n_envs)],
        start_method='spawn' if sys.platform == 'win32' else 'fork'  # Use 'spawn' on Windows
    )
    
    # Create evaluation environment
    print("📊 Creating evaluation environment...")
    eval_env = ClashRoyaleGymEnv(
        speed_factor=10.0,
        max_steps=2200,
        fixed_deck=[
            #Hog 2.6 Deck
            "Cannon", "Fireball", "HogRider", "IceGolem",
                "IceSpirit", "Musketeer", "Skeletons", "Log"
        ]
    )
    
    # Setup callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=log_dir,
        eval_freq=10_000,  # Evaluate every 10k steps
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=20_000,  # Save every 20k steps
        save_path=save_dir,
        name_prefix="rl_model",  # Changed to match expected naming
        verbose=1
    )
    
    # Create or load PPO model
    if is_resuming:
        print(f"🔄 Loading existing model from {resume_path}...")
        # Load the model first without setting env
        model = PPO.load(resume_path)
        # Then set the environment explicitly
        model.set_env(env)
        # Update tensorboard log path
        model.tensorboard_log = log_dir
        # Ensure verbose is enabled for rollout stats
        model.verbose = 1
        # Reset num_timesteps if you want to count from 0, or leave it to continue counting
        print(f"✓ Model loaded successfully")
        print(f"  - Current timesteps: {model.num_timesteps:,}")
        print(f"  - Will train for {total_timesteps:,} more steps")
    else:
        print("🤖 Creating new PPO model...")
        model = PPO(
            "CnnPolicy",  # CNN policy for image observations
            env,
            learning_rate=1e-4,  # Reduced from 3e-4 to lower KL divergence
            #n_steps represent the number of steps to run for each env, per update
            #so when i see one rollout, that is n_envs * n_steps samples
            n_steps=4096,  # Increased from 2048 to collect more data per update
            batch_size=128,  # Increased from 64 for more stable updates
            n_epochs=4,  # Reduced from 10 to prevent over-fitting on single rollout
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=None,  # No clipping on value function
            ent_coef=0.01,  # Encourage exploration
            vf_coef=0.5,  # Value function coefficient
            max_grad_norm=0.5,  # Gradient clipping for stability
            verbose=1,
            tensorboard_log=log_dir,
            policy_kwargs=dict(
                normalize_images=False  # Images are already normalized (0-1)
            )
        )
    
    print("\n🚀 Starting training...")
    print("  - Monitor progress with TensorBoard:")
    print(f"    tensorboard --logdir {log_dir}")
    print()
    
    try:
        # Train the model
        # Note: total_timesteps is added to the existing num_timesteps when resuming
        model.learn(
            total_timesteps=total_timesteps,
            callback=[eval_callback, checkpoint_callback],
            reset_num_timesteps=False  # Don't reset counter when resuming
        )
        
        # Save final model with incremental numbering
        model_num = get_next_model_number(save_dir, "model")
        final_model_path = os.path.join(save_dir, f"model{model_num}")
        model.save(final_model_path)
        print(f"\n✅ Training complete! Model saved to {final_model_path}.zip")
        
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        interrupted_num = get_next_model_number(save_dir, "interrupted")
        interrupted_model_path = os.path.join(save_dir, f"interrupted{interrupted_num}")
        model.save(interrupted_model_path)
        print(f"Model saved to {interrupted_model_path}.zip")
    
    finally:
        env.close()
        eval_env.close()


def test_trained_agent(model_path: str, n_episodes: int = 5):
    """
    Test a trained agent.
    
    Args:
        model_path: Path to saved model
        n_episodes: Number of test episodes
    """
    print("=" * 70)
    print("TESTING TRAINED AGENT")
    print("=" * 70)
    
    print(f"\n📂 Loading model from: {model_path}")
    model = PPO.load(model_path)
    
    print(f"🎮 Creating test environment...")
    env = ClashRoyaleGymEnv(
        speed_factor=5.0,  # Slower for observation
        max_steps=2200,
        fixed_deck=[
            "Cannon", "Fireball", "HogRider", "IceGolem",
                "IceSpirit", "Musketeer", "Skeletons", "Log"
        ]
    )
    
    print(f"\n🎯 Running {n_episodes} test episodes...")
    
    wins = 0
    losses = 0
    draws = 0
    total_rewards = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0
        
        while True:
            # Get action from trained model
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        # Record result
        total_rewards.append(episode_reward)
        
        if info['winner'] == 0:
            wins += 1
            result = "WIN"
        elif info['winner'] == 1:
            losses += 1
            result = "LOSS"
        else:
            draws += 1
            result = "DRAW"
        
        print(f"  Episode {episode + 1}: {result} | "
              f"Crowns: {info['player_0_crowns']}-{info['player_1_crowns']} | "
              f"Reward: {episode_reward:.1f} | "
              f"Steps: {steps}")
    
    print(f"\n📊 Results Summary:")
    print(f"  - Wins: {wins}/{n_episodes} ({wins/n_episodes*100:.1f}%)")
    print(f"  - Losses: {losses}/{n_episodes} ({losses/n_episodes*100:.1f}%)")
    print(f"  - Draws: {draws}/{n_episodes} ({draws/n_episodes*100:.1f}%)")
    print(f"  - Avg Reward: {sum(total_rewards)/len(total_rewards):.1f}")
    
    env.close()


if __name__ == "__main__":
    # CRITICAL: Required for Windows multiprocessing with SubprocVecEnv
    # This MUST be called before creating any multiprocessing environments
    if sys.platform == 'win32':
        mp.freeze_support()
        # Set spawn as start method for Windows (safer than fork)
        mp.set_start_method('spawn', force=True)
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Train or test a Clash Royale RL agent")
    parser.add_argument("--mode", choices=["train", "test"], default="train", #test or training mode
                        help="Mode: train a new agent or test existing one")
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Total training timesteps (default: 100,000)")
    parser.add_argument("--n-envs", type=int, default=4,
                        help="Number of parallel environments (default: 4)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to existing model to resume training (e.g., ./models/clash_ppo/final_model.zip)")
    parser.add_argument("--model-path", type=str, default="./models/clash_ppo/final_model.zip",
                        help="Path to model for testing")
    parser.add_argument("--n-episodes", type=int, default=5,
                        help="Number of test episodes (default: 5)")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_ppo_agent(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            resume_path=args.resume
        )
    else:
        test_trained_agent(
            model_path=args.model_path,
            n_episodes=args.n_episodes
        )
