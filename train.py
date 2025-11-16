import warnings
import time
import gymnasium as gym
from gymnasium.envs.registration import register
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
import torch.nn as nn

import wandb
from wandb.integration.sb3 import WandbCallback

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3 import A2C, DDPG, DQN, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback

warnings.filterwarnings("ignore")
register(
    id='2048-v0',
    entry_point='envs:My2048Env'
)

class LearningRateDecayCallback(BaseCallback):
    """
    Custom callback for learning rate decay
    """
    def __init__(self, initial_lr=1e-4, final_lr=1e-5, decay_steps=2000000, verbose=0):
        super().__init__(verbose)
        self.initial_lr = initial_lr
        self.final_lr = final_lr
        self.decay_steps = decay_steps
        
    def _on_step(self) -> bool:
        # Linear decay
        progress = min(self.num_timesteps / self.decay_steps, 1.0)
        new_lr = self.initial_lr - (self.initial_lr - self.final_lr) * progress
        
        # Update learning rate
        for param_group in self.model.policy.optimizer.param_groups:
            param_group['lr'] = new_lr
            
        # Log to wandb
        if self.num_timesteps % 1000 == 0:
            self.last_logged_step = self.num_timesteps
            
            # wandb.log({
            #     "learning_rate_actual": new_lr,
            #     "lr_decay_progress": progress,
            #     "timesteps": self.num_timesteps
            # })
            # if self.verbose > 0:
                # print(f"  [LR Update] Step: {self.num_timesteps}, LR: {new_lr:.6f}, Progress: {progress:.2%}")
            
        return True

class Custom2048CNN(BaseFeaturesExtractor):
    """
    Custom CNN feature extractor for 2048 game.
    Input: (16, 4, 4) - 16 channels representing different tile values
    """
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        
        n_input_channels = observation_space.shape[0]  # 16
        
        # CNN layers designed for small 4x4 board
        self.cnn = nn.Sequential(
            # First conv layer: 16 -> 64 channels
            nn.Conv2d(n_input_channels, 64, kernel_size=2, stride=1, padding=0),
            nn.ReLU(),
            # Output: (64, 3, 3)
            
            # Second conv layer: 64 -> 128 channels
            nn.Conv2d(64, 128, kernel_size=2, stride=1, padding=0),
            nn.ReLU(),
            # Output: (128, 2, 2)
            
            # Third conv layer: 128 -> 128 channels
            nn.Conv2d(128, 128, kernel_size=2, stride=1, padding=0),
            nn.ReLU(),
            # Output: (128, 1, 1)
            
            nn.Flatten(),
        )
        
        # Compute shape by doing one forward pass
        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.cnn(sample).shape[1]
        
        # Linear layers
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )
    
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))

# Set hyper params (configurations) for training
my_config = {
    "run_id": "11032230",
    "algorithm": DQN,
    # "policy_network": "MlpPolicy",
    "policy_network": "CnnPolicy",
    "save_path": "models/11032230",
    "num_train_envs": 16,
    # "epoch_num": 5,
    "epoch_num": 10000,
    "timesteps_per_epoch": 20000,
    "eval_episode_num": 5,
    "hidden_size": 512,

    # DQN specific hyperparameters
    "learning_rate": 1e-4,
    "final_learning_rate": 1e-5, 
    "lr_decay": True,
    "buffer_size": 500000,  
    "learning_starts": 50000,  
    "batch_size": 128,  
    "gamma": 0.99,
    "train_freq": 200,
    "gradient_steps": 4,
    "target_update_interval": 5000,
    "exploration_fraction": 0.5,  
    "exploration_initial_eps": 1.0,
    "exploration_final_eps": 0.1,  
    "features_dim": 512,
    "net_arch": [512, 512, 256],
}

def make_env():
    env = gym.make('2048-v0')
    return env

def eval(env, model, eval_episode_num):
    """Evaluate the model and return avg_score and avg_highest"""
    avg_score = 0
    avg_highest = 0
    highest_tile = 0

    for seed in range(eval_episode_num):
        done = False
        # Set seed using old Gym API
        env.seed(seed)
        obs = env.reset()

        # Interact with env using old Gym API
        step_count = 0
        while not done:
            action, _state = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            step_count += 1

            if isinstance(done, tuple):
                done = done[0]
            
        if isinstance(info, list):
            episode_info = info[0]
        else:
            episode_info = info
        
        episode_highest = episode_info['highest']
        episode_score = episode_info['score']

        avg_highest += episode_highest
        avg_score += episode_score

        if episode_highest > highest_tile:
            highest_tile = episode_highest

    avg_highest /= eval_episode_num
    avg_score /= eval_episode_num
        
    return avg_score, avg_highest, highest_tile

def train(eval_env, model, config):
    """Train agent using SB3 algorithm and my_config"""
    current_best_score = 0
    current_best_highest = 0
    overall_best_tile = 0

    start_time = time.time()

    if config.get("lr_decay", False):
        lr_callback = LearningRateDecayCallback(
            initial_lr=config["learning_rate"],
            final_lr=config["final_learning_rate"],
            decay_steps=config["epoch_num"] * config["timesteps_per_epoch"]
        )

    for epoch in range(config["epoch_num"]):
        epoch_start_time = time.time()

        # callbacks = [
        #     WandbCallback(
        #         gradient_save_freq=100,
        #         verbose=2,
        #     )
        # ]
        
        # # Add LR decay callback if enabled
        # if config.get("lr_decay", False):
        #     callbacks.append(lr_callback)

        # Uncomment to enable wandb logging
        model.learn(
            total_timesteps=config["timesteps_per_epoch"],
            reset_num_timesteps=False,
            # callback=callbacks,
        )

        epoch_duration = time.time() - epoch_start_time
        total_duration = time.time() - start_time

        ### Evaluation
        if (epoch + 1) % 20 == 0:
            eval_start = time.time()
            avg_score, avg_highest, best_tile = eval(eval_env, model, config["eval_episode_num"])
            eval_duration = time.time() - eval_start

            if best_tile > overall_best_tile:
                overall_best_tile = best_tile

            # current_lr = model.policy.optimizer.param_groups[0]['lr']
            # print(f"Current Learning Rate: {current_lr:.6f}")

            # Print training progress and speed
            # print(f"\n{'='*60}")
            # print(f"Epoch {epoch + 1}/{config['epoch_num']} completed")
            # print(f"{'='*60}")
            # print(f"Training Speed:")
            # print(f"   - Epoch time: {epoch_duration:.1f}s")
            # print(f"   - Eval time: {eval_duration:.1f}s")
            # print(f"   - Total time: {total_duration/60:.1f} min")
            # print(f"Performance:")
            # print(f"   - Avg Score: {avg_score:.1f}")
            # print(f"   - Avg Highest Tile: {avg_highest:.1f}")
            # print(f"   - Best Tile This Eval: {best_tile}")
            # print(f"Overall Best Tile: {overall_best_tile}")

        # wandb.log({
        #     # "avg_highest": avg_highest,
        #     # "avg_score": avg_score,
        #     "best_tile_this_eval": 2048,
        #     "overall_best_tile": overall_best_tile,
        #     "epoch": epoch + 1,
        #     # "steps_per_sec": config['timesteps_per_epoch']/epoch_duration,
        # })
        
        
        ### Save best model
        ### Save models
            should_save = False
            save_reason = []
            
            # Save if better average performance
            if avg_score > current_best_score:
                current_best_score = avg_score
                should_save = True
                save_reason.append(f"Score: {avg_score:.1f}")
            
            if avg_highest > current_best_highest:
                current_best_highest = avg_highest
                should_save = True
                save_reason.append(f"Avg Tile: {avg_highest:.1f}")
            
            # Always save if reached milestone tiles
            if best_tile >= 2048:
                should_save = True
                save_reason.append(f"Reached {best_tile}!")
            
            if should_save:
                # print(f"\nSaving New Best Model")
                # print(f"   Reason: {', '.join(save_reason)}")
                save_path = config["save_path"]
                model.save(f"{save_path}/best")
        
        # Also save periodic checkpoints
        if (epoch + 1) % 20 == 0:
            save_path = config["save_path"]
            model.save(f"{save_path}/checkpoint_epoch_{epoch+1}")
            # print(f"Saved checkpoint at epoch {epoch+1}")
        
        # print("-"*60)
            
    total_time = (time.time() - start_time)
    # print(f"\n{'='*60}")
    # print(f"Training Complete")
    # print(f"{'='*60}")
    # print(f"Total time: {total_time:.1f} seconds")

    # Final save
    save_path = config["save_path"]
    model.save(f"{save_path}/final_model")
    # print(f"Final model saved.")

if __name__ == "__main__":

    # Create wandb session (Uncomment to enable wandb logging)
    # run = wandb.init(
    #     project="assignment_3",
    #     config=my_config,
    #     sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
    #     id=my_config["run_id"]
    # )

    train_env = SubprocVecEnv([make_env for _ in range(my_config["num_train_envs"])])

    eval_env = DummyVecEnv([make_env])

    policy_kwargs = dict(
        features_extractor_class=Custom2048CNN,
        features_extractor_kwargs=dict(features_dim=my_config["hidden_size"]),
        net_arch=my_config["net_arch"],
    )

    # Create model from loaded config and train
    # Note: Set verbose to 0 if you don't want info messages
    model = my_config["algorithm"](
        policy="CnnPolicy",
        env=train_env,
        learning_rate=my_config["learning_rate"],
        buffer_size=my_config["buffer_size"],
        learning_starts=my_config["learning_starts"],
        batch_size=my_config["batch_size"],
        gradient_steps=my_config["gradient_steps"],
        tau=1.0,
        gamma=my_config["gamma"],
        train_freq=my_config["train_freq"],
        target_update_interval=my_config["target_update_interval"],
        exploration_fraction=my_config["exploration_fraction"],
        exploration_initial_eps=my_config["exploration_initial_eps"],
        exploration_final_eps=my_config["exploration_final_eps"],
        policy_kwargs=policy_kwargs,
        verbose=1,
        # verbose=0,
        tensorboard_log=my_config["run_id"], 
    )
    train(eval_env, model, my_config)

    # run.finish()