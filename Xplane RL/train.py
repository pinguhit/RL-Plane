
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from environment.xplane_env import XPlaneEnv


# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_DIR / "models"
LOG_DIR = PROJECT_DIR / "logs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. PPO HYPERPARAMETERS
# ==========================================

TOTAL_TIMESTEPS = 10_000

LEARNING_RATE = 3e-4
N_STEPS = 512
BATCH_SIZE = 64
N_EPOCHS = 10

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.0

SEED = 42


# ==========================================
# 3. CREATE ENVIRONMENT
# ==========================================

print("\nConnecting to X-Plane...")

base_env = XPlaneEnv()

env = Monitor(
    base_env,
    filename=str(LOG_DIR / "monitor.csv")
)

print("Environment created.")
print("X-Plane situation will load automatically")
print("when PPO initializes the environment.")


# ==========================================
# 4. CHECKPOINT CALLBACK
# ==========================================

checkpoint_callback = CheckpointCallback(
    save_freq=5000,
    save_path=str(MODEL_DIR),
    name_prefix="ppo_xplane",
    verbose=1
)


# ==========================================
# 5. INITIALIZE PPO
# ==========================================

print("\nInitializing PPO model...")

model = PPO(
    policy="MlpPolicy",
    env=env,

    learning_rate=LEARNING_RATE,

    n_steps=N_STEPS,
    batch_size=BATCH_SIZE,
    n_epochs=N_EPOCHS,

    gamma=GAMMA,
    gae_lambda=GAE_LAMBDA,
    clip_range=CLIP_RANGE,
    ent_coef=ENT_COEF,

    policy_kwargs=dict(
        net_arch=dict(
            pi=[128, 128],
            vf=[128, 128]
        )
    ),

    tensorboard_log=str(LOG_DIR),

    verbose=1,
    seed=SEED,

    device="cpu"
)


# ==========================================
# 6. START TRAINING
# ==========================================

try:

    print("\nStarting PPO training...")
    print(f"Total timesteps: {TOTAL_TIMESTEPS}")
    print(f"Checkpoint interval: 5000 steps")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_callback,
        tb_log_name="PPO_XPlane",
        progress_bar=True
    )

    # Save final model
    final_path = MODEL_DIR / "ppo_xplane_final"

    model.save(str(final_path))

    print("\nTraining completed successfully.")
    print(f"Final model saved to: {final_path}")

except KeyboardInterrupt:

    # Save current model if training is interrupted
    interrupted_path = MODEL_DIR / "ppo_xplane_interrupted"

    model.save(str(interrupted_path))

    print("\nTraining interrupted.")
    print(f"Current model saved to: {interrupted_path}")

finally:

    env.close()

    print("\nEnvironment closed.")
