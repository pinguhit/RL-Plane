
import numpy as np

from environment.xplane_env import XPlaneEnv
from stable_baselines3.common.env_checker import check_env


def main():

    print("=" * 50)
    print("       X-PLANE RL ENVIRONMENT TEST")
    print("=" * 50)

    env = XPlaneEnv()

    try:

        # TEST 1: RESET
        print("\n[TEST 1] Environment Reset")

        observation, info = env.reset()

        print("Observation:", observation)
        print("Observation shape:", observation.shape)
        print("Observation dtype:", observation.dtype)

        assert observation.shape == env.observation_space.shape
        assert env.observation_space.contains(observation)
        assert np.all(np.isfinite(observation))

        print("PASSED: Reset works correctly.")

        # TEST 2: STEP
        print("\n[TEST 2] Environment Step")

        for step in range(10):

            # Neutral control inputs:
            # [aileron, elevator, rudder]
            action = np.array(
                [0.0, 0.0, 0.0],
                dtype=np.float32
            )

            observation, reward, terminated, truncated, info = env.step(action)

            print(f"\nStep: {step + 1}")
            print("Observation:", observation)
            print("Reward:", reward)
            print("Terminated:", terminated)
            print("Truncated:", truncated)

            assert observation.shape == env.observation_space.shape
            assert env.observation_space.contains(observation)
            assert np.all(np.isfinite(observation))
            assert np.isfinite(reward)

            if terminated or truncated:
                print("Episode ended.")
                break

        print("\nPASSED: Step works correctly.")

        # TEST 3: REPEATED RESET
        print("\n[TEST 3] Repeated Reset")

        observation, info = env.reset()

        assert observation.shape == env.observation_space.shape
        assert env.observation_space.contains(observation)

        print("PASSED: Repeated reset works correctly.")

        # TEST 4: STABLE-BASELINES3 CHECKER
        print("\n[TEST 4] Stable-Baselines3 Environment Checker")

        check_env(env, warn=True)

        print("PASSED: Gymnasium/SB3 environment checker.")

        # FINAL RESULT
        print("\n" + "=" * 50)
        print("       ALL TESTS PASSED")
        print("=" * 50)

    finally:
        env.close()
        print("\nX-Plane connection closed.")


if __name__ == "__main__":
    main()
