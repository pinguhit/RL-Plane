
import time
import numpy as np

from environment.xplane_env import XPlaneEnv


def main():

    print("=" * 60)
    print("          OBSERVATION SPACE DIAGNOSTIC")
    print("=" * 60)

    env = XPlaneEnv()

    feature_names = [
        "Altitude error",
        "Airspeed error",
        "Vertical speed",
        "Pitch",
        "Roll",
        "Roll rate",
        "Pitch rate",
        "Yaw rate",
        "Angle of attack",
        "Heading error (sin)",
        "Heading error (cos)"
    ]

    try:

        observation, info = env.reset()

        print("\n--- OBSERVATION SPACE ---")
        print("Shape:", env.observation_space.shape)
        print("Expected shape: (11,)")
        print("Bounds:", env.observation_space.low,
              env.observation_space.high)

        print("\n--- LIVE OBSERVATIONS ---")

        for sample in range(10):

            observation, info = env.get_state()

            print(f"\nSample {sample + 1}")
            print("-" * 45)

            for name, value in zip(feature_names, observation):
                print(f"{name:<25}: {value: .5f}")

            assert observation.shape == (11,)
            assert np.all(np.isfinite(observation))
            assert env.observation_space.contains(observation)

            time.sleep(1)

        print("\n--- RAW TELEMETRY ---")

        for key, value in info.items():
            print(f"{key:<20}: {value}")

        print("\nAll observation checks passed!")

    finally:
        env.close()


if __name__ == "__main__":
    main()
