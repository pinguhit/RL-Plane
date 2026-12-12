
import csv
import numpy as np

from environment.xplane_env import XPlaneEnv


def main():

    env = XPlaneEnv()

    results = []

    try:
        obs, info = env.reset()

        print("\n========== 100-STEP BASELINE TEST ==========")
        print(f"Target altitude: {env.target_altitude:.2f} m")
        print(f"Target airspeed: {env.target_airspeed:.2f} knots")
        print(f"Target heading: {env.target_heading:.2f} degrees")
        print("Running with zero-action inputs...\n")

        for step in range(100):

            # No agent corrections.
            action = np.zeros(3, dtype=np.float32)

            obs, reward, terminated, truncated, info = env.step(action)

            results.append({
                "step": step + 1,
                "altitude": info["altitude"],
                "altitude_error": info["altitude_error"],
                "airspeed": info["airspeed"],
                "airspeed_error": info["airspeed_error"],
                "vertical_speed": info["vertical_speed"],
                "pitch": info["pitch"],
                "roll": info["roll"],
                "heading": info["heading"],
                "heading_error": info["heading_error"],
                "roll_rate": info["roll_rate"],
                "pitch_rate": info["pitch_rate"],
                "yaw_rate": info["yaw_rate"],
                "aoa": info["aoa"],
                "reward": reward,
            })

            if (step + 1) % 10 == 0:

                print(
                    f"Step {step + 1:03d} | "
                    f"Altitude: {info['altitude']:.2f} m | "
                    f"Speed: {info['airspeed']:.2f} kt | "
                    f"Speed error: {info['airspeed_error']:+.2f} kt | "
                    f"Vertical speed: {info['vertical_speed']:.2f} m/s | "
                    f"Reward: {reward:.3f}"
                )

            if terminated:
                print("\nEpisode terminated early.")
                break

            if truncated:
                print("\nEpisode truncated.")
                break

        # Save results.
        with open(
            "baseline_results.csv",
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        # Final summary.
        print("\n========== BASELINE SUMMARY ==========")

        first = results[0]
        last = results[-1]

        print(f"Steps completed: {len(results)}")

        print(
            f"Altitude: {first['altitude']:.2f} "
            f"-> {last['altitude']:.2f} m"
        )

        print(
            f"Airspeed: {first['airspeed']:.2f} "
            f"-> {last['airspeed']:.2f} knots"
        )

        print(
            f"Vertical speed: {first['vertical_speed']:.2f} "
            f"-> {last['vertical_speed']:.2f} m/s"
        )

        print(
            f"Final airspeed error: "
            f"{last['airspeed_error']:+.2f} knots"
        )

        print(
            f"Average reward: "
            f"{np.mean([r['reward'] for r in results]):.3f}"
        )

        print("\nSaved results to baseline_results.csv")

    finally:
        env.close()


if __name__ == "__main__":
    main()
