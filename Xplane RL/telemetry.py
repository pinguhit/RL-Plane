
import time
import numpy as np
from xpc import XPlaneConnect


DATAREFS = [
    "sim/flightmodel/position/indicated_airspeed",
    "sim/flightmodel/position/vh_ind",
    "sim/flightmodel/position/P",
    "sim/flightmodel/position/Q",
    "sim/flightmodel/position/R",
    "sim/flightmodel/position/alpha"
]

TELEMETRY_NAMES = [
    "Indicated Airspeed",
    "Vertical Speed",
    "Roll Rate (P)",
    "Pitch Rate (Q)",
    "Yaw Rate (R)",
    "Angle of Attack"
]


def main():

    print("=" * 65)
    print("             X-PLANE TELEMETRY DIAGNOSTIC")
    print("=" * 65)

    client = XPlaneConnect(
        xpHost="127.0.0.1",
        xpPort=49009,
        timeout=3000
    )

    try:

        print("\nConnecting to X-Plane...")
        print("Connection established.")

        # Test aircraft position
        print("\n--- AIRCRAFT POSITION ---")

        position = client.getPOSI(0)

        position_names = [
            "Latitude",
            "Longitude",
            "Altitude",
            "Pitch",
            "Roll",
            "Heading"
        ]

        for name, value in zip(position_names, position):
            print(f"{name:<15}: {value}")

        # Test dataref retrieval
        print("\n--- DATAREF VALIDATION ---")

        values = client.getDREFs(DATAREFS)

        if len(values) != len(DATAREFS):
            raise RuntimeError(
                f"Expected {len(DATAREFS)} datarefs, "
                f"received {len(values)}"
            )

        for name, dataref, value in zip(
            TELEMETRY_NAMES, DATAREFS, values
        ):

            print(f"\n{name}")
            print(f"Dataref: {dataref}")
            print(f"Raw response: {value}")

            if value is None or len(value) == 0:
                print("WARNING: No value returned.")
                continue

            print(f"Numeric value: {float(value[0])}")

        # Monitor telemetry over time
        print("\n--- LIVE TELEMETRY (10 SAMPLES) ---")

        for sample in range(10):

            values = client.getDREFs(DATAREFS)

            print(f"\nSample {sample + 1}")

            for name, value in zip(TELEMETRY_NAMES, values):

                if value is None or len(value) == 0:
                    print(f"{name:<25}: NO DATA")
                else:
                    number = float(value[0])

                    if np.isfinite(number):
                        print(f"{name:<25}: {number:10.4f}")
                    else:
                        print(f"{name:<25}: INVALID VALUE")

            time.sleep(1)

        print("\n" + "=" * 65)
        print("TELEMETRY DIAGNOSTIC COMPLETED")
        print("=" * 65)

    except Exception as error:

        print("\nTELEMETRY TEST FAILED")
        print("Error:", error)

    finally:

        client.close()
        print("\nX-Plane connection closed.")


if __name__ == "__main__":
    main()
