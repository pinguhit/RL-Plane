
import time
from xpc import XPlaneConnect

client = XPlaneConnect(
    xpHost="127.0.0.1",
    xpPort=49009,
    timeout=3000
)

try:
    print("Reading aircraft telemetry...\n")

    while True:

        # Position and attitude
        pos = client.getPOSI(0)

        # Airspeed
        airspeed = client.getDREF(
            "sim/flightmodel/position/indicated_airspeed"
        )[0]

        # Vertical velocity
        vertical_speed = client.getDREF(
            "sim/flightmodel/position/local_vy"
        )[0]

        # Throttle
        throttle = client.getDREF(
            "sim/cockpit2/engine/actuators/throttle_ratio"
        )

        print("-" * 45)

        print(f"Latitude:       {pos[0]:.6f}")
        print(f"Longitude:      {pos[1]:.6f}")
        print(f"Altitude:       {pos[2]:.2f} m")
        print(f"Pitch:          {pos[3]:.2f} deg")
        print(f"Roll:           {pos[4]:.2f} deg")
        print(f"Heading:        {pos[5]:.2f} deg")
        print(f"Gear:           {pos[6]}")

        print(f"Airspeed:       {airspeed:.2f} knots")
        print(f"Vertical speed: {vertical_speed:.2f} m/s")
        print(f"Throttle:       {throttle}")

        time.sleep(1)

except KeyboardInterrupt:
    print("\nTelemetry stopped.")

finally:
    client.close()

