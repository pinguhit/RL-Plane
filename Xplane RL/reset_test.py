from xpc import XPlaneConnect
import time

with XPlaneConnect(
    xpHost="127.0.0.1",
    xpPort=49009,
    timeout=3000
) as client:

    print("Sending reset command...")

    client.sendCOMM("RL/reset_situation")

    print("Waiting for X-Plane...")
    time.sleep(10)

    position = client.getPOSI(0)

    print("\nAircraft state after reset:")
    print(f"Altitude: {position[2]:.2f} m")
    print(f"Pitch: {position[3]:.2f} degrees")
    print(f"Roll: {position[4]:.2f} degrees")
    print(f"Heading: {position[5]:.2f} degrees")