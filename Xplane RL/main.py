
import xpc
import time


XPLANE_HOST = "127.0.0.1"
XPLANE_PORT = 49009

UPDATE_INTERVAL = 0.2


def main():

    print("Connecting to X-Plane 11...")

    try:

        with xpc.XPlaneConnect(
            xpHost=XPLANE_HOST,
            xpPort=XPLANE_PORT,
            timeout=2000
        ) as client:

            print("Connected successfully!")
            print("Reading aircraft telemetry...")
            print("Press CTRL+C to stop.\n")

            while True:

                position = client.getPOSI()

                latitude = position[0]
                longitude = position[1]
                altitude = position[2]
                pitch = position[3]
                roll = position[4]
                heading = position[5]
                gear = position[6]

                print(
                    f"ALT: {altitude:8.2f} m | "
                    f"PITCH: {pitch:7.2f} | "
                    f"ROLL: {roll:7.2f} | "
                    f"HEADING: {heading:7.2f} | "
                    f"GEAR: {gear}"
                )

                time.sleep(UPDATE_INTERVAL)

    except KeyboardInterrupt:
        print("\nTelemetry stopped.")

    except Exception as error:
        print("\nTelemetry error:", error)


if __name__ == "__main__":
    main()
