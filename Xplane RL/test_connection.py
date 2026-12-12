
from xpc import XPlaneConnect


def main():

    print("=============================================")
    print("       X-PLANE 11 CONNECTION TEST")
    print("=============================================")

    try:
        with XPlaneConnect(
            xpHost="127.0.0.1",
            xpPort=49009,
            timeout=3000
        ) as client:

            print("\nRequesting aircraft position...\n")

            position = client.getPOSI(0)

            latitude = position[0]
            longitude = position[1]
            altitude = position[2]
            roll = position[3]
            pitch = position[4]
            heading = position[5]
            gear = position[6]

            print("CONNECTION SUCCESSFUL!\n")

            print(f"Latitude:  {latitude:.6f}")
            print(f"Longitude: {longitude:.6f}")
            print(f"Altitude:  {altitude:.2f} m")
            print(f"Roll:      {roll:.2f} degrees")
            print(f"Pitch:     {pitch:.2f} degrees")
            print(f"Heading:   {heading:.2f} degrees")
            print(f"Gear:      {gear}")

    except socket.timeout:
        print("ERROR: No response from X-Plane.")

    except Exception as e:
        print(f"ERROR: {e}")


if __name__ == "__main__":
    import socket
    main()
