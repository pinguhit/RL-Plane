import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from xpc import XPlaneConnect


class XPlaneEnv(gym.Env):

    metadata = {"render_modes": []}

    # Fixed simulated target airspeed for the Cirrus Vision SF50.
    TARGET_AIRSPEED_KTS = 220.0

    DATAREFS = [
        "sim/flightmodel/position/indicated_airspeed",
        "sim/flightmodel/position/vh_ind",
        "sim/flightmodel/position/P",
        "sim/flightmodel/position/Q",
        "sim/flightmodel/position/R",
        "sim/flightmodel/position/alpha",
    ]

    def __init__(
        self,
        xp_host="127.0.0.1",
        xp_port=49009,
        control_dt=0.1,
        max_steps=600,
        reset_wait=3.0,
        reset_command="RL/reset_situation",
        max_control_adjustment=0.2,
    ):

        super().__init__()

        self.control_dt = control_dt
        self.max_steps = max_steps
        self.reset_wait = reset_wait
        self.reset_command = reset_command
        self.max_control_adjustment = max_control_adjustment

        self.current_step = 0

        self.target_altitude = None
        self.target_heading = None
        self.target_airspeed = self.TARGET_AIRSPEED_KTS

        self.initial_controls = None

        # Connect to X-Plane
        self.client = XPlaneConnect(
            xpHost=xp_host,
            xpPort=xp_port,
            timeout=3000,
        )

        # Action space:
        # 0: Elevator
        # 1: Aileron
        # 2: Rudder

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        # Observation space: 11 normalized features

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(11,),
            dtype=np.float32,
        )

        print("Initializing aircraft...")

        try:

            initial = self.reset_simulator()

            self.target_altitude = float(initial[2])
            self.target_heading = float(initial[5])

            print("XPlaneEnv initialized")
            print(f"Target altitude: {self.target_altitude:.2f} m")
            print(f"Target heading: {self.target_heading:.2f} degrees")
            print(f"Target airspeed: {self.target_airspeed:.2f} knots")

        except Exception:

            self.client.close()
            raise

    # --------------------------------------------------------
    # RESET SIMULATOR
    # --------------------------------------------------------

    def reset_simulator(self):

        # Do not neutralize controls.
        # Reload saved X-Plane situation.

        self.client.sendCOMM(self.reset_command)

        time.sleep(self.reset_wait)

        position = self.client.getPOSI(0)

        # Capture control positions after situation reload.
        # Order: [elevator, aileron, rudder]

        controls = self.client.getCTRL(0)

        self.initial_controls = np.asarray(
            controls[:3],
            dtype=np.float32,
        )

        print("Starting control positions:")
        print(f"Elevator: {self.initial_controls[0]:+.4f}")
        print(f"Aileron:  {self.initial_controls[1]:+.4f}")
        print(f"Rudder:   {self.initial_controls[2]:+.4f}")

        return position

    # --------------------------------------------------------
    # APPLY ACTION
    # --------------------------------------------------------

    def apply_action(self, action):

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        # Agent action order:
        # [elevator, aileron, rudder]

        controls = (
            self.initial_controls
            + action * self.max_control_adjustment
        )

        controls = np.clip(controls, -1.0, 1.0)

        self.client.sendCTRL([
            float(controls[0]),
            float(controls[1]),
            float(controls[2]),
        ])

    # --------------------------------------------------------
    # TELEMETRY
    # --------------------------------------------------------

    def get_telemetry(self):

        values = self.client.getDREFs(self.DATAREFS)

        return {
            "airspeed": float(values[0][0]),
            "vertical_speed": float(values[1][0]),
            "roll_rate": float(values[2][0]),
            "pitch_rate": float(values[3][0]),
            "yaw_rate": float(values[4][0]),
            "aoa": float(values[5][0]),
        }

    # --------------------------------------------------------
    # OBSERVATION
    # --------------------------------------------------------

    def get_state(self):

        position = self.client.getPOSI(0)
        telemetry = self.get_telemetry()

        latitude = position[0]
        longitude = position[1]
        altitude = position[2]
        pitch = position[3]
        roll = position[4]
        heading = position[5]

        altitude_error = altitude - self.target_altitude

        airspeed_error = (
            telemetry["airspeed"] - self.target_airspeed
        )

        heading_error = (
            (heading - self.target_heading + 180) % 360
        ) - 180

        altitude_error_norm = np.clip(
            altitude_error / 300.0, -1.0, 1.0
        )

        airspeed_error_norm = np.clip(
            airspeed_error / 50.0, -1.0, 1.0
        )

        vertical_speed_norm = np.clip(
            telemetry["vertical_speed"] / 10.0,
            -1.0, 1.0
        )

        pitch_norm = np.clip(
            pitch / 45.0, -1.0, 1.0
        )

        roll_norm = np.clip(
            roll / 60.0, -1.0, 1.0
        )

        roll_rate_norm = np.clip(
            telemetry["roll_rate"] / 30.0, -1.0, 1.0
        )

        pitch_rate_norm = np.clip(
            telemetry["pitch_rate"] / 30.0, -1.0, 1.0
        )

        yaw_rate_norm = np.clip(
            telemetry["yaw_rate"] / 30.0, -1.0, 1.0
        )

        aoa_norm = np.clip(
            telemetry["aoa"] / 20.0, -1.0, 1.0
        )

        heading_sin = np.sin(np.radians(heading_error))
        heading_cos = np.cos(np.radians(heading_error))

        observation = np.array([
            altitude_error_norm,
            airspeed_error_norm,
            vertical_speed_norm,
            pitch_norm,
            roll_norm,
            roll_rate_norm,
            pitch_rate_norm,
            yaw_rate_norm,
            aoa_norm,
            heading_sin,
            heading_cos,
        ], dtype=np.float32)

        info = {
            "latitude": latitude,
            "longitude": longitude,
            "altitude": altitude,
            "altitude_error": altitude_error,
            "airspeed": telemetry["airspeed"],
            "target_airspeed": self.target_airspeed,
            "airspeed_error": airspeed_error,
            "vertical_speed": telemetry["vertical_speed"],
            "pitch": pitch,
            "roll": roll,
            "heading": heading,
            "heading_error": heading_error,
            "roll_rate": telemetry["roll_rate"],
            "pitch_rate": telemetry["pitch_rate"],
            "yaw_rate": telemetry["yaw_rate"],
            "aoa": telemetry["aoa"],
        }

        return observation, info

    # --------------------------------------------------------
    # REWARD
    # --------------------------------------------------------

    def calculate_reward(self, info):

        altitude_error = info["altitude_error"]
        airspeed_error = info["airspeed_error"]
        pitch = info["pitch"]
        roll = info["roll"]
        heading_error = info["heading_error"]
        vertical_speed = info["vertical_speed"]

        # Penalize deviations from target altitude,
        # target airspeed, and stable flight attitude.

        reward = -(
            0.5 * (altitude_error / 100.0) ** 2
            + 0.4 * (airspeed_error / 20.0) ** 2
            + 0.3 * (vertical_speed / 5.0) ** 2
            + 0.3 * (pitch / 20.0) ** 2
            + 0.4 * (roll / 30.0) ** 2
            + 0.3 * (heading_error / 45.0) ** 2
        )

        # Bonus for maintaining the desired flight condition.

        if (
            abs(altitude_error) < 10
            and abs(airspeed_error) < 5
            and abs(vertical_speed) < 1
            and abs(pitch) < 3
            and abs(roll) < 3
            and abs(heading_error) < 5
        ):

            reward += 2.0

        return float(reward)

    # --------------------------------------------------------
    # GYMNASIUM RESET
    # --------------------------------------------------------

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        print("Reloading saved aircraft situation...")

        self.reset_simulator()

        # Airspeed target remains fixed at 220 knots.

        observation, info = self.get_state()

        print("Environment reset complete")

        return observation, info

    # --------------------------------------------------------
    # GYMNASIUM STEP
    # --------------------------------------------------------

    def step(self, action):

        self.current_step += 1

        action = np.asarray(action, dtype=np.float32)

        if action.shape != (3,):
            raise ValueError("Action must contain 3 values.")

        action = np.clip(action, -1.0, 1.0)

        self.apply_action(action)

        time.sleep(self.control_dt)

        observation, info = self.get_state()

        reward = self.calculate_reward(info)

        terminated = (
            abs(info["altitude_error"]) > 300
            or abs(info["roll"]) > 60
            or abs(info["pitch"]) > 45
        )

        truncated = self.current_step >= self.max_steps

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    # --------------------------------------------------------
    # CLOSE
    # --------------------------------------------------------

    def close(self):

        # Do not send neutral controls.
        # Only close the XPlaneConnect socket.

        self.client.close()

        print("XPlaneEnv closed")