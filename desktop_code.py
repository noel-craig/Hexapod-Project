import math
import numpy as np

class Leg:
    """
    3-DOF hexapod leg
    
    Servo geometry:
        Hip: rotates the coxa about the z-axis
        Knee: rotates the femur in the outward/Z plane
        Ankle: rotates the tibia in the same plane as the femur
    
    Home position:
        hip = pi/2
        knee = pi/2
        ankle = pi/2
    """
    # CONSTANTS
    HOME_ANGLE = np.pi / 2.0

    def __init__(
            self,
    ):
        self.hip_angle, self.knee_angle, self.ankle_angle = self.HOME_ANGLE, self.HOME_ANGLE, self.HOME_ANGLE
        self.home_orientation = np.array([self.hip_angle, self.knee_angle, self.ankle_angle])
        self.hip_position = np.array([0,0,0])
        self.knee_position, self.ankle_position, self.foot_position = self.FK(self.home_orientation)

        self.theta = np.array([self.hip_angle, self.knee_angle, self.ankle_angle])

    def FK(self, theta):
        """
        ====================DH Parameters==================
        Joint |     theta     |   d   |   r   |   alpha   |
          1   |    theta_1    | -28.7 | 22.35 |   pi/2    |
          2   |    theta_2    |   0   | 50.80 |     0     |
          3   | theta_3 + phi |   0   | 73.15 |     0     |
        
        """
        # knee rotation/position
        T1 = np.array([
            [np.cos(theta[0]), 0, np.sin(theta[0]),     -22.35* np.cos(theta[0])],
            [np.sin(theta[0]), 0, -np.cos(theta[0]),     -22.35* np.sin(theta[0])],
            [0,               1,                0, -28.7],
            [0,               0,                0,     1]
        ])
        knee_position = np.array([T1[0,3],T1[1,3],T1[2,3]])
        # ankle rotation/position
        T2 = np.array([
            [np.cos(theta[1]), -np.sin(theta[1]), 0,  50.8 * np.cos(theta[1])],
            [np.sin(theta[1]),  np.cos(theta[1]), 0,  50.8 * np.sin(theta[1])],
            [0,               0,                1,                       0],
            [0,               0,                0,                       1]
        ])
        ankle_position = np.dot(T1,T2)
        ankle_position = np.array([ankle_position[0,3], ankle_position[1,3], ankle_position[2,3]])
        # foot rotation/position
        psi = math.atan2(-45.34, 57.4)
        T3 = np.array([
            [np.cos(theta[2]+psi), -np.sin(theta[2]+psi), 0, 73.15 * np.cos(theta[2]+psi)],
            [np.sin(theta[2]+psi),  np.cos(theta[2]+psi), 0, 73.15 * np.sin(theta[2]+psi)],
            [0,               0,                        1,                           0],
            [0,               0,                        0,                           1]
        ])
        foot_position = np.dot(T1,np.dot(T2,T3))
        # NOTE: ulab only supports boolean-mask indexing on 1D arrays, and the RP2040
        # uses float32 (error ~1e-6), so the old 7e-17 clean-up did nothing anyway.
        foot_position = np.array([foot_position[0,3],foot_position[1,3],foot_position[2,3]])
        
        return knee_position, ankle_position, foot_position

    def Jacobian(self, theta):
        """
        Calculate the 3x3 Jacobian
        input:
            theta: joint angles in radians

                        |dx/dt1, dx/dt2, dx/dt3|
            J(theta) =  |dy/dt1, dy/dt2, dy/dt3|
                        |dz/dt1, dz/dt2, dz/dt3|
                        First column: how hip rotation affects position
                        Second column: how knee rotation affects position
                        Third column: how ankle rotation affects position
        """
        psi = math.atan2(-45.34, 57.4)
        R = (-22.35 + 50.8 * np.cos(theta[1]) + 73.15 * np.cos(theta[1] + theta[2] + psi)) # taking the partial derivative of this function * the first derivative for y and x
        dxdt1 = -R * np.sin(theta[0]); dxdt2 = np.cos(theta[0]) * (-50.8 * np.sin(theta[1]) - 73.15 * np.sin(theta[1] + theta[2] + psi)); dxdt3 = np.cos(theta[0]) * -73.15 * np.sin(theta[1] + theta[2] + psi)
        dydt1 = R * np.cos(theta[0]); dydt2 = np.sin(theta[0]) * (-50.8 * np.sin(theta[1]) - 73.15 * np.sin(theta[1] + theta[2] + psi)); dydt3 = np.sin(theta[0]) * -73.15 * np.sin(theta[1] + theta[2] + psi)
        dzdt1 = 0; dzdt2 = 50.8 * np.cos(theta[1]) + 73.15 * np.cos(theta[1] + theta[2] + psi); dzdt3 = 73.15 * np.cos(theta[1] + theta[2] + psi)

        J = np.array([[dxdt1, dxdt2, dxdt3],
                     [dydt1, dydt2, dydt3],
                     [dzdt1, dzdt2, dzdt3]])

        return J

    def IK(self, desired_position, tolerance = 0.05, max_iterations = 500, damping = 1.0):
        """
        Inverse Kinematics of the 3 joint leg.  Pseudo inverse is required for the jacobian for when the leg angles cause a singularity and the matrix loses rank.
        Most of the time the jacobian is full rank and the normal inverse is applied.
        Input:
            desired position: [x,y,z] position desired for the foot position
            tolerance: allowable error (mm) between desired position and the FK generated position with IK generated angles
            max_iterations: allowable number of iterations that the for loop can go through before raising a value error that the position can't be reached
            damping: a proportional gain used to stop the delta_theta value from oscillating back-and-forth around the desired position
        """
        # Check if positions are reachable
        x, y, z = desired_position
        # knee sits at -22.35 along the hip direction (from T1), so planar knee->foot
        # distance is |r_xy - 22.35| (foot can be on either side of the hip axis)
        r = abs(math.sqrt(x**2 + y**2) - 22.35)
        h = z + 28.7
        D = math.sqrt(r**2 + h**2)
        if D > 50.8 + 73.15:
            raise ValueError("Desired foot position is unreachable")

        theta = self.theta.copy() # get current joint angles
        alpha = 0.1 # gain value for jacobian calculation to help converge smoother.  This can help stop oscillations about the solution.  Think of forward Euler downsides
        error_history = [] # used to track error in debugging
        for i in range(max_iterations):
            _,_, current_position = self.FK(theta) # foot_position is the end effector and is the 'current_position'
            error = np.array(desired_position) - current_position # error is the difference between where I want to be and where I currently am.  This is what we want to be zero by the end of the Kinematics
            error_magnitude = np.linalg.norm(error) # use this to check the overall error against the Jacobian calculated angle
            error_history.append(error_magnitude)
            if error_magnitude < tolerance:
                return theta
            J = self.Jacobian(theta)
            # ulab has no pinv and no '@' operator -> damped least squares:
            # delta = J^T (J J^T + lambda^2 I)^-1 * error   (stable near singularities)
            JT = J.transpose()
            JJT = np.dot(J, JT) + (damping ** 2) * np.eye(3)
            delta_theta = np.dot(JT, np.dot(np.linalg.inv(JJT), error)) # Calculate the joint angle correction
            theta = theta + alpha * delta_theta # Update joint angles

        raise ValueError("IK failed to converge")
   
    def set_angles(self, angles):
        """
        Set the three servo angles in rads
        """
        self.theta = np.array([angles[0], angles[1], angles[2]])
    
        return self.FK(self.theta)
    
    def get_points(self):
        """
        Return all four joint positions for a leg.  foot isn't a joint, but just the end
        """
        return np.array([self.hip_position, self.knee_position, self.ankle_position, self.foot_position])

    def home(self):
        """
        Return all servos to their 90 degree home pos
        """
        self.theta = self.home_orientation.copy()

        return self.FK(self.theta)


leg = Leg()

# IK takes a foot POSITION (x, y, z in mm), not joint angles.
# Round-trip test: generate a reachable target from known angles, then solve IK for it.
test_angles = np.array([np.pi/2, np.pi/2 - 0.1, np.pi/2 + 0.1])
_, _, desired_position = leg.FK(test_angles)
print("target foot position (mm):", desired_position)

theta_solution = leg.IK(desired_position)

_,_, foot_position = leg.FK(theta_solution)
print("IK angles (rad):", theta_solution)
print("reached foot position (mm):", foot_position)
percent_error = (np.linalg.norm(desired_position) - np.linalg.norm(foot_position)) * 100
print("Position Error (%): ", percent_error)

# pwm1 = pwmio.PWMOut(board.SERVO_1, duty_cycle=2 ** 15, frequency=50)
# pwm2 = pwmio.PWMOut(board.SERVO_2, duty_cycle=2 ** 15, frequency=50)
# pwm3 = pwmio.PWMOut(board.SERVO_3, duty_cycle=2 ** 15, frequency=50)

# hip_servo = servo.Servo(pwm1)
# knee_servo = servo.Servo(pwm2)
# ankle_servo = servo.Servo(pwm3)

# servos = [hip_servo,knee_servo,ankle_servo]

# for s in servos:
#     s.angle = 90          # 'angle' is a property, not a method
#     sleep(1)

# angles_deg = theta_solution * 180.0 / np.pi

# for s, a in zip(servos, angles_deg):
#     s.angle = max(0, min(180, a))   # clamp to servo range
#     sleep(1)

# for s in servos:
#     s.angle = None        # releases the servo