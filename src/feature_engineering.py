import numpy as np


def engineer_features(df):

    df = df.copy()

    # Temperature difference
    df["Temperature difference [K]"] = (
        df["Process temperature [K]"]
        - df["Air temperature [K]"]
    )

    # Angular velocity
    angular_velocity = (
        df["Rotational speed [rpm]"]
        * 2 * np.pi / 60
    )

    # Mechanical power
    df["Mechanical power [W]"] = (
        df["Torque [Nm]"] * angular_velocity
    )

    # Tool wear and torque interaction
    df["Wear torque interaction"] = (
        df["Tool wear [min]"]
        * df["Torque [Nm]"]
    )

    return df