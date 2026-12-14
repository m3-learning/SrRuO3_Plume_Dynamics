"""Frame selection for the plume velocity distributions."""


def incident_velocity_frames(frames):
    """Select 2.8–2.9 cm and drop exact repeats only within one plume."""
    in_window = frames["Distance (m)"].between(0.028, 0.029)
    return frames.loc[in_window].drop_duplicates(
        subset=[
            "Sample Name", "Plume Index", "Time (µs)", "Distance (m)",
            "Velocity (m/s)", "Area (a.u.)", "Threshold",
        ]
    )
