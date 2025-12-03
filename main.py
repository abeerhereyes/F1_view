import fastf1
from fastf1 import plotting
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation


def rotate(xy, angle_rad):
    """Rotate coordinates by angle"""
    rot_mat = np.array([[np.cos(angle_rad), np.sin(angle_rad)],
                        [-np.sin(angle_rad), np.cos(angle_rad)]])
    return np.matmul(xy, rot_mat.T)


def get_pos_data_for_all_driver(driver_abbr, laps):
    """Get position data for all drivers combined across all laps"""
    driver_all_positions = {}
    for abbr in driver_abbr:
        laps_driver = laps.pick_drivers(abbr)
        if laps_driver.empty:
            continue

        all_pos_data = []
        for idx, lap in laps_driver.iterrows():
            lap_number = int(lap['LapNumber'])
            pos_data = lap.get_pos_data()

            if pos_data is not None and not pos_data.empty:
                pos_data = pos_data.copy()
                pos_data['LapNumber'] = lap_number
                all_pos_data.append(pos_data)

        if all_pos_data:
            driver_all_positions[abbr] = pd.concat(all_pos_data, ignore_index=True)

    return driver_all_positions


def prepare_for_animation(driver_positions, circuit_info):
    """Prepare driver position data with rotation and time conversion"""
    angle = circuit_info.rotation / 180 * np.pi
    prepared_data = {}

    for driver, pos_data in driver_positions.items():
        df = pos_data.copy()

        # Rotate coordinates
        xy = df[['X', 'Y']].to_numpy(dtype=float)
        xy_rot = rotate(xy, angle)
        df['X_rot'] = xy_rot[:, 0]
        df['Y_rot'] = xy_rot[:, 1]

        # Convert time to seconds
        df['Time_sec'] = df['Time'].apply(lambda x: x.total_seconds())
        df = df.sort_values('Time_sec')  # important: temporal order

        prepared_data[driver] = df

    return prepared_data


def animate_race_rows_fast(pos, circuit_info, driver_positions, session):
    # --- Track layout, rotated ---
    track = pos[['X', 'Y']].to_numpy(float)
    angle = circuit_info.rotation / 180 * np.pi
    track_rot = rotate(track, angle)

    # --- Use your prepare_for_animation (sorted, rotated per driver) ---
    prepared = prepare_for_animation(driver_positions, circuit_info)

    # --- Build event list: one event per row of telemetry ---
    # We ignore absolute time for speed; this is purely "row-by-row".
    events = []
    for drv, df in prepared.items():
        for _, row in df.iterrows():
            events.append((drv, float(row['X_rot']), float(row['Y_rot'])))

    print(f"Total events (rows) to animate: {len(events)}")

    plotting.setup_mpl()

    # Stable driver ordering and indexing
    driver_list = list(prepared.keys())
    driver_index = {drv: i for i, drv in enumerate(driver_list)}

    # Colors per driver
    driver_colors = []
    for drv in driver_list:
        info = session.get_driver(drv)
        driver_colors.append(plotting.get_team_color(info['TeamName'], session))

    fig, ax = plt.subplots(figsize=(14, 10))

    # Draw track
    ax.plot(track_rot[:, 0], track_rot[:, 1], color='white', linewidth=3, zorder=1)
    ax.plot(track_rot[:, 0], track_rot[:, 1], color='gray', linewidth=1.5, zorder=2)

    ax.set_aspect('equal', 'box')
    ax.set_facecolor('#1a1a1a')
    ax.set_xticks([])
    ax.set_yticks([])

    for side in ['top', 'right', 'bottom', 'left']:
        ax.spines[side].set_visible(False)

    fig.patch.set_facecolor('#1a1a1a')

    # --- Fixed buffer: one point per driver ---
    offsets = np.full((len(driver_list), 2), np.nan)

    scat = ax.scatter(
        offsets[:, 0],
        offsets[:, 1],
        s=200,
        c=driver_colors,
        edgecolors='white',
        linewidths=2,
        zorder=5
    )

    # Optional: driver labels at start (can remove if cluttered)
    # for i, drv in enumerate(driver_list):
    #     ax.text(0.01, 0.95 - 0.02*i, drv,
    #             transform=ax.transAxes, color=driver_colors[i],
    #             fontsize=8)

    def update(i):
        drv, x, y = events[i]
        idx = driver_index[drv]
        offsets[idx] = [x, y]
        scat.set_offsets(offsets)
        return scat,

    # blit=False is more robust across backends, especially with scatter
    anim = FuncAnimation(
        fig,
        update,
        frames=len(events),
        interval=20,   # ms between frames, adjust for speed
        blit=False
    )

    return anim, fig


# =========================
# CONFIG + MAIN
# =========================

year = 2025
event = 7
session_type = "R"

session = fastf1.get_session(year, event, session_type)
session.load(telemetry=True, laps=True, weather=False)

laps = session.laps.reset_index(drop=True)

driver_abbr = list(session.results["Abbreviation"])
print(f"Drivers found: {driver_abbr}")

ref_lap = session.laps.pick_fastest()
pos = ref_lap.get_pos_data()
circuit_info = session.get_circuit_info()

driver_positions = get_pos_data_for_all_driver(driver_abbr, laps)

print("\nPosition data summary:")
for driver, pos_data in driver_positions.items():
    print(f"{driver}: {len(pos_data)} position samples across all laps")

print(f"\nTotal laps in race: {session.total_laps}")

print("\nCreating animation (one frame per telemetry row)...")
anim, fig = animate_race_rows_fast(pos, circuit_info, driver_positions, session)

plt.show()
