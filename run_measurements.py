# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 11:59:18 2026

@author: tea

Connect to the Red Pitaya and the NKT laser and run measurements. The utility
functions live in rp_nkt_functions.py; set everything here and pass it in.
"""
# in Spyder/IPython, let the console run the Qt event loop so the GUI stays responsive
try:
    get_ipython().run_line_magic('gui', 'qt5')
    in_ipython = True
except NameError:
    in_ipython = False

from nkt_basik import LaserMode

from rp_nkt_functions import (
    LivePlot,
    connect_laser,
    connect_red_pitaya,
    monitor_voltages,
    plot_sweep,
    save_sweep,
    setup_scope,
    sweep_output_voltage,
    rp_voltage_sources,
    running_tasks,
    stop_all_tasks,
    sweep_wavelength,
    track_wavelength,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
RP_CONFIG = 'lockbox1'
LASER_PORT = "COM6"
LASER_DEV_ID = 1

# Red Pitaya scope, one acquisition per sweep point
SCOPE_INPUT1 = 'in1'
SCOPE_INPUT2 = 'in2'
SCOPE_DURATION_S = 0.01      # s; rounded by pyrpl to the nearest allowed value
SCOPE_TRACE_AVERAGE = 10     # traces averaged per point
SCOPE_TIMEOUT_S = 5.0        # give up on a scope acquisition after this long (s)

# wavelength sweep
OFFSET_LIMITS_PM = (-200, 0)  # (min, max) offset in pm, e.g. (-500.0, 500.0); None = use the laser's reported limits
OFFSET_STEP_PM = 2.0          # wavelength step size (pm)
SETTLE_TOL_PM = 1.0           # step is settled when readout is within this of the setpoint (pm)
STABLE_PM = 0.5               # ...or when the readout moves less than this (pm)
STABLE_WINDOW_S = 10.0        # ...over this long (s), i.e. the laser has stopped moving
SETTLE_TIMEOUT_S = 30.0       # give up waiting for a step to settle after this long (s)
FIRST_STEP_TIMEOUT_S = 120.0  # longer wait for the jump to the start of the sweep (s)
EXTRA_SETTLE_S = 0.5          # extra dwell after the readout settles (s)
SAVE_TRACES = False           # also store every full scope trace in the output file

# ---------------------------------------------------------------------------
# Connect
# ---------------------------------------------------------------------------
p = connect_red_pitaya(RP_CONFIG)
scope = setup_scope(p, input1=SCOPE_INPUT1, input2=SCOPE_INPUT2,
                    duration=SCOPE_DURATION_S, trace_average=SCOPE_TRACE_AVERAGE)

laser = connect_laser(LASER_PORT, LASER_DEV_ID)
laser.mode = LaserMode.POWER
laser.emission = True

# set wavelength offset
laser.wavelength_offset = 1550.00

# ---------------------------------------------------------------------------
# Voltage sweep: step out1 from -1 to 1 V with asg1 and record in1/in2
# ---------------------------------------------------------------------------
vsweep = sweep_output_voltage(scope, p.rp.asg1, -1.0, 1.0, n_points=201, output='out1',
                              scope_timeout_s=SCOPE_TIMEOUT_S, save_traces=SAVE_TRACES)
save_sweep(vsweep, 'voltagescan')
plot_sweep(vsweep, 'voltage_V', 'Output voltage (V)')

# ---------------------------------------------------------------------------
# Wavelength sweep
# ---------------------------------------------------------------------------
# sweep = sweep_wavelength(
#     laser, scope,
#     step_pm=OFFSET_STEP_PM,
#     offset_limits_pm=OFFSET_LIMITS_PM,
#     settle_tol_pm=SETTLE_TOL_PM,
#     stable_pm=STABLE_PM,
#     stable_window_s=STABLE_WINDOW_S,
#     settle_timeout_s=SETTLE_TIMEOUT_S,
#     first_step_timeout_s=FIRST_STEP_TIMEOUT_S,
#     extra_settle_s=EXTRA_SETTLE_S,
#     scope_timeout_s=SCOPE_TIMEOUT_S,
#     save_traces=SAVE_TRACES,
# )
# laser.emission = False
# save_sweep(sweep, 'filterscan')
# plot_sweep(sweep, 'wavelength_nm', 'Wavelength (nm)', labels=('Refl', 'Trans'),
#            title='Exail bragg filter scan')

# ---------------------------------------------------------------------------
# Wavelength tracking: record the laser wavelength over time
# ---------------------------------------------------------------------------
# set a new wavelength and record how the laser settles:
# track = track_wavelength(laser, t_meas=60, dt=0.5, lambda_set=1550.00, live_plot=True)
# or leave the laser where it is and just record its wavelength:
# track = track_wavelength(laser, t_meas=60, dt=0.5)
# save_sweep(track, 'wavelengthtrack')

# run in the background, so the console stays free for laser/Red Pitaya commands
# (t_meas=None keeps it going until you stop it):
# task = track_wavelength(laser, t_meas=None, dt=0.5, background=True)
# ...                                 # e.g. laser.wavelength_setpoint = 1550.01
# task.stop()                         # or stop_all_tasks(); running_tasks() lists them
# save_sweep(task.result(), 'wavelengthtrack')

# ---------------------------------------------------------------------------
# Background live plots: keep plotting while you send commands from the console
# ---------------------------------------------------------------------------
# Red Pitaya input and output voltages, scrolling over the last 60 s:
# vmon = monitor_voltages(p, signals=('in1', 'in2', 'out1', 'out2'), interval_s=0.2, window_s=60)
# p.rp.asg1.offset = 0.3              # console is free: the plot shows the change
# vmon.task.stop()                    # or close the plot window, or stop_all_tasks()
# save_sweep(vmon.data(), 'voltagemonitor')

# any mix of signals, e.g. Red Pitaya voltages plus the laser:
# sources = rp_voltage_sources(p, ('in1', 'in2'))
# sources['laser power (mW)'] = lambda: laser.power
# mon = LivePlot(labels=tuple(sources), xlabel='Time (s)', window_s=120)
# mon.run_in_background(sources, interval_s=0.5)
