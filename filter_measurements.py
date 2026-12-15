# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 11:59:18 2026

@author: tea
"""
# import pyrpl library
import pyrpl
from pyrpl import Pyrpl, logging

# in Spyder/IPython, let the console run the Qt event loop so the GUI stays responsive
try:
    get_ipython().run_line_magic('gui', 'qt5')
    in_ipython = True
except NameError:
    in_ipython = False

logging.disable(logging.WARNING)  # Make the program less verbose
# create a Pyrpl object and store the configuration in a file 
# by default, the parameter 'gui' is set to True
p = Pyrpl(config='lockbox1')


from nkt_basik import (
	Basik,
	LaserMode,
	ModulationCoupling,
	ModulationRange,
	ModulationSource,
	ModulationWaveform,
)

device = Basik("COM4", 1)

print(f"Name: {device.name}")
print(f"Wavelength: {device.wavelength:.4f} nm")
print(f"Frequency: {device.frequency:.4f} GHz")

device.mode = LaserMode.POWER
device.emission = True


# ---------------------------------------------------------------------------
# Wavelength sweep over the laser's full tuning range
# ---------------------------------------------------------------------------
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from nkt_basik.dll.register_enums import RegLoc

# sweep settings
OFFSET_STEP_PM = 10.0        # wavelength step size (pm)
SETTLE_TOL_PM = 1.0          # step is settled when readout is within this of the setpoint (pm)
SETTLE_TIMEOUT_S = 10.0      # give up waiting for a step to settle after this long (s)
FIRST_STEP_TIMEOUT_S = 60.0  # longer wait for the jump to the start of the sweep (s)
EXTRA_SETTLE_S = 0.2         # extra dwell after the readout settles (s)
SAVE_TRACES = False          # also store every full scope trace in the output file

# Red Pitaya scope settings, one acquisition per wavelength point
scope = p.rp.scope
scope.input1 = 'in1'
scope.input2 = 'in2'
scope.trigger_source = 'immediately'
scope.average = True
scope.trace_average = 1
scope.duration = 0.01        # s; rounded by pyrpl to the nearest allowed value


def get_offset_limits_pm(laser):
    """Read the allowed wavelength-offset range (pm) from the laser's parameter set."""
    paramset = laser.read_paramset(RegLoc.WAVELENGTH_OFFSET)
    if paramset is None:
        raise RuntimeError(
            "Laser did not report wavelength-offset limits; set them by hand "
            "(offset_min_pm, offset_max_pm) before running the sweep."
        )
    return paramset.min, paramset.max


def wait_for_offset(laser, target_pm, tol_pm=SETTLE_TOL_PM, timeout_s=SETTLE_TIMEOUT_S):
    """Block until the laser's offset readout reaches target_pm. Returns (readout_pm, settled)."""
    t0 = time.monotonic()
    while True:
        readout = laser.wavelength_offset_readout
        if abs(readout - target_pm) <= tol_pm:
            time.sleep(EXTRA_SETTLE_S)
            return laser.wavelength_offset_readout, True
        if time.monotonic() - t0 > timeout_s:
            return readout, False
        time.sleep(0.05)


def sweep_wavelength(laser, scope, step_pm=OFFSET_STEP_PM):
    """Step the laser across its full tuning range, taking a scope trace at each point."""
    offset_min_pm, offset_max_pm = get_offset_limits_pm(laser)
    center_nm = laser.wavelength_center
    offsets_pm = np.arange(offset_min_pm, offset_max_pm + step_pm / 2, step_pm)
    offsets_pm = offsets_pm[offsets_pm <= offset_max_pm]

    print(f"Sweeping {center_nm + offset_min_pm / 1e3:.4f} -> "
          f"{center_nm + offset_max_pm / 1e3:.4f} nm "
          f"({len(offsets_pm)} points, {step_pm} pm steps)")

    n = len(offsets_pm)
    readout_pm = np.full(n, np.nan)
    settled = np.zeros(n, dtype=bool)
    in1_mean, in1_std = np.full(n, np.nan), np.full(n, np.nan)
    in2_mean, in2_std = np.full(n, np.nan), np.full(n, np.nan)
    traces = [] if SAVE_TRACES else None

    start_offset_pm = laser.wavelength_offset
    try:
        for i, target in enumerate(offsets_pm):
            laser.wavelength_offset = target
            timeout = FIRST_STEP_TIMEOUT_S if i == 0 else SETTLE_TIMEOUT_S
            readout_pm[i], settled[i] = wait_for_offset(laser, target, timeout_s=timeout)
            if not settled[i]:
                print(f"  warning: offset {target:.1f} pm did not settle "
                      f"(readout {readout_pm[i]:.1f} pm)")

            data = scope.single()  # shape (2, N): in1, in2
            in1_mean[i], in1_std[i] = data[0].mean(), data[0].std()
            in2_mean[i], in2_std[i] = data[1].mean(), data[1].std()
            if SAVE_TRACES:
                traces.append(np.array(data))

            print(f"  [{i + 1}/{n}] {center_nm + readout_pm[i] / 1e3:.4f} nm  "
                  f"in1 = {in1_mean[i]:.4f} V  in2 = {in2_mean[i]:.4f} V")
    except KeyboardInterrupt:
        print("Sweep interrupted, keeping the points taken so far.")
    finally:
        # put the laser back where it started
        laser.wavelength_offset = start_offset_pm

    result = dict(
        center_nm=center_nm,
        offset_setpoint_pm=offsets_pm,
        offset_readout_pm=readout_pm,
        wavelength_nm=center_nm + readout_pm / 1e3,
        settled=settled,
        in1_mean=in1_mean, in1_std=in1_std,
        in2_mean=in2_mean, in2_std=in2_std,
        scope_duration_s=scope.duration,
    )
    if SAVE_TRACES:
        result['traces'] = np.array(traces)
        result['trace_time_s'] = np.array(scope.times)
    return result


sweep = sweep_wavelength(device, scope)

filename = f"filterscan_{datetime.now():%Y%m%d_%H%M%S}.npz"
np.savez(filename, **sweep)
print(f"Saved sweep to {filename}")

fig, ax = plt.subplots()
ax.errorbar(sweep['wavelength_nm'], sweep['in1_mean'], yerr=sweep['in1_std'], fmt='.-', label='in1')
ax.errorbar(sweep['wavelength_nm'], sweep['in2_mean'], yerr=sweep['in2_std'], fmt='.-', label='in2')
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Signal (V)')
ax.legend()
ax.set_title('Exail bragg filter scan')
plt.show()

