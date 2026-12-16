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
print("Connected to Red Pitaya")

from nkt_basik import (
	Basik,
	LaserMode,
	ModulationCoupling,
	ModulationRange,
	ModulationSource,
	ModulationWaveform,
)

from nkt_basik.dll.NKTP_DLL import closePorts, deviceRemoveAll, getOpenPorts

LASER_PORT = "COM6"
LASER_DEV_ID = 1


def connect_laser(port=LASER_PORT, dev_id=LASER_DEV_ID):
    """Connect to the laser, first releasing the port if an earlier run left it open.

    The NKT DLL keeps the port open for as long as the Python kernel runs, so
    without this a rerun can't reopen it until the kernel is restarted.
    """
    previous = globals().get('device')
    if isinstance(previous, Basik):
        try:
            previous.close()
        except Exception:
            pass
    if port in [name.strip() for name in getOpenPorts().split(',')]:
        deviceRemoveAll(port)
        closePorts(port)
    return Basik(port, dev_id)


device = connect_laser()

print(f"Name: {device.name}")
print(f"Wavelength: {device.wavelength:.4f} nm")
print(f"Frequency: {device.frequency:.4f} GHz")

device.mode = LaserMode.POWER
device.emission = True


# ---------------------------------------------------------------------------
# Wavelength sweep over the laser's full tuning range
# ---------------------------------------------------------------------------
import struct
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from nkt_basik.dll.NKTP_DLL import registerRead
from nkt_basik.dll.register_enums import PARAMSET_OFFSET, RegLoc

# sweep settings
OFFSET_LIMITS_PM = None      # (min, max) offset in pm, e.g. (-500.0, 500.0); None = use the laser's reported limits
OFFSET_STEP_PM = 10.0        # wavelength step size (pm)
SETTLE_TOL_PM = 1.0          # step is settled when readout is within this of the setpoint (pm)
STABLE_PM = 0.5              # ...or when the readout moves less than this (pm)
STABLE_WINDOW_S = 2.0        # ...over this long (s), i.e. the laser has stopped moving
SETTLE_TIMEOUT_S = 10.0      # give up waiting for a step to settle after this long (s)
FIRST_STEP_TIMEOUT_S = 120.0 # longer wait for the jump to the start of the sweep (s)
EXTRA_SETTLE_S = 0.2         # extra dwell after the readout settles (s)
SCOPE_TIMEOUT_S = 5.0        # give up on a scope acquisition after this long (s)
SAVE_TRACES = False          # also store every full scope trace in the output file

# Red Pitaya scope settings, one acquisition per wavelength point
scope = p.rp.scope
scope.input1 = 'in1'
scope.input2 = 'in2'
scope.trigger_source = 'immediately'
scope.average = True
scope.trace_average = 1
scope.duration = 0.01        # s; rounded by pyrpl to the nearest allowed value


def print_offset_paramset(laser):
    """Print the raw wavelength-offset parameter set, to check the reported limits.

    nkt_basik scales the limits by its own 0.1 pm/count and ignores the
    parameter set's own Numerator/Denominator/Offset, so compare both here.
    """
    addr = RegLoc.WAVELENGTH_OFFSET.value + PARAMSET_OFFSET
    result, raw = registerRead(laser.port, laser.devID, addr, -1)
    if result != 0 or len(raw) < 16:
        print(f"  could not read raw parameter set at 0x{addr:02X} (result {result})")
        return
    unit, _, start, factory, ulimit, llimit, num, den, off = struct.unpack('<BBhhhhhhh', raw[:16])
    print(f"  raw parameter set at 0x{addr:02X}: unit={unit} start={start} factory={factory} "
          f"upper={ulimit} lower={llimit} numerator={num} denominator={den} offset={off}")


def get_offset_limits_pm(laser):
    """Wavelength-offset sweep range (pm): OFFSET_LIMITS_PM if set, else the laser's parameter set."""
    paramset = laser.read_paramset(RegLoc.WAVELENGTH_OFFSET)
    if paramset is not None:
        print(f"Laser reports offset limits {paramset.min:.1f} .. {paramset.max:.1f} pm")
    else:
        print("Laser did not report offset limits")
    print_offset_paramset(laser)

    if OFFSET_LIMITS_PM is not None:
        print(f"Using OFFSET_LIMITS_PM = {OFFSET_LIMITS_PM} pm")
        return float(OFFSET_LIMITS_PM[0]), float(OFFSET_LIMITS_PM[1])
    if paramset is None:
        raise RuntimeError("Set OFFSET_LIMITS_PM = (min_pm, max_pm) to run the sweep.")
    return paramset.min, paramset.max


def wait_for_offset(laser, target_pm, tol_pm=SETTLE_TOL_PM, timeout_s=SETTLE_TIMEOUT_S):
    """Block until the laser's offset readout settles.

    Returns (readout_pm, status): 'settled' if the readout reached target_pm,
    'stalled' if it stopped moving short of the target (e.g. at the edge of the
    laser's thermal range), 'timeout' if it was still moving when time ran out.
    """
    t0 = time.monotonic()
    history = []  # (time, readout)
    while True:
        now = time.monotonic()
        readout = laser.wavelength_offset_readout
        history.append((now, readout))

        if abs(readout - target_pm) <= tol_pm:
            status = 'settled'
            break
        window = [r for t, r in history if now - t <= STABLE_WINDOW_S]
        if now - t0 >= STABLE_WINDOW_S and max(window) - min(window) < STABLE_PM:
            status = 'stalled'
            break
        if now - t0 > timeout_s:
            return readout, 'timeout'
        time.sleep(0.1)

    time.sleep(EXTRA_SETTLE_S)
    return laser.wavelength_offset_readout, status


def acquire_trace(scope, timeout_s=SCOPE_TIMEOUT_S):
    """Take one scope trace (shape (2, N): in1, in2) without pyrpl's asyncio loop.

    scope.single() runs pyrpl's own event loop, which fails with
    'This event loop is already running' inside Spyder's console.
    """
    scope._start_trace_acquisition()
    time.sleep(scope.duration)
    t0 = time.monotonic()
    while not scope.curve_ready():
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError("Scope acquisition timed out")
        time.sleep(0.01)
    return scope._get_trace()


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
    status = np.full(n, '', dtype='<U8')
    in1_mean, in1_std = np.full(n, np.nan), np.full(n, np.nan)
    in2_mean, in2_std = np.full(n, np.nan), np.full(n, np.nan)
    traces = [] if SAVE_TRACES else None

    scope.stop()  # cancel any acquisition the pyrpl GUI has running
    start_offset_pm = laser.wavelength_offset
    try:
        for i, target in enumerate(offsets_pm):
            laser.wavelength_offset = target
            timeout = FIRST_STEP_TIMEOUT_S if i == 0 else SETTLE_TIMEOUT_S
            readout_pm[i], status[i] = wait_for_offset(laser, target, timeout_s=timeout)
            if status[i] != 'settled':
                print(f"  warning: offset {target:.1f} pm {status[i]} "
                      f"at readout {readout_pm[i]:.1f} pm")

            data = acquire_trace(scope)  # shape (2, N): in1, in2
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
        status=status,
        in1_mean=in1_mean, in1_std=in1_std,
        in2_mean=in2_mean, in2_std=in2_std,
        scope_duration_s=scope.duration,
    )
    if SAVE_TRACES:
        result['traces'] = np.array(traces)
        result['trace_time_s'] = np.array(scope.times)
    return result


def sweep_output_voltage(scope, asg, v_start, v_stop, n_points=101,
                         output='out2', settle_s=0.01, restore=True):
    """Step a DC voltage on one Red Pitaya output and record both scope inputs.

    Args:
        scope: pyrpl scope (p.rp.scope); its input1/input2 set what is recorded.
        asg: pyrpl asg that drives the output (p.rp.asg0 or p.rp.asg1).
        v_start, v_stop (float): sweep range in V; outputs are limited to -1..1 V.
        n_points (int): number of voltages, including both ends.
        output (str): 'out1' or 'out2'.
        settle_s (float): wait after each voltage step before acquiring (s).
        restore (bool): put the asg back to its previous settings afterwards.

    Returns:
        dict with the voltages and the mean/std of each input at each voltage.
    """
    for v in (v_start, v_stop):
        if not -1.0 <= v <= 1.0:
            raise ValueError(f"Red Pitaya outputs are limited to -1..1 V, got {v} V")

    voltages = np.linspace(v_start, v_stop, n_points)
    n = len(voltages)
    in1_mean, in1_std = np.full(n, np.nan), np.full(n, np.nan)
    in2_mean, in2_std = np.full(n, np.nan), np.full(n, np.nan)
    traces = [] if SAVE_TRACES else None

    print(f"Sweeping {output} {v_start:.4f} -> {v_stop:.4f} V ({n} points)")

    previous = asg.setup_attributes
    scope.stop()  # cancel any acquisition the pyrpl GUI has running
    try:
        asg.setup(waveform='dc', amplitude=0, offset=voltages[0],
                  output_direct=output, trigger_source='immediately')
        for i, v in enumerate(voltages):
            asg.offset = v
            time.sleep(settle_s)

            data = acquire_trace(scope)  # shape (2, N): in1, in2
            in1_mean[i], in1_std[i] = data[0].mean(), data[0].std()
            in2_mean[i], in2_std[i] = data[1].mean(), data[1].std()
            if SAVE_TRACES:
                traces.append(np.array(data))

            print(f"  [{i + 1}/{n}] {output} = {v:.4f} V  "
                  f"in1 = {in1_mean[i]:.4f} V  in2 = {in2_mean[i]:.4f} V")
    except KeyboardInterrupt:
        print("Sweep interrupted, keeping the points taken so far.")
    finally:
        if restore:
            asg.setup_attributes = previous

    result = dict(
        output=output,
        voltage_V=voltages,
        in1_mean=in1_mean, in1_std=in1_std,
        in2_mean=in2_mean, in2_std=in2_std,
        scope_duration_s=scope.duration,
    )
    if SAVE_TRACES:
        result['traces'] = np.array(traces)
        result['trace_time_s'] = np.array(scope.times)
    return result


# Example: step out2 from -1 to 1 V with asg1 and record in1/in2
# vsweep = sweep_output_voltage(scope, p.rp.asg1, -1.0, 1.0, n_points=201, output='out2')
# np.savez(f"voltagescan_{datetime.now():%Y%m%d_%H%M%S}.npz", **vsweep)
# fig, ax = plt.subplots()
# ax.errorbar(vsweep['voltage_V'], vsweep['in1_mean'], yerr=vsweep['in1_std'], fmt='.-', label='in1')
# ax.errorbar(vsweep['voltage_V'], vsweep['in2_mean'], yerr=vsweep['in2_std'], fmt='.-', label='in2')
# ax.set_xlabel('Output voltage (V)')
# ax.set_ylabel('Signal (V)')
# ax.legend()
# plt.show()

if __name__ == "__main__":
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

