# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 11:59:18 2026

@author: tea

Utility functions for the NKT Koheras Basik laser and the Red Pitaya (pyrpl).
Importing this module touches no hardware; run_measurements.py connects to the
instruments and calls these functions. Every setting is a function argument,
so set them in run_measurements.py and pass them in.
"""
import struct
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from nkt_basik import Basik
from nkt_basik.dll.NKTP_DLL import closePorts, deviceRemoveAll, getOpenPorts, registerRead
from nkt_basik.dll.register_enums import PARAMSET_OFFSET, RegLoc


# ---------------------------------------------------------------------------
# Connecting to the instruments
# ---------------------------------------------------------------------------
def connect_red_pitaya(config='lockbox1'):
    """Connect to the Red Pitaya with pyrpl and return the Pyrpl object."""
    from pyrpl import Pyrpl, logging
    logging.disable(logging.WARNING)  # make pyrpl less verbose
    p = Pyrpl(config=config)
    print("Connected to Red Pitaya")
    return p


def connect_laser(port='COM6', dev_id=1):
    """Connect to the laser, first releasing the port if an earlier run left it open.

    The NKT DLL keeps the port open for as long as the Python kernel runs, so
    without this a rerun can't reopen it until the kernel is restarted.
    """
    if port in [name.strip() for name in getOpenPorts().split(',')]:
        deviceRemoveAll(port)
        closePorts(port)
    laser = Basik(port, dev_id)
    print(f"Connected to {laser.name}: {laser.wavelength:.4f} nm, {laser.frequency:.4f} GHz")
    return laser


def setup_scope(p, input1='in1', input2='in2', duration=0.01, trace_average=1):
    """Configure the Red Pitaya scope for one immediate acquisition per point.

    duration (s) is rounded by pyrpl to the nearest allowed value.
    """
    scope = p.rp.scope
    scope.input1 = input1
    scope.input2 = input2
    scope.trigger_source = 'immediately'
    scope.average = True
    scope.trace_average = trace_average
    scope.duration = duration
    return scope


# ---------------------------------------------------------------------------
# Laser helpers
# ---------------------------------------------------------------------------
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


def get_offset_limits_pm(laser, offset_limits_pm=None):
    """Wavelength-offset sweep range (pm): offset_limits_pm if given, else the laser's parameter set."""
    paramset = laser.read_paramset(RegLoc.WAVELENGTH_OFFSET)
    if paramset is not None:
        print(f"Laser reports offset limits {paramset.min:.1f} .. {paramset.max:.1f} pm")
    else:
        print("Laser did not report offset limits")
    print_offset_paramset(laser)

    if offset_limits_pm is not None:
        print(f"Using offset limits {offset_limits_pm} pm")
        return float(offset_limits_pm[0]), float(offset_limits_pm[1])
    if paramset is None:
        raise RuntimeError("Pass offset_limits_pm=(min_pm, max_pm) to run the sweep.")
    return paramset.min, paramset.max


def wait_for_offset(laser, target_pm, tol_pm=1.0, stable_pm=0.5, stable_window_s=2.0,
                    timeout_s=10.0, extra_settle_s=0.2):
    """Block until the laser's offset readout settles.

    Args:
        tol_pm: settled when the readout is within this of target_pm (pm).
        stable_pm, stable_window_s: also stop waiting when the readout moves
            less than stable_pm over stable_window_s, i.e. the laser stopped.
        timeout_s: give up after this long (s).
        extra_settle_s: extra dwell after the readout settles (s).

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
        window = [r for t, r in history if now - t <= stable_window_s]
        if now - t0 >= stable_window_s and max(window) - min(window) < stable_pm:
            status = 'stalled'
            break
        if now - t0 > timeout_s:
            return readout, 'timeout'
        time.sleep(0.1)

    time.sleep(extra_settle_s)
    return laser.wavelength_offset_readout, status


# ---------------------------------------------------------------------------
# Red Pitaya helpers
# ---------------------------------------------------------------------------
def acquire_trace(scope, timeout_s=5.0):
    """Take one scope trace (shape (2, N): in1, in2) without pyrpl's asyncio loop.

    scope.single() runs pyrpl's own event loop, which fails with
    'This event loop is already running' inside Spyder's console.
    trace_average > 1 is done here by averaging that many traces.
    """
    n_avg = max(1, int(scope.trace_average))
    total = None
    for _ in range(n_avg):
        scope._start_trace_acquisition()
        time.sleep(scope.duration)
        t0 = time.monotonic()
        while not scope.curve_ready():
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError("Scope acquisition timed out")
            time.sleep(0.01)
        trace = np.array(scope._get_trace())
        total = trace if total is None else total + trace
    return total / n_avg


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
def sweep_wavelength(laser, scope, step_pm=10.0, offset_limits_pm=None,
                     settle_tol_pm=1.0, stable_pm=0.5, stable_window_s=2.0,
                     settle_timeout_s=10.0, first_step_timeout_s=120.0,
                     extra_settle_s=0.2, scope_timeout_s=5.0, save_traces=False):
    """Step the laser across its tuning range, taking a scope trace at each point.

    Args:
        step_pm: wavelength step size (pm).
        offset_limits_pm: (min, max) offset in pm; None = the laser's reported limits.
        settle_tol_pm, stable_pm, stable_window_s, extra_settle_s: see wait_for_offset.
        settle_timeout_s: give up waiting for a step after this long (s).
        first_step_timeout_s: longer wait for the jump to the start of the sweep (s).
        scope_timeout_s: give up on a scope acquisition after this long (s).
        save_traces: also return every full scope trace.
    """
    offset_min_pm, offset_max_pm = get_offset_limits_pm(laser, offset_limits_pm)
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
    traces = []

    scope.stop()  # cancel any acquisition the pyrpl GUI has running
    start_offset_pm = laser.wavelength_offset
    try:
        for i, target in enumerate(offsets_pm):
            laser.wavelength_offset = target
            readout_pm[i], status[i] = wait_for_offset(
                laser, target, tol_pm=settle_tol_pm, stable_pm=stable_pm,
                stable_window_s=stable_window_s,
                timeout_s=first_step_timeout_s if i == 0 else settle_timeout_s,
                extra_settle_s=extra_settle_s)
            if status[i] != 'settled':
                print(f"  warning: offset {target:.1f} pm {status[i]} "
                      f"at readout {readout_pm[i]:.1f} pm")

            data = acquire_trace(scope, timeout_s=scope_timeout_s)  # (2, N): in1, in2
            in1_mean[i], in1_std[i] = data[0].mean(), data[0].std()
            in2_mean[i], in2_std[i] = data[1].mean(), data[1].std()
            if save_traces:
                traces.append(data)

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
    if save_traces:
        result['traces'] = np.array(traces)
        result['trace_time_s'] = np.array(scope.times)
    return result


def sweep_output_voltage(scope, asg, v_start, v_stop, n_points=101, output='out2',
                         settle_s=0.01, restore=True, scope_timeout_s=5.0,
                         save_traces=False):
    """Step a DC voltage on one Red Pitaya output and record both scope inputs.

    Args:
        scope: pyrpl scope (from setup_scope); its input1/input2 set what is recorded.
        asg: pyrpl asg that drives the output (p.rp.asg0 or p.rp.asg1).
        v_start, v_stop (float): sweep range in V; outputs are limited to -1..1 V.
        n_points (int): number of voltages, including both ends.
        output (str): 'out1' or 'out2'.
        settle_s (float): wait after each voltage step before acquiring (s).
        restore (bool): put the asg back to its previous settings afterwards.
        scope_timeout_s: give up on a scope acquisition after this long (s).
        save_traces: also return every full scope trace.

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
    traces = []

    print(f"Sweeping {output} {v_start:.4f} -> {v_stop:.4f} V ({n} points)")

    previous = asg.setup_attributes
    scope.stop()  # cancel any acquisition the pyrpl GUI has running
    try:
        asg.setup(waveform='dc', amplitude=0, offset=voltages[0],
                  output_direct=output, trigger_source='immediately')
        for i, v in enumerate(voltages):
            asg.offset = v
            time.sleep(settle_s)

            data = acquire_trace(scope, timeout_s=scope_timeout_s)  # (2, N): in1, in2
            in1_mean[i], in1_std[i] = data[0].mean(), data[0].std()
            in2_mean[i], in2_std[i] = data[1].mean(), data[1].std()
            if save_traces:
                traces.append(data)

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
    if save_traces:
        result['traces'] = np.array(traces)
        result['trace_time_s'] = np.array(scope.times)
    return result


# ---------------------------------------------------------------------------
# Saving and plotting
# ---------------------------------------------------------------------------
def save_sweep(result, prefix):
    """Save a sweep result to <prefix>_<timestamp>.npz and return the filename."""
    filename = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.npz"
    np.savez(filename, **result)
    print(f"Saved sweep to {filename}")
    return filename


def plot_sweep(result, x_key, xlabel, labels=('in1', 'in2'), title=None):
    """Plot both inputs (mean with std error bars) against result[x_key]."""
    fig, ax = plt.subplots()
    ax.errorbar(result[x_key], result['in1_mean'], yerr=result['in1_std'], fmt='.-', label=labels[0])
    ax.errorbar(result[x_key], result['in2_mean'], yerr=result['in2_std'], fmt='.-', label=labels[1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Signal (V)')
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    ax.legend()
    if title:
        ax.set_title(title)
    plt.show()
    return fig, ax
