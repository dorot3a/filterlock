# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 11:59:18 2026

@author: tea

Utility functions for the NKT Koheras Basik laser and the Red Pitaya (pyrpl).
Importing this module touches no hardware; run_measurements.py connects to the
instruments and calls these functions. Every setting is a function argument,
so set them in run_measurements.py and pass them in.
"""
import bisect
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


def track_wavelength(laser, t_meas, dt, *, lambda_set=None, live_plot=True, background=False):
    """Record the laser's actual wavelength over time, optionally setting it first.

    Args:
        laser: connected Basik.
        t_meas (float): how long to record (s); None to run until stopped
            (background only).
        dt (float): time between readings (s).
        lambda_set (float, optional): wavelength setpoint (nm) to write before
            recording. If not given, the laser is left at its current setpoint
            and that setpoint is reported. Keyword-only, so it can't be
            mistaken for t_meas or dt.
        live_plot (bool): update a plot during the measurement; otherwise
            plot once at the end. Live updates need a Qt plot backend in
            Spyder (Preferences > IPython console > Graphics > Automatic).
        background (bool): return straight away and keep recording in the
            background, so the console stays free for other commands. See
            BackgroundTask.

    Returns:
        background=False: dict with time_s (since recording started, which is
        when the setpoint was written if lambda_set was given), wavelength_nm,
        offset_readout_pm, setpoint_nm (read at every point, so it follows
        changes you make while it runs) and setpoint_written.
        background=True: a BackgroundTask; task.result() gives that dict (with
        the points so far while it runs) and task.stop() ends it early.
    """
    if t_meas is None and not background:
        raise ValueError("t_meas=None (run until stopped) needs background=True")

    center_nm = laser.wavelength_center
    times, wavelengths, setpoints = [], [], []

    if lambda_set is None:
        setpoint_nm = laser.wavelength_setpoint
        print(f"Laser is set to {setpoint_nm:.4f} nm (not changed), ", end='')
    else:
        setpoint_nm = lambda_set
        print(f"Setting wavelength to {setpoint_nm:.4f} nm, ", end='')
    print(f"recording {'until stopped' if t_meas is None else f'for {t_meas} s'} every {dt} s"
          f"{' in the background' if background else ''}")

    plot = LivePlot(labels=('laser', 'setpoint'), xlabel='Time (s)', ylabel='Wavelength (nm)',
                    title='Wavelength tracking', live=live_plot, plain_y=True)

    def record(t):
        # the setpoint is read at every point too, so changes made from the
        # console while tracking in the background show up in the data
        wavelength = center_nm + laser.wavelength_offset_readout / 1e3
        setpoint = center_nm + laser.wavelength_offset / 1e3
        times.append(t)
        wavelengths.append(wavelength)
        setpoints.append(setpoint)
        plot.add(t, wavelength, setpoint)

    def result():
        wl = np.array(wavelengths)
        return dict(
            center_nm=center_nm,
            setpoint_nm=np.array(setpoints),
            setpoint_written=lambda_set is not None,
            time_s=np.array(times),
            wavelength_nm=wl,
            offset_readout_pm=(wl - center_nm) * 1e3,
            dt_s=dt,
        )

    def report():
        if wavelengths:
            print(f"Final wavelength {wavelengths[-1]:.4f} nm "
                  f"({(wavelengths[-1] - setpoints[-1]) * 1e3:+.1f} pm from setpoint "
                  f"{setpoints[-1]:.4f} nm)")

    if lambda_set is not None:
        laser.wavelength_setpoint = lambda_set

    if background:
        def on_finish():
            plot.redraw()
            plt.show(block=False)
            report()
        return BackgroundTask(record, dt, duration_s=t_meas, result=result,
                              on_finish=on_finish, name='track_wavelength').start()

    t0 = time.monotonic()
    t_next = t0
    try:
        while True:
            t = time.monotonic() - t0
            if t > t_meas:
                break
            record(t)
            # wait until the next reading, on a fixed schedule so it doesn't drift
            t_next += dt
            plot.pause(t_next - time.monotonic())
    except KeyboardInterrupt:
        print("Tracking interrupted, keeping the points taken so far.")

    plot.finish()
    report()
    return result()


# ---------------------------------------------------------------------------
# Running measurements in the background
# ---------------------------------------------------------------------------
_background_tasks = []  # tasks that are running, so they aren't garbage collected


class BackgroundTask:
    """Call step(t) every interval_s seconds on the Qt event loop, so the
    console stays free for other commands while a measurement runs.

    Nothing runs in a separate thread: each step runs between your console
    commands, so a step and a command never talk to the laser or the Red
    Pitaya at the same time. The flip side is that steps pause while a console
    command is running (e.g. during a blocking sweep), and that a slow step
    delays your next command until it finishes, so keep each step short.

    Needs the Qt event loop running in the console, which run_measurements.py
    turns on with %gui qt5. In a plain `python script.py` nothing runs the
    loop, so background tasks never step.

    Example:
        task = BackgroundTask(lambda t: plot.add(t, laser.power), interval_s=0.5,
                              duration_s=60, result=lambda: ...)
        task.start()
        ...                 # console is free here
        task.stop()         # end early
        data = task.result()

    Args:
        step: called as step(t) with t the seconds since start(). Return False
            to end the task.
        interval_s: time between steps (s).
        duration_s: end the task after this long (s); None = until stopped.
        result: optional callable returning the task's data, used by result().
        on_finish: optional callable run once when the task ends for any reason.
        name: shown in messages and in running_tasks().
    """

    def __init__(self, step, interval_s, duration_s=None, result=None,
                 on_finish=None, name='task'):
        from qtpy import QtCore, QtWidgets
        if QtWidgets.QApplication.instance() is None:
            QtWidgets.QApplication([])
        self.step = step
        self.interval_s = interval_s
        self.duration_s = duration_s
        self.name = name
        self._result = result
        self._on_finish = on_finish
        self._busy = False
        self._t0 = None
        self.error = None
        self.timer = QtCore.QTimer()
        self.timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.timer.setInterval(max(1, int(round(interval_s * 1000))))
        self.timer.timeout.connect(self._tick)

    @property
    def running(self):
        return self.timer.isActive()

    def start(self):
        """Start stepping (the first step runs straight away). Returns self."""
        self._t0 = time.monotonic()
        _background_tasks.append(self)
        self.timer.start()
        self._tick()
        return self

    def _tick(self):
        if self._busy or not self.running:  # don't re-enter if a redraw processes events
            return
        self._busy = True
        try:
            t = time.monotonic() - self._t0
            if self.duration_s is not None and t > self.duration_s:
                self.stop()
            elif self.step(t) is False:
                self.stop()
        except Exception as e:
            self.error = e
            print(f"{self.name} stopped by an error: {e!r}")
            self.stop()
        finally:
            self._busy = False

    def stop(self):
        """End the task. Safe to call more than once."""
        if not self.running and self not in _background_tasks:
            return
        self.timer.stop()
        if self in _background_tasks:
            _background_tasks.remove(self)
        print(f"{self.name} finished")
        if self._on_finish is not None:
            self._on_finish()

    def result(self):
        """The task's data so far (None if no result callable was given)."""
        return None if self._result is None else self._result()

    def __repr__(self):
        return f"<BackgroundTask {self.name} {'running' if self.running else 'stopped'}>"


def running_tasks():
    """List the background tasks that are still running."""
    return list(_background_tasks)


def stop_all_tasks():
    """Stop every running background task."""
    for task in list(_background_tasks):
        task.stop()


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


class LivePlot:
    """A plot that updates while a measurement runs, in a loop or in the background.

    In a measurement loop:
        plot = LivePlot(labels=('in1', 'in2'), xlabel='Time (s)', ylabel='Signal (V)')
        for ...:
            plot.add(t, v1, v2)      # one y value per label
            plot.pause(0.1)          # wait, keeping the window responsive
        plot.finish()

    In the background, reading each series from a function of your own; the
    console stays free and the plot keeps updating (see BackgroundTask):
        plot = LivePlot(labels=('in1', 'power'), xlabel='Time (s)', window_s=60)
        task = plot.run_in_background({'in1': lambda: p.rp.sampler.in1,
                                       'power': lambda: laser.power}, interval_s=0.2)
        task.stop()                  # or close the plot window
        data = plot.data()           # time_s plus one array per label

    With live=False nothing is drawn until finish(), and pause() is a plain
    sleep, so a measurement can take the same code path either way.
    Live updates need a Qt plot backend in Spyder
    (Preferences > IPython console > Graphics > Backend: Automatic).
    """

    def __init__(self, labels=('data',), xlabel='', ylabel='', title=None,
                 hlines=None, live=True, fmt='.-', min_redraw_s=0.1, plain_y=False,
                 window_s=None):
        """
        Args:
            labels: one label per data series.
            xlabel, ylabel, title: axis labels and title.
            hlines: optional {label: y} of dashed reference lines (e.g. a setpoint).
            live: redraw during the measurement (True) or only at finish() (False).
            fmt: matplotlib line format for the data.
            min_redraw_s: redraw at most this often (s), so fast loops aren't slowed down.
            plain_y: show full y values instead of an offset (useful for wavelengths).
            window_s: only show the last window_s of x (e.g. seconds) so a long
                running monitor scrolls; all points are still kept in data().
        """
        self.live = live
        self.min_redraw_s = min_redraw_s
        self.window_s = window_s
        self.task = None
        self._last_redraw = 0.0
        self.x = []
        self.y = {label: [] for label in labels}

        self.fig, self.ax = plt.subplots()
        for i, (label, value) in enumerate((hlines or {}).items()):
            self.ax.axhline(value, color=f'C{len(labels) + i}', ls='--', lw=1, label=label)
        self.lines = {label: self.ax.plot([], [], fmt, label=label)[0] for label in labels}
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)
        if plain_y:
            self.ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        if title:
            self.ax.set_title(title)
        self.ax.legend()
        if live:
            plt.show(block=False)

    def add(self, x, *ys):
        """Add one point: an x value and one y value per series."""
        if len(ys) != len(self.y):
            raise ValueError(f"expected {len(self.y)} y values, got {len(ys)}")
        self.x.append(x)
        for values, y in zip(self.y.values(), ys):
            values.append(y)
        if self.live and time.monotonic() - self._last_redraw >= self.min_redraw_s:
            self.redraw()

    def redraw(self):
        """Redraw the plot with all points so far."""
        for label, line in self.lines.items():
            line.set_data(self.x, self.y[label])
        self.ax.relim()
        self.ax.autoscale_view()
        if self.window_s and self.x:
            self._scroll_to_window()
        self.fig.canvas.draw_idle()
        if self.live:
            self.fig.canvas.flush_events()
        self._last_redraw = time.monotonic()

    def _scroll_to_window(self):
        """Show only the last window_s of x, with the y range of the points shown."""
        x1 = self.x[-1]
        x0 = max(self.x[0], x1 - self.window_s)
        i0 = bisect.bisect_left(self.x, x0)
        shown = np.array([v for values in self.y.values() for v in values[i0:]], dtype=float)
        shown = shown[np.isfinite(shown)]
        if x1 > x0:
            self.ax.set_xlim(x0, x1)
        if shown.size:
            lo, hi = shown.min(), shown.max()
            pad = 0.05 * (hi - lo) if hi > lo else 0.05 * abs(hi) or 0.1
            self.ax.set_ylim(lo - pad, hi + pad)

    def pause(self, seconds):
        """Wait, keeping the plot window responsive while live."""
        if self.live:
            plt.pause(max(seconds, 0.001))
        else:
            time.sleep(max(seconds, 0.0))

    def finish(self):
        """Draw all the data and show the final plot. Returns (fig, ax)."""
        self.redraw()
        plt.show()
        return self.fig, self.ax

    def data(self):
        """All points so far: {'time_s': x, <label>: y, ...} as arrays, ready for save_sweep."""
        return dict(time_s=np.array(self.x),
                    **{label: np.array(values) for label, values in self.y.items()})

    def run_in_background(self, sources, interval_s, duration_s=None, name=None):
        """Keep adding points in the background, reading each series from a function.

        Args:
            sources: {label: function} with one entry per label, in the same
                order; each function takes no arguments and returns the value.
            interval_s: time between points (s).
            duration_s: stop after this long (s); None = until stopped.
            name: shown in messages and in running_tasks().

        Returns the BackgroundTask (also stored as plot.task). x is the time in
        seconds since the start. Stop it with task.stop(), stop_all_tasks() or
        by closing the plot window; plot.data() / task.result() give the data.
        """
        sources = dict(sources)
        if list(sources) != list(self.y):
            raise ValueError(f"sources must have the labels {list(self.y)} in that order, "
                             f"got {list(sources)}")
        if self.task is not None and self.task.running:
            raise RuntimeError("this plot is already running in the background")
        self.live = True
        readers = list(sources.values())

        def step(t):
            self.add(t, *(read() for read in readers))

        self.task = BackgroundTask(step, interval_s, duration_s=duration_s, result=self.data,
                                   on_finish=self.redraw,
                                   name=name or f"live plot ({', '.join(self.y)})")
        self.fig.canvas.mpl_connect('close_event', lambda event: self.task.stop())
        plt.show(block=False)
        return self.task.start()


def rp_voltage_sources(p, signals=('in1', 'in2', 'out1', 'out2'), average_s=0.0):
    """Functions reading Red Pitaya voltages, for LivePlot.run_in_background.

    Reads pyrpl's sampler, which gives the present value of a signal straight
    from the FPGA without using the scope, so it doesn't disturb scope
    acquisitions.

    Args:
        p: Pyrpl object.
        signals: any of 'in1', 'in2', 'out1', 'out2' (also 'asg0', 'asg1',
            'pid0', ... - any pyrpl DSP signal).
        average_s: 0 = a single sample per reading; otherwise average each
            reading over this long (s). The console waits that long for each
            point, so keep it small (e.g. 0.01).

    Returns:
        {signal: function} in the order given.
    """
    sampler = p.rp.sampler
    if average_s:
        return {s: (lambda s=s: sampler.stats(s, t=average_s)[0]) for s in signals}
    return {s: (lambda s=s: getattr(sampler, s)) for s in signals}


def monitor_voltages(p, signals=('in1', 'in2', 'out1', 'out2'), interval_s=0.2,
                     duration_s=None, window_s=60.0, average_s=0.0, title='Red Pitaya voltages'):
    """Live plot of Red Pitaya input/output voltages, running in the background.

    Returns the LivePlot; plot.task.stop() (or closing the window) stops it and
    plot.data() gives the recorded voltages. See rp_voltage_sources for the
    signals and average_s.
    """
    plot = LivePlot(labels=tuple(signals), xlabel='Time (s)', ylabel='Voltage (V)',
                    title=title, window_s=window_s)
    plot.run_in_background(rp_voltage_sources(p, signals, average_s=average_s), interval_s,
                           duration_s=duration_s, name='voltage monitor')
    return plot
