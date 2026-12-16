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
import struct
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from nkt_basik.dll.NKTP_DLL import registerRead
from nkt_basik.dll.register_enums import PARAMSET_OFFSET, RegLoc
from rp_nkt_functions import *

LASER_PORT = "COM6"
LASER_DEV_ID = 1

laser = connect_laser()

print(f"Name: {laser.name}")
print(f"Wavelength: {laser.wavelength:.4f} nm")
print(f"Frequency: {laser.frequency:.4f} GHz")

laser.mode = LaserMode.POWER
laser.emission = True

# sweep settings
OFFSET_LIMITS_PM = (-200 , 0)      # (min, max) offset in pm, e.g. (-500.0, 500.0); None = use the laser's reported limits
OFFSET_STEP_PM = 2.0        # wavelength step size (pm)
SETTLE_TOL_PM = 1.0          # step is settled when readout is within this of the setpoint (pm)
STABLE_PM = 0.5              # ...or when the readout moves less than this (pm)
STABLE_WINDOW_S = 10.0        # ...over this long (s), i.e. the laser has stopped moving
SETTLE_TIMEOUT_S = 30.0      # give up waiting for a step to settle after this long (s)
FIRST_STEP_TIMEOUT_S = 120.0 # longer wait for the jump to the start of the sweep (s)
EXTRA_SETTLE_S = 0.5         # extra dwell after the readout settles (s)
SCOPE_TIMEOUT_S = 5.0        # give up on a scope acquisition after this long (s)
SAVE_TRACES = False          # also store every full scope trace in the output file

# Red Pitaya scope settings, one acquisition per wavelength point
scope = p.rp.scope
scope.input1 = 'in1'
scope.input2 = 'in2'
scope.trigger_source = 'immediately'
scope.average = True
scope.trace_average = 10
scope.duration = 0.01        # s; rounded by pyrpl to the nearest allowed value

#set wavelength offset 
laser.wavelength_offset = 1550.00

# Example: step out2 from -1 to 1 V with asg1 and record in1/in2
vsweep = sweep_output_voltage(scope, p.rp.asg1, -1.0, 1.0, n_points=201, output='out1')
np.savez(f"voltagescan_{datetime.now():%Y%m%d_%H%M%S}.npz", **vsweep)
fig, ax = plt.subplots()
ax.errorbar(vsweep['voltage_V'], vsweep['in1_mean'], yerr=vsweep['in1_std'], fmt='.-', label='in1')
ax.errorbar(vsweep['voltage_V'], vsweep['in2_mean'], yerr=vsweep['in2_std'], fmt='.-', label='in2')
ax.set_xlabel('Output voltage (V)')
ax.set_ylabel('Signal (V)')
ax.legend()
plt.show()

# =============================================================================
# sweep = sweep_wavelength(laser, scope)
# laser.emission = False
# filename = f"filterscan_{datetime.now():%Y%m%d_%H%M%S}.txt"
# np.savez(filename, **sweep)
# print(f"Saved sweep to {filename}")
# 
# fig, ax = plt.subplots()
# ax.scatter(sweep['wavelength_nm'], sweep['in1_mean'],  label='Refl')
# ax.scatter(sweep['wavelength_nm'], sweep['in2_mean'],  label='Trans')
# ax.set_xlabel('Wavelength (nm)')
# ax.set_ylabel('Signal (V)')
# ax.ticklabel_format(style='plain', useOffset=False)
# ax.legend()
# ax.set_title('Exail bragg filter scan')
# plt.show()
# 
# =============================================================================
