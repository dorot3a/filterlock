# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 13:25:03 2026

@author: tea
"""

# in Spyder/IPython, let the console run the Qt event loop so the GUI stays responsive
try:
    get_ipython().run_line_magic('gui', 'qt5')
    in_ipython = True
except NameError:
    in_ipython = False

# import pyrpl library
import pyrpl
from pyrpl import Pyrpl, logging

# create a Pyrpl object and store the configuration in a file 'example_filename.yml'
# by default, the parameter 'gui' is set to True
p = Pyrpl(config='lockbox1')

#asg 0 used for pzt sweep
asg0 = p.asg0

asg0.output_direct = 'out1'
asg0.setup(waveform='ramp',
          frequency=5,
          amplitude=0.85,
          offset=0,
          trigger_source='immediately')


#asg 1 used for phase control
asg1 = p.asg1

asg1.output_direct = 'out2'
asg1.setup(waveform='dc',
          frequency=0,
          amplitude=0,
          offset=0,
          trigger_source='immediately')

#record error signal scaling with phase



# from a plain terminal, nothing else runs the event loop, so run it here until the window closes
if not in_ipython:
    pyrpl.APP.exec_()
