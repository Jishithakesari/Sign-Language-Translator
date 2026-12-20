"""Keeps Windows from idle-sleeping while training processes run (SetThreadExecutionState;
no settings are changed). Exits when no file in the watched dirs has changed for 30 min."""
import ctypes, os, sys, time
ES = 0x80000000 | 0x00000001  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
dirs = sys.argv[1:]
def newest():
    t = 0
    for d in dirs:
        for root, _, fs in os.walk(d):
            for f in fs:
                t = max(t, os.path.getmtime(os.path.join(root, f)))
    return t
while time.time() - newest() < 1800:
    ctypes.windll.kernel32.SetThreadExecutionState(ES)
    time.sleep(60)
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
