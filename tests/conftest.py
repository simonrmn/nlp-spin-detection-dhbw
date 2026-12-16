import os

# The tests cover approach 1 by default and pass task="spin" explicitly where needed,
# so an exported SPIN_TASK in the shell must not change the module defaults.
os.environ.pop("SPIN_TASK", None)
