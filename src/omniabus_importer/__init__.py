"""OmniaBus importer: turns open geodata into OmniaBus world tiles.

All functionality lives in this library; the CLI (and a future GUI) are thin
front ends that call it. Library code never prints or exits — it returns data
and raises exceptions, so any front end can present results its own way.
"""

__version__ = "0.0.1"
