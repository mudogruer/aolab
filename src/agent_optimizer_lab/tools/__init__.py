"""Provider-agnostic tool contracts for offline H004 experiments.

Import concrete modules directly. ``http_transport.make_live_transport``
refuses a benchmark connection. ``make_acquisition_transport`` builds the
pinned path only when ``acquire`` is true. Importing this package does not
open a socket.
"""
