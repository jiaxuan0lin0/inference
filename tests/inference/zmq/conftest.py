"""The tests' own ports, taken before any module reads the defaults: a server may be running on the same machine."""

import socket

from inference.zmq_io import protocol

_NAMES = ("STATE_PORT", "ARM_PORT", "HAND_PORT", "DIAGNOSTICS_PORT", "CONTROL_PORT")
_sockets = [socket.socket() for _ in _NAMES]
for _name, _socket in zip(_NAMES, _sockets):
    _socket.bind(("127.0.0.1", 0))
    setattr(protocol, _name, _socket.getsockname()[1])
for _socket in _sockets:
    _socket.close()
