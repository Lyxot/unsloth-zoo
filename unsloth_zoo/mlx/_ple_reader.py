# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A single outstanding batch of mapped PLE rows, independent of the graph builder's GIL."""

import fcntl
import json
import mmap
import socket
import struct
import subprocess
import sys
import threading
import weakref


def _receive(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return data


def _serve(sock):
    size, = struct.unpack("I", _receive(sock, 4))
    tables = json.loads(_receive(sock, size))
    files = {fd: mmap.mmap(fd, 0, access = mmap.ACCESS_READ) for fd in {f for table in tables for f, _, _ in table}}
    span = struct.Struct("qi4x")
    advise = getattr(fcntl, "F_RDADVISE", 44)
    while batch := sock.recv(1):
        rows = list(struct.iter_unpack("qq", _receive(sock, batch[0] * 16)))
        ranges = [(fd, offset + width * row, width) for shard, row in rows for fd, offset, width in tables[shard]]
        for fd, offset, width in ranges:
            fcntl.fcntl(fd, advise, span.pack(offset, width))
        sock.sendall(b"".join(files[fd][offset:offset + width] for fd, offset, width in ranges))


def _stop(sock, process):
    sock.close()
    try:
        process.wait(timeout = 1)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class RowReader:
    def __init__(self):
        self.lock = threading.Lock()
        self.sock = None
        self.disabled = False

    def _start(self, tables):
        fields = [[(field.fd if i else table.cached_fd, field.offset, field.row_bytes)
                   for i, field in enumerate(table.fields)] for table in tables]
        fds = {fd for table in fields for fd, _, _ in table}
        info = json.dumps(fields).encode()
        parent, child = socket.socketpair()
        try:
            with child:
                process = subprocess.Popen([sys.executable, "-I", "-S", __file__, str(child.fileno())],
                                           pass_fds = (*fds, child.fileno()), stdin = subprocess.DEVNULL)
        except BaseException:
            parent.close()
            raise
        self.close = weakref.finalize(self, _stop, parent, process)
        self.sock = parent
        parent.settimeout(5)
        parent.sendall(struct.pack("I", len(info)) + info)

    def _release(self, complete):
        # A partial message would shift every subsequent reply, even after an interrupt.
        try:
            if not complete:
                self.disabled = True
                if self.sock is not None:
                    self.close()
        finally:
            self.lock.release()

    def submit(self, tables, pairs):
        if self.disabled or not self.lock.acquire(blocking = False):
            return False
        sent = False
        try:
            if self.disabled:
                return False
            if self.sock is None:
                self._start(tables)
            self.sock.sendall(bytes([len(pairs)]) + pairs.tobytes())
            sent = True
            return True
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        finally:
            if not sent:
                self._release(False)

    def receive(self, size):
        data = None
        try:
            data = _receive(self.sock, size)
            return data
        except (OSError, EOFError):
            return None
        finally:
            self._release(data is not None)


if __name__ == "__main__":
    with socket.socket(fileno = int(sys.argv[1])) as channel:
        try:
            _serve(channel)
        except (EOFError, OSError):
            pass  # The host retries on EOF.
