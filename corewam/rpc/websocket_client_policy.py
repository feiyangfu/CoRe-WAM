import time

from websockets.sync.client import connect

from .msgpack_numpy import Packer, unpackb


class WebsocketClientPolicy:
    def __init__(self, host="127.0.0.1", port=29536):
        self._packer = Packer()
        while True:
            try:
                self._ws = connect(
                    f"ws://{host}:{port}",
                    compression=None,
                    max_size=None,
                    ping_interval=None,
                )
                break
            except ConnectionRefusedError:
                time.sleep(2)
        self.metadata = unpackb(self._ws.recv())

    def infer(self, obs):
        self._ws.send(self._packer.pack(obs))
        result = self._ws.recv()
        if isinstance(result, str):
            raise TypeError(result)
        return unpackb(result)
