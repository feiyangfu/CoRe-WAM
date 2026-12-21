import asyncio
from http import HTTPStatus

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .msgpack_numpy import Packer, unpackb


def _health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(HTTPStatus.OK, "OK\n")


class WebsocketPolicyServer:
    def __init__(self, policy, host="127.0.0.1", port=29536):
        self.policy = policy
        self.host = host
        self.port = port
        self.active = None

    def serve_forever(self):
        asyncio.run(self.run())

    async def run(self):
        async with serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
            ping_interval=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, ws):
        # One connection owns the observation and action caches.
        previous, self.active = self.active, ws
        if previous is not None:
            await previous.close(code=1001, reason="New connection")
        packer = Packer()
        try:
            await ws.send(packer.pack({}))
            async for message in ws:
                if self.active is not ws:
                    break
                result = self.policy.infer(unpackb(message))
                await ws.send(packer.pack(result))
        except ConnectionClosed:
            pass
        except Exception as exc:
            await ws.send(f"Inference failed: {exc}")
            await ws.close(code=1011)
            raise
        finally:
            if self.active is ws:
                self.active = None
