import json

from PySide6 import QtNetwork
from PySide6.QtCore import Signal, QObject
from PySide6.QtWebSockets import QWebSocket


class WebsocketStimulationHandler(QObject):
    """
    Reports the signal parameters as sent to the FOC-Stim, and in separate messages
    {"measured": {...}} what the device reports back: current, power and skin resistance.
    Send only, incoming messages are ignored.
    """
    def __init__(self, websocket: QWebSocket):
        super().__init__()
        self.websocket = websocket
        self.websocket.disconnected.connect(self.disconnected)

    def transmit_stimulation_data(self, data: dict):
        self.websocket.sendTextMessage(json.dumps(data))

    def is_connected(self):
        return self.websocket.state() != QtNetwork.QAbstractSocket.SocketState.UnconnectedState

    disconnected = Signal()
