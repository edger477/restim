import json

from PySide6 import QtNetwork
from PySide6.QtCore import Signal, QObject
from PySide6.QtWebSockets import QWebSocket


class WebsocketButtonHandler(QObject):
    """
    Reports presses of the button on the FOC-Stim. Send only, incoming messages are ignored.
    """
    def __init__(self, websocket: QWebSocket):
        super().__init__()
        self.websocket = websocket
        self.websocket.disconnected.connect(self.disconnected)

    def transmit_button_data(self, pressed: bool):
        self.websocket.sendTextMessage(json.dumps({'pressed': pressed}))

    def is_connected(self):
        return self.websocket.state() != QtNetwork.QAbstractSocket.SocketState.UnconnectedState

    disconnected = Signal()
