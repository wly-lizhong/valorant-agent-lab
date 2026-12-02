"""Existing eight-column engine protocol; no dependency on a learning framework.

This order matches AgentBridge.Human and AgentSession, not the CS:GO head order.
Strafe 1 is LEFT (A), 2 is RIGHT (D); forward 1 is W, 2 is S.
"""
ACTION_NAMES = ("forward", "strafe", "movement_mode", "yaw", "pitch", "jump", "fire", "reload")
ACTION_SIZES = (3, 3, 3, 9, 9, 2, 2, 2)
NOOP = (0, 0, 0, 4, 4, 0, 0, 0)
JUMP, FIRE, RELOAD = 5, 6, 7
