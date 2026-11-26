# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime registration of extra gamepad mappings for the Omniverse GLFW windowing plugin.

Omniverse Kit uses a GLFW build with a fixed SDL gamepad mapping database. On Linux, joysticks whose GUID is not
in that database are ignored with the warning ``Joystick with unknown remapping detected (will be ignored)``
(e.g. the Xbox Series X|S controller with newer firmware). This module injects additional mappings into the
already-loaded plugin and re-announces affected joysticks so that Kit registers them as gamepads.

Extra mappings can be supplied through the standard ``SDL_GAMECONTROLLERCONFIG`` environment variable
(newline-separated SDL mapping strings).
"""

from __future__ import annotations

import ctypes
import os
import sys

import carb

EXTRA_GAMEPAD_MAPPINGS: tuple[str, ...] = (
    # Microsoft Xbox Series S|X Controller (USB, xpad driver, firmware 0x0509)
    "030000005e040000120b000009050000,Xbox Series X Controller,a:b0,b:b1,x:b2,y:b3,back:b6,guide:b8,start:b7,"
    "leftstick:b9,rightstick:b10,leftshoulder:b4,rightshoulder:b5,dpup:h0.1,dpdown:h0.4,dpleft:h0.8,dpright:h0.2,"
    "leftx:a0,lefty:a1,rightx:a3,righty:a4,lefttrigger:a2,righttrigger:a5,platform:Linux,",
)

# Internal layout of the GLFW 3.4 library state bundled in ``carb.windowing-glfw``. These are validated at runtime
# against the public API before being used.
_GLFW_JOYSTICK_COUNT = 16
_GLFW_JOYSTICKS_OFFSET = 0x408
_GLFW_JOYSTICK_SIZE = 0x2018
_GLFW_JOYSTICK_NAME_OFFSET = 0x34
_GLFW_CONNECTED = 0x40001

_registered = False


def register_gamepad_mappings() -> None:
    """Register extra gamepad mappings with the Omniverse GLFW plugin.

    This is a no-op on non-Linux platforms, when the GLFW plugin is not loaded (e.g. headless mode),
    or if it has already been called.
    """
    global _registered
    if _registered or not sys.platform.startswith("linux"):
        return
    _registered = True
    try:
        _register_gamepad_mappings()
    except Exception as e:
        carb.log_warn(f"Failed to register extra gamepad mappings: {e}")


def _register_gamepad_mappings():
    lib_path = None
    with open("/proc/self/maps") as f:
        for line in f:
            if "libcarb.windowing-glfw" in line:
                lib_path = line.split()[-1]
                break
    if lib_path is None:
        return
    lib = ctypes.CDLL(lib_path, mode=os.RTLD_NOLOAD)
    lib.glfwGetJoystickGUID.argtypes = [ctypes.c_int]
    lib.glfwGetJoystickGUID.restype = ctypes.c_char_p
    lib.glfwGetJoystickName.argtypes = [ctypes.c_int]
    lib.glfwGetJoystickName.restype = ctypes.c_void_p
    lib.glfwJoystickIsGamepad.argtypes = [ctypes.c_int]
    lib.glfwJoystickIsGamepad.restype = ctypes.c_int
    lib.glfwUpdateGamepadMappings.argtypes = [ctypes.c_char_p]
    lib.glfwUpdateGamepadMappings.restype = ctypes.c_int
    lib._glfwInputJoystick.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib._glfwInputJoystick.restype = None

    mappings = list(EXTRA_GAMEPAD_MAPPINGS)
    mappings += [m.strip() for m in os.environ.get("SDL_GAMECONTROLLERCONFIG", "").splitlines() if m.strip()]
    guids = {m.split(",", 1)[0].encode() for m in mappings}

    # joysticks that Kit ignored because no mapping was known for them
    unmapped = [
        jid
        for jid in range(_GLFW_JOYSTICK_COUNT)
        if lib.glfwGetJoystickGUID(jid) in guids and not lib.glfwJoystickIsGamepad(jid)
    ]
    if not lib.glfwUpdateGamepadMappings("\n".join(mappings).encode()):
        carb.log_warn("GLFW rejected the extra gamepad mappings.")
        return

    joysticks = ctypes.addressof(ctypes.c_int.in_dll(lib, "_glfw")) + _GLFW_JOYSTICKS_OFFSET
    for jid in unmapped:
        if not lib.glfwJoystickIsGamepad(jid):
            continue
        js = joysticks + jid * _GLFW_JOYSTICK_SIZE
        if lib.glfwGetJoystickName(jid) != js + _GLFW_JOYSTICK_NAME_OFFSET:
            carb.log_warn("Unexpected GLFW joystick layout; cannot register newly mapped gamepads.")
            return
        # re-announce the joystick so that Kit registers it as a gamepad
        lib._glfwInputJoystick(js, _GLFW_CONNECTED)
        carb.log_info(f"Registered gamepad mapping for joystick {jid}: {lib.glfwGetJoystickGUID(jid).decode()}")
