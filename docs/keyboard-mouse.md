# Keyboard and mouse

Tarpon can play the title with a keyboard and a mouse. It is off by default. With the switch unset, input behaves exactly as before.

**Status:** it has not been played in the title yet. The key logic and the host plumbing are covered by tests (see the end of this page), but nobody has tried it in a running game.

## Switching it on

Set `TARPON_KBM=1` for the run. Tarpon then writes a commented `controls.ini` next to the settings file (`TARPON_CONFIG`, else `./tarpon.toml`) the first time, and reads it again whenever it changes. A line that is wrong is logged and skipped, and the defaults stay.

The keyboard and the mouse act as a game pad. If a real pad is connected, the keys and the mouse are added to its first reading. If none is connected, they are the pad. `TARPON_KBM=0` (or unset) is off.

The switch stays off when `TARPON_KEYS` or `TARPON_KEYS_FILE` is set, so scripted unattended runs are not changed.

## Controls

Keys are named by physical position on a US board (`KeyZ` is the Y cap on a German board), so the layout works the same on both.

| Key | On foot |
| --- | --- |
| W A S D | move |
| Mouse | right stick (camera) while the window has the mouse |
| Left button, right button | fire, aim |
| Middle button | melee |
| Left Shift, Left Ctrl, Space | sprint, crouch, jump |
| R, E, F, G | reload, interact, enter vehicle, throw |
| Q, X, C, V | cover, change shoulder, look behind, change camera |
| Tab, M, Esc | weapon wheel, map, pause |
| Enter, Backspace, arrows | accept, back, d-pad |

In a vehicle: W throttle, S brake and reverse, A and D steer, Space handbrake, Left Shift holds the throttle at half, N horn, H lights, R radio, F leave, T detach.

In menus: arrows or W A S D and the mouse wheel to move, Enter or left button to accept, Backspace or right button to go back, Q and E for the shoulder buttons, Z and X for the triggers.

Keys that always work: **F5** or **Esc** gives the mouse back (click into the window to take it again), **F6** cycles the layout (auto, on foot, vehicle, menu), **F10** opens Tarpon's menu and frees the mouse while it is open. The mouse is also given back when the window loses focus, when the title stops reading input for 3 seconds, and when the run ends.

## The controls file

`controls.ini` has one section per layout (`[on_foot]`, `[vehicle]`, `[menu]`) with `action = key, key`. `none` unbinds, `sc:0x15` is a scan code, `Mouse1` to `Mouse3` and `WheelUp`/`WheelDown` are mouse inputs. A key goes to one action in a section. `[general] scheme = alternate` puts sprint on the left stick click and jump on A. `[mouse]` sets the push factors while aiming and in a vehicle, `invert_y`, and the counts per second that push the stick fully. `[ramps]` sets how fast steering and throttle rise and fall.

## Limits

- Tarpon does not know yet whether the player is on foot or in a vehicle, so the layout is "on foot" until **F6** is pressed. Press F6 once in a vehicle and again to go back.
- The mouse drives the right stick. It does not turn the camera directly, so the feel is that of a stick with a ramp, not of a mouse.
- There are no mouse fire or aim buttons in the vehicle layout.
- No layouts exist yet for aircraft, motorcycle lean or the parachute. Actions for pitch and look exist (`pitch_up`, `pitch_down`, `look_left`, `look_right`, `look_up`, `look_down`) but no key is bound to them. They can be bound in `controls.ini`.
- The whole thing has not been played.

## Tests

`cargo test -p tarpon-core --lib kbm` runs the key tables, the file parser, the ramps, the mouse accounting and the engine (focus, capture, layouts, the blocked-key rule). The host part in `tarpon-hle` (stand-in pad, joining a connected pad, German and US keys, focus loss, the stuck-poll release) has Wine tests: `cargo test -p tarpon-hle --lib --target x86_64-pc-windows-gnullvm`, run under Wine with `tools/macos/test-wine.sh`.
