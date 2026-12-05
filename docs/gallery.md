# What testers have seen

Screenshots and videos from Mac runs of the game. The newest are at the top, and the older ones follow. They are kept here rather than in the README so the README loads quickly. Each one is the game window only, from the player's own copy of the game, and none of them is stored in this repository.

## M5 Max, 3 December 2026

One play session on a 128 GB MacBook Pro M5 Max, on Mangrove's play line of 3 December (on main since 5 December, with its speed switches on) and its own D3D12 on Metal. The game rendered at 2560x1440 and MetalFX upscaled it to 3840x2160, with frame generation ×2. Each line gives the frame rate the game window showed when the screenshot was taken: rendered fps first, then fps shown with frame generation. The frame times are charted in the README, under [Measured on an M5 Max](../README.md#measured-on-an-m5-max).

- An indoor cutscene in the prison, 11 fps (21 shown), 95.2 ms a frame, 1,572 draws. Face, skin and hair are lit correctly.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/224129.jpg" width="480" alt="Close-up of a woman in an orange prison top in a sunlit room" loading="lazy">

- "CHAPTER I" over the ocean, 5 fps (10 shown), 202 ms a frame, 1,856 draws. Water and clouds are right, but a band along the horizon is black, a known bug with `MANGROVE_RAY_SKIP=resolve`.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/224229.jpg" width="480" alt="The chapter title over the ocean seen from the air, with a black band along the horizon" loading="lazy">

- A cutscene on the boat, 4 fps (9 shown), 228 ms a frame, 2,973 draws, past frame 1,300 with no freeze.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/224330.jpg" width="480" alt="A bearded man in a backwards cap on a boat, with mangroves and storm clouds behind him" loading="lazy">

- A boat ride towards the bridge, 7 fps (15 shown), 137 ms a frame, 3,634 draws. Some leaves at the shore show bright green spots, a known bug with `MANGROVE_RAY_SKIP=resolve`.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/224531.jpg" width="480" alt="A man in a cap at the bow of a boat looks at a long bridge across green water" loading="lazy">

- The same boat ride with the boat lit, 5 fps (11 shown), 185 ms a frame, 4,208 draws.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/224632.jpg" width="480" alt="A motorboat heads for a long bridge under a bright sky, with a mission hint on screen" loading="lazy">

- Under the bridge, 4 fps (8 shown), 241 ms a frame, 5,331 draws. The frame time rises with the draws.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/224732.jpg" width="480" alt="A motorboat passes under a concrete bridge in bright sun" loading="lazy">

- Open water, heading for a sailing boat, 5 fps (9 shown), 213 ms a frame, 4,658 draws.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/224833.jpg" width="480" alt="A motorboat on open turquoise water with islands and a sailing boat ahead" loading="lazy">

- Heading for the town, 6 fps (12 shown), 162 ms a frame, 4,779 draws. A rectangle shows in the water with its edges at about 92 % of the height and the width, and the minimap has a matching one, a known bug.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/224934.jpg" width="480" alt="A motorboat crosses turquoise water towards the town; the waves and the minimap show a rectangular edge at the lower right" loading="lazy">

- Earlier the same day, before that evening's tile and lighting fixes: 3 fps, 341 ms a frame, 6,906 draws, with black 16x16 tiles over the plants and the house and white steps on the figure.

  <img src="https://github.com/lm19112026/mangrove/releases/download/screenshots-2026-12-03/202555.jpg" width="480" alt="A man with binoculars looks over bushes towards a house under a storm sky, with black square tiles over the plants and the house" loading="lazy">

## Testers of VIctory for macOS, 25 to 30 November 2026

These were posted in the issues of VIctory for macOS, the project Mangrove was forked from. Its tracker is no longer online.

- Driving a pickup truck through town in the open world, 1 fps (986 ms a frame, 10,064 draws) on Animacustoms's 32 GB M1 Max, main, 30 November 2026 (#662).

  <img src="https://github.com/user-attachments/assets/6aaefdbd-88fb-42c2-a9eb-2b19b298af6c" width="480" alt="Jason drives a pickup truck through town on an M1 Max under Mangrove" loading="lazy">

- A dockside house with a boat tip on screen, 1 fps (1,011 ms a frame, 10,639 draws) on Animacustoms's 32 GB M1 Max, main, 30 November 2026 (#662).

  <img src="https://github.com/user-attachments/assets/33660478-f610-4357-94e2-4d58db587885" width="480" alt="A dockside house by the water on an M1 Max under Mangrove" loading="lazy">

- The cell with depth of field and glass drawn, Series S with `MANGROVE_AMBIENT=estimate`, 2 fps (573 ms a frame), main `64ade10` on Animacustoms's 32 GB M1 Max, 28 and 29 November 2026 (#662).

  <img src="https://github.com/user-attachments/assets/e81f3e3f-6872-4001-b5ab-5e4ae641659f" width="480" alt="The prison cell with depth of field on an M1 Max under Mangrove" loading="lazy">

- Running from the police across rooftops in the low sun, 1 fps, main `64ade10` on Animacustoms's 32 GB M1 Max, 28 and 29 November 2026 (#662).

  <img src="https://github.com/user-attachments/assets/e85d95af-897b-475b-bfbc-2d5ea046868b" width="480" alt="A rooftop chase in low sunlight on an M1 Max under Mangrove" loading="lazy">

- Open water under a bridge with sun glare, main on Animacustoms's 32 GB M1 Max, 28 and 29 November 2026 (#662).

  <img src="https://github.com/user-attachments/assets/d8afe5d8-0a5d-486d-960a-793785ac9628" width="480" alt="Open water and a bridge on an M1 Max under Mangrove" loading="lazy">

- The airboat chase with spray, 1 fps (742.8 ms a frame), main on Animacustoms's 32 GB M1 Max, 28 and 29 November 2026 (#662).

  <img src="https://github.com/user-attachments/assets/1d8942bf-3622-47b7-8e6a-8927917bdfd8" width="480" alt="The airboat chase with spray on an M1 Max under Mangrove" loading="lazy">

- [Video](https://github.com/user-attachments/assets/37e042d7-238b-4a75-b4ef-aef3f9eeecb8): hackgods's M5 Pro (64 GB), Series X, 27 November 2026, sped up about 10 times. The player walks around the opening cell, gets the "Approach a cellmate" prompt and then follows the prison guard to the door, at about 2.2 fps in this capture build (#513).

- [Video](https://github.com/user-attachments/assets/d878a14c-4266-4ffb-bdc9-aa4dd89408b4): Zeyphers's M1 Max (32 GB, macOS 15.7.3), Series X, 27 November 2026, sped up about 30 times. The prologue cell with the player in control, with white flashes, ghosting and grey skin still visible (#513).

- [Video](https://github.com/user-attachments/assets/7abab2d1-2abd-4e90-92a4-a20fcd30dddf): cirddan's 16 GB M5, Series S at 1280x720, 27 November 2026, sped up 4 times, on main `d1609d9` with #610 (#513).

- [Video](https://github.com/user-attachments/assets/cfa02500-354e-4831-b52f-b37975278448): gdemontalivet's M5 Max (128 GB), 27 November 2026 (#513).

- The prologue cell with the player in control on Zeyphers's M1 Max, about 1 s per frame and 4,900 draws per frame, with `MANGROVE_BARRIER_AFTER_CAP=1`, 27 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/6c2a6454-77d7-467f-927c-be68291e4302" width="480" alt="The prologue cell with the player in control on an M1 Max under Mangrove" loading="lazy">

- The same cell at full size. The yard outside the window is blotchy where shaders still do not translate (#50).

  <img src="https://github.com/user-attachments/assets/3d7b360c-dfc3-4e48-b26f-b48bca89ed11" width="480" alt="The prologue cell and a blotchy yard on an M1 Max under Mangrove" loading="lazy">

- One of the washed-out frames on the same M1 Max, with a white wedge over the wall and the bunk (#50).

  <img src="https://github.com/user-attachments/assets/c322d88b-e6d3-462e-92b3-27002de36414" width="480" alt="A washed-out frame with a white wedge in the prologue cell on an M1 Max" loading="lazy">

- A lit night street with a police car on ducks-c's 16 GB M1 Pro, Series S at 1920x1080, main `d1609d9`, 27 November 2026 (#632).

  <img src="https://github.com/user-attachments/assets/7b15e834-2405-4223-827d-6e8b3257a324" width="480" alt="A lit night street with a police car on an M1 Pro under Mangrove" loading="lazy">

- Buildings in the same run (#632).

  <img src="https://github.com/user-attachments/assets/bf494cf6-5668-4b3b-9df4-052ded82d408" width="480" alt="City buildings on an M1 Pro under Mangrove" loading="lazy">

- Daylight outdoors with foliage and the HUD bar, the same run, before a Rosetta hang about 28 minutes in (#632).

  <img src="https://github.com/user-attachments/assets/67dd3f4c-3b41-44ff-a0b2-d1d5cb8719aa" width="480" alt="Daylight foliage and the HUD bar on an M1 Pro under Mangrove" loading="lazy">

- Gameplay prompts on screen on the same M1 Pro in a later run, 28 November 2026 (#632).

  <img src="https://github.com/user-attachments/assets/c653c323-936a-413a-998c-e6871f5952f1" width="480" alt="Gameplay prompts on screen on an M1 Pro under Mangrove" loading="lazy">

- Animacustoms's M1 Max (32 GB) on main `4396e31` with `MANGROVE_SET=16gb` and an 8 GB GPU budget, at about 6 fps, 28 November 2026 (#662).

  <img src="https://github.com/user-attachments/assets/94af81b9-97e3-49fb-9de2-8883a25cf78a" width="480" alt="The game world on an M1 Max with the 16gb switch set under Mangrove" loading="lazy">

  <img src="https://github.com/user-attachments/assets/86338e07-2fe1-405b-b2f8-00752d181858" width="480" alt="A second view of the game world on the same M1 Max" loading="lazy">

- The title screen on jjlange's M3 Max, 25 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/a05ca6bd-2427-4035-8d35-942e797f3307" width="480" alt="The game's title screen on an M3 Max under Mangrove" loading="lazy">

- The game world on jjlange's M3 Max, 25 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/7b1d3b68-3a27-46ca-ac46-10dde3156aee" width="480" alt="The game world on screen on an M3 Max under Mangrove" loading="lazy">

- The game world on jjlange's M3 Max on current main, after the freeze and speed fixes, 25 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/f68a0cf3-bebc-4b12-a830-057983deb2cc" width="480" alt="The game world on an M3 Max under Mangrove, after the speed changes" loading="lazy">

- [Video](https://github.com/user-attachments/assets/ea9413fa-f523-4a2e-af94-b00da1f004de): Seven minutes from launch on jgrizon's M5 Pro (24 GB), current main, 25 November 2026 (#65).

- Loading artwork on LakshanSivakumar's M5 Pro, 25 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/3d324ff6-05e0-42f4-9793-297da0475bc0" width="480" alt="The game's loading artwork on an M5 Pro under Mangrove" loading="lazy">

- The game world on LakshanSivakumar's M5 Pro at 0.1 fps, 25 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/5ce34eca-cc47-4934-ad67-b999324ee791" width="480" alt="The game world, a city skyline at night, on an M5 Pro under Mangrove" loading="lazy">

- [Video](https://github.com/user-attachments/assets/61b2b07c-5401-44bd-8fbe-829acec5903f): Current main loading into the world without freezing on LakshanSivakumar's M5 Pro, at 0.2 fps, 25 November 2026 (#50).

- The prologue yard on cocobailey's M2 Pro on main `b6dd0b1` with fault tracking, 26 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/02bc86ef-2b66-4b39-91de-4d8d398833d6" width="480" alt="The prologue yard of the game on an M2 Pro under Mangrove" loading="lazy">

- The fence and guard tower in the same run (#50).

  <img src="https://github.com/user-attachments/assets/bb1dab6d-d7a2-4d5a-8025-ecc4fca1cfc0" width="480" alt="The fence and a guard tower in the prologue yard on an M2 Pro" loading="lazy">

- The same spot a day earlier on main `485b230`: red and neon smears, with stale layers at the sides (#50).

  <img src="https://github.com/user-attachments/assets/d2323d6e-e643-4a48-b353-33285e5290ee" width="480" alt="The prologue yard on an M2 Pro before the fixes, with red and neon smears" loading="lazy">

- The first gameplay prompt, "Move around / Move the camera", on cocobailey's M2 Pro, about 2 s per frame, 25 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/24f8c857-2494-4239-b7a9-06b60e9f58d6" width="480" alt="The game's first gameplay prompt on an M2 Pro under Mangrove" loading="lazy">

- The camera turned left after holding a key on the keyboard stand-in pad, the same run (#50).

  <img src="https://github.com/user-attachments/assets/45c76c28-ea66-4a4d-ba7b-819a8e936f7d" width="480" alt="The game camera turned left on an M2 Pro under Mangrove" loading="lazy">

- The title card "Vice City, two years ago" on jjlange's M3 Max, first run with no variables set, 25 November 2026 (#50).

  <img src="https://github.com/user-attachments/assets/482a101c-e375-4e35-b5a3-dfc3bd8faf30" width="480" alt="The game's Vice City, two years ago title card on an M3 Max under Mangrove" loading="lazy">

- [Video](https://github.com/user-attachments/assets/cfd769c0-5ade-412a-8f5c-766e3e521615): From launch to the freeze on LakshanSivakumar's M5 Pro (48 GB), 25 November 2026 (#65).





