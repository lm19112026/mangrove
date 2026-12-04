# Experimental far-layer skips

These opt-in switches omit selected shader pipelines at runtime. They are category skips, not a numeric render-distance control, a lowest-model-LOD setting, or a flat-color mode. All groups are off by default. The aggregate switch supplies defaults for the groups; an explicit per-group `1` or `0` overrides that default. They work in ordinary release builds and do not require `MANGROVE_DIAGNOSTICS=1`.

| Switch | Layers it omits | Notes |
| --- | --- | --- |
| `MANGROVE_SKIP_PROP_SLOD=1` | Prop SLOD and region-tint shader groups | A category label; it does not prove every affected prop is far away. |
| `MANGROVE_SKIP_TERRAIN_SLOD=1` | Terrain SLOD | Omits the selected terrain SLOD pipelines. |
| `MANGROVE_SKIP_GRASS_IMPOSTERS=1` | Grass imposter/SLOD groups | Includes the indexed octahedral SLOD/imposter techniques. |
| `MANGROVE_SKIP_DISTANT_LIGHTS=1` | Distant light, window-emissive, quad-light-emitter and horizon vehicle-light effects | These are lighting layers; this does not remove distant buildings. |
| `MANGROVE_SKIP_PED_SLOD=1` | Pedestrian SLOD groups | These can be used for nearby characters too. |
| `MANGROVE_SKIP_WEAPON_SLOD=1` | Weapon SLOD groups | These can be used for nearby objects too. |
| `MANGROVE_SKIP_RIVER_SLOD=1` | River SLOD groups | This group targets river water SLOD. |
| `MANGROVE_SKIP_FAR_LAYERS=1` | Defaults all seven group switches to on | An explicit per-group `=0` opts that group back in; explicit `=1` enables it. Unset or invalid per-group values inherit the aggregate value. |

For example, to omit just prop SLOD and grass imposters for one run on macOS:

```sh
MANGROVE_SKIP_PROP_SLOD=1 MANGROVE_SKIP_GRASS_IMPOSTERS=1 \
  tools/macos/mangrove.sh run '/Volumes/Users/Max/Desktop/GTA/game_scarlett_master.exe' --console series-s --execute
```

The runtime reads the actual title `shaders.rpf` outside this repository and derives full BLAKE3 container hashes from its SGD5 records before the game starts. A missing or invalid archive produces a startup error before the game is launched. Hash lists and other derived archive data are runtime-generated and are not committed to the repository. All groups are off by default, including on memory-limited configurations; `MANGROVE_SET=16gb` does not enable them.

The switches match shader containers by content hash. A normal runtime pipeline that contains a selected shader is omitted, even if it is used outside the effect group that supplied the candidate hash. If a shader is also referenced by an unselected effect, the runtime protects it from skipping; it checks content aliases too and reports retained shared shaders in its startup statistics. As a result, a selected group may not disappear completely. The switches do not filter draws by distance. The effect groups are based on names and archive references, not a verified list of objects that are always far away. `DistantObjects` covers lights and emissive effects; pedestrian and weapon SLOD can be used nearby.

For example, the aggregate can enable every group while leaving pedestrian and weapon SLOD available:

```sh
MANGROVE_SKIP_FAR_LAYERS=1 MANGROVE_SKIP_PED_SLOD=0 MANGROVE_SKIP_WEAPON_SLOD=0 \
  tools/macos/mangrove.sh run '/Volumes/Users/Max/Desktop/GTA/game_scarlett_master.exe' --console series-s --execute
```

The archive must still be opened and indexed at startup. These switches can reduce Mangrove host translation and pipeline creation for matched pipelines; they do not promise lower frame time or a particular memory reduction, and title-side shader loading or source-container memory may remain. No game-performance validation is claimed here.

Offline `warm`, pipeline prebuild, translate, and replay/retranslation commands reject enabled far-layer switches rather than silently bypassing them. Use a normal game run with the requested groups enabled. Commands that only inspect or list shader data are unaffected.

The older `MANGROVE_SKIP_PIPELINES` switch remains a manual diagnostics-build option for specific 16-character shader hashes. The new category switches are separate and work in ordinary release builds. See [the full switch reference](macos.md#optional-far-layer-skips).
