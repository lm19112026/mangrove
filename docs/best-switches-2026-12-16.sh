#!/bin/sh
# Switch set of 16 December 2026 (MacBook Pro M5 Max, 128 GB, macOS 27.3, High Power Mode).
# The switches the measurements of that day ran with, without any diagnostic or counter:
# native 4K (no upscaling), the title's settings raised, full ray tracing on our own Metal path,
# frame generation on. About 169 ms per rendered frame (5.9 fps) in the heavy scene; not playable.
# The same list as tools/macos/sets/m5max.txt (TARPON_SET=m5max); use one of the two.
# Needs the Wine built by tools/macos/build-crossover-wine.sh with all patches in tools/macos/patches,
# and 128 GB of memory. Use it with: . docs/best-switches-2026-12-16.sh, then start the game.

# The base of the M5 Pro set (tools/macos/sets/m5pro.txt), unchanged except TARPON_AMBIENT (0 with real ray tracing).
export TARPON_PATCH_MASKED=all
export TARPON_FAULT_TRACKING=1
export TARPON_NO_HANG_WATCHDOG=1
export WINEMSYNC=1
export TARPON_ASYNC_SUBMIT=1
export TARPON_QUICK_SYNC=1
export TARPON_DISJOINT_SPANS=1
export TARPON_CENSUS_FAST=1
export TARPON_PLACED_AT_ONCE=keep
export TARPON_HEAP_WALK_CACHE=1
export TARPON_SLOT_STRIPES=1
export TARPON_SLOT_GROUP=1
export TARPON_LIST_FAST=1
export TARPON_TABLE_MEMO=1
export TARPON_AMBIENT=0
export TARPON_UAV_SIZE_LEVEL0=07f451a14b13fecb

# Ray tracing on our own Metal path. The title's ray passes run on Metal ray queries, and its structure builds are encoded by our own code. On in every run of 16 December.
export TARPON_RT_METAL=1
export TARPON_RT_METAL_BUILD=1
export TARPON_RT_QUERY=1
export TARPON_GPU_GUARD=1
export TARPON_GPU_GUARD_SECS=3
export TARPON_RT_EXACT_BVH=1
export TARPON_RT_ALPHA=1
export TARPON_RT_GROUP=1
export TARPON_RT_COLLAPSE_TAIL=1
export TARPON_RT_EXACT_TOP_FLAT=1
export TARPON_RT_EXACT_LEAVES=1

# Proven in an in-run A/B on 16 December (decisions, M5 Max): each is on because switching it off cost frame time, or showed no cost and saves work. Effects are in the pull request text; most are within a few ms of the noise.
export TARPON_RT_RESIDENCY_SET=1
export TARPON_RT_TOP_KEPT_MAP=1
export TARPON_RT_LEAF_KEPT_MAP=1
export TARPON_RT_SWEEP_ONCE=1
export TARPON_RT_SIZE_CACHE=1
export TARPON_TLAS_BATCH=1
export TARPON_RT_PREENCODE=2
export TARPON_PREENCODE_ASK_EARLY=1
export TARPON_D3D12_PARK_PARALLEL=1
export TARPON_D3D12_INDIRECT_SCOPE=1
export TARPON_FG_PACE_EXACT=1

# What the picture asks for: native 4K, the title's settings raised to their maximum, texture sharpness and frame generation.
export TARPON_QUALITY=ultra,+rt_local_shadows,+object_detail_distance,+texture_distance_all,+texture_distance_buildings,+texture_distance_objects,+texture_distance_hd_models,+texture_distance_lone_hd,+global_illumination_quality,+reflection_quality,+rt_directional_shadows,+rt_lod_light_shadows,+rt_dynamic_shadows
export TARPON_LOD_DISTANCE=2000
export TARPON_FFX_SCALE=1.0
export TARPON_FRAMEGEN=1
export TARPON_TARGET_POOL_MB=12288
export TARPON_TARGET_PAGES_MB=2560
export TARPON_ANISO=16
export TARPON_ANISO_UPGRADE=1
export TARPON_MIP_BIAS=-0.25
export TARPON_SHARPEN=0.3
export TARPON_PRESENT_HDR=pq
export TARPON_PRESENT_SCALE=2
export TARPON_DEPTH_PLAIN=1
export TARPON_PASS_TILE=16x16
export TARPON_SHADER_SPILL=2

# The measured base of 14 December plus the changes of 16 December (flights, staging, landings, shader options).
export TARPON_DIRECT_TEXTURES_TRACKED=1
export TARPON_GUARD_LOOKUP=1
export TARPON_RAY_SKIP=resolve,activate,shadow
export TARPON_UPSCALER=7
export TARPON_OUTPUT=3840x2160
export TARPON_D3D12_DISPATCH_BARRIERS=d3d12
export TARPON_METALFX=1
export TARPON_D3D12_TILES=1
export TARPON_DIRECT_MEMORY=1
export TARPON_DIRECT_WINDOWS=1
export TARPON_DIRECT_LAZY_UNMAP=1
export TARPON_DIRECT_CANON=count
export TARPON_DIRECT_CANON_LOWEST=1
export TARPON_TYPED_AS_RAW=1
export TARPON_D3D12_TILES_CPU_WAIT=2
export TARPON_D3D12_TILES_KICKS=15
export TARPON_D3D12_TILES_SLOW_MS=50
export TARPON_DIRECT_ALIASES=1
export TARPON_PATCH_AMD=1
export TARPON_HOST_QOS=1
export TARPON_MWAITX_WAKE=1
export TARPON_APU_THREAD=1
export TARPON_DESCRIPTOR_STORES=1
export TARPON_D3D12_BUFFER_POOL=1
export TARPON_D3D12_BUFFER_POOL_MB=1024
export TARPON_D3D12_GPU_KEEP=250
export TARPON_SYNC_PARALLEL=2
export TARPON_PREP_OVERLAP=1
export TARPON_CLAMP_GROUPS=1
export TARPON_DEFER_RECORD=1
export TARPON_INDIRECT_SPAN_GATE=1
export TARPON_SHADER_F16_FMA=1
export TARPON_PREPARED_LISTS=1
export TARPON_D3D12_PRESENT_UNLOCKED=1
export TARPON_METALFX_UNJITTER=1
export TARPON_PREP_AHEAD=ranges
export TARPON_FLY_BEHIND=1
export TARPON_ASYNC_QUEUE=0
export TARPON_PRESENT_PACING=gpu
export TARPON_TEXTURE_BYTES=1
export TARPON_HUD=native
export TARPON_PACING_FREE=1
export TARPON_ENCODE_PARALLEL=6
export TARPON_HUD_BLUR=0
export TARPON_EARLY_PUMP=1
export TARPON_PREP_NEXT_QOS=1
export TARPON_VIEW_HASH=1
export TARPON_SYNC_AT_ECL=1
export TARPON_FILL_AT_CLOSE=1
export TARPON_DSTORAGE_LOW=1
export TARPON_GPU_VIEWS_HEAD=1
export TARPON_ASYNC_COMPUTE_DIRECT=0
export TARPON_SOFT_PAGES=1
export TARPON_FLIGHTS_OVERLAP=1
export TARPON_FLIGHT_LEDGER=1
export TARPON_MARKS_LAND_WAIT=1
export TARPON_SPLIT_LANDED_WAIT=1
export TARPON_REFRESH_BEHIND=1
export TARPON_LAZY_ALIAS=1
export TARPON_CUT_STAGING_WHOLE=1
export TARPON_TEXTURE_BACK_KNOWN=1
export TARPON_MARKS_LAND_TABLES=1
export TARPON_D3D12_WAIT_BOUNDARY=cond
export TARPON_QUEUE_DEPTH=512
export TARPON_COPY_SHOWN_SETTLE=1
export TARPON_NO_VOLUME_QUERY=1
export TARPON_SHUTDOWN_SIGNAL_ALL=1
export TARPON_QUIT_DRAIN=1
export TARPON_FILTER_LOCAL_FIRST=1
export TARPON_HANDLE_REMAT=1
export TARPON_D3D12_RELEASE_EXACT=1
export TARPON_TEXTURE_USAGE_EXACT=2
export TARPON_D3D12_ENCODE_PART_MIN=128
export TARPON_ENCODE_LANE_PARTS=1
export TARPON_ASYNC_LAUNCH=1
export TARPON_STALE_LEFT=1
export TARPON_ASYNC_PRESENT=0
export TARPON_GPU_RELEASE_EXACT=1
export TARPON_HITCH_FIX=3
export TARPON_STALE_LEFT_FORGET=1
export TARPON_D3D12_GROUPS_AHEAD=1
export TARPON_SHADER_WAVE=meet
export TARPON_SHADER_FLOATRULES=7
export TARPON_INPLACE_MARKED_ONLY=1
export TARPON_INPLACE_MARKED_WIDENED=1
export TARPON_INPLACE_KEEP_EXACT=1
export TARPON_SHADER_GUARDS=1
export TARPON_PIPELAND=count,visible,owners,landlock,mapwait,shown
export TARPON_MAX_FLIGHTS=3
export TARPON_HEAPSYNC_COVER=1
export TARPON_HEAPSYNC_COVER_CHAIN=1
export TARPON_KEEP_SHARED=1
export TARPON_COMMIT_SEEN=1
export TARPON_PIPELINE_DRAWS_WAIT=1
export TARPON_PREP_AHEAD_WARM=300
export TARPON_D3D12_RELEASE_GATE=1
export TARPON_COPY_BACK_ALIAS=1
export TARPON_SHOWN_UNTRACKED_FREE=1
export TARPON_LANDED_CPU_WAIT=1
export TARPON_MARK_BY_BYTES=1
export TARPON_PRESENT_SHOW_BEHIND=1
export TARPON_LEDGER_OVERLAP=1
export TARPON_LEDGER_PREFILTER=1
export TARPON_NOLANE_STAGE_PARK=1
export TARPON_ALIAS_SHARE_E5=1
export TARPON_HOST=metal
export TARPON_HANG_SPIN=0
export TARPON_PAD_BRIDGE=1
export TARPON_RUMBLE_HOST=0

# Off: measured slower, or no gain, or not finished (decisions of 16 December). The code default is off too; listed so the set says it.
export TARPON_PARK_HELD=0
export TARPON_RT_TLAS_REUSE=0
export TARPON_D3D12_BARRIER_SCOPE=0
export TARPON_DRAIN_PREP_BEHIND=0
export TARPON_RT_PREENCODE_REQUEUE=0
