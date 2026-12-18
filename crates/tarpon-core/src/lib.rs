//! Shared plumbing for every Tarpon crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`overlay`]: the in-game HUD and menu, and the settings the menu changes.
//! * [`settings`]: what the menu keeps in the config file between runs.
//! * [`heapcount`]: the Rust heap's live bytes, for the memory minute.
//! * [`hud_facts`]: facts the HUD shows.
//! * [`kbm`]: keyboard and mouse play (`TARPON_KBM=1`), as pure logic.

pub mod config;
pub mod heapcount;
pub mod hud_facts;
pub mod kbm;
pub mod legacy;
pub mod logging;
pub mod overlay;
pub mod policy;
pub mod settings;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
