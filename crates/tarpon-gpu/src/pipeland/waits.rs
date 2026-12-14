//! The wait graph of the flight chain, used to prove a design's waits acyclic
//! before a game run (`TARPON_PIPELAND`).
//!
//! A node is an event: a CPU step of a thread, a command buffer's part on a
//! GPU lane, a lock's release, a landing's signal. An edge `a -> b` says `a`
//! cannot happen before `b`. A cycle is a deadlock: none of its events can
//! happen first. On the CPU it hangs a thread; on the GPU it holds a command
//! buffer until Metal's 5 s timeout fails it (the GPU timeouts and the
//! WindowServer crash of 12 Dec 2026).
//!
//! The things that order events:
//!
//! - a thread runs its steps in program order;
//! - a GPU lane (a Metal queue of ours) runs its work in commit order: every
//!   encoder waits for the lane's chain fence, so a wait at the head of a
//!   command buffer (`TarponQueueWaitCpu`, a tiles event) holds all of the
//!   lane's later work;
//! - a lock: a step that needs it while another thread holds it waits for
//!   that thread's release;
//! - a flight behind a landing waits on the GPU for its signal
//!   (`TARPON_FLIGHTS_OVERLAP=1`);
//! - a landing waits for its flight's GPU work, and for the staging copies
//!   it commits (on lane 1, `TARPON_ASYNC_QUEUE=1`), before it signals;
//! - a tile mapping orders both lanes (`tarpon-d3d12` `tiles::reserved`):
//!   waited for on the CPU (`TARPON_D3D12_TILES_CPU_WAIT=2`), under the
//!   encoder lock, every command buffer committed so far is done first; on
//!   the GPU (`=0`), the mapping waits for lane 0's work before it and a
//!   marker of lane 1's, and lane 1's later work waits for the mapping.
//!
//! [`Case`] builds the worst interleaving of one hand-off: the flights in
//! the air when the next is handed off, each behind the landing of the one
//! before it, the hand-off taking its locks first and committing its
//! mapping before the landings commit their staging copies.

use std::collections::HashMap;

/// Events and what each waits for.
#[derive(Default)]
pub(crate) struct Graph {
    names: Vec<String>,
    out: Vec<Vec<usize>>,
    /// The last event of each thread or lane.
    last: HashMap<&'static str, usize>,
}

impl Graph {
    /// A new event that waits for nothing yet.
    pub(crate) fn event(&mut self, name: impl Into<String>) -> usize {
        self.names.push(name.into());
        self.out.push(Vec::new());
        self.names.len() - 1
    }

    /// `a` cannot happen before `b`.
    pub(crate) fn wait(&mut self, a: usize, b: usize) {
        self.out[a].push(b);
    }

    /// A new event at the end of thread or lane `seq`, after its last one.
    pub(crate) fn step(&mut self, seq: &'static str, name: impl Into<String>) -> usize {
        let e = self.event(format!("{seq}: {}", name.into()));
        if let Some(&prev) = self.last.get(seq) {
            self.wait(e, prev);
        }
        self.last.insert(seq, e);
        e
    }

    /// The last event of `seq` so far.
    pub(crate) fn last(&self, seq: &'static str) -> Option<usize> {
        self.last.get(seq).copied()
    }

    /// A cycle, as the names of its events in wait order; `None` where the
    /// graph has none.
    pub(crate) fn cycle(&self) -> Option<Vec<String>> {
        // 0 unseen, 1 on the path, 2 done.
        let mut mark = vec![0u8; self.out.len()];
        let mut path: Vec<(usize, usize)> = Vec::new();
        for start in 0..self.out.len() {
            if mark[start] != 0 {
                continue;
            }
            mark[start] = 1;
            path.push((start, 0));
            while let Some(&mut (node, ref mut next)) = path.last_mut() {
                if let Some(&to) = self.out[node].get(*next) {
                    *next += 1;
                    match mark[to] {
                        0 => {
                            mark[to] = 1;
                            path.push((to, 0));
                        }
                        1 => {
                            let from = path
                                .iter()
                                .position(|&(n, _)| n == to)
                                .expect("on the path");
                            return Some(
                                path[from..]
                                    .iter()
                                    .map(|&(n, _)| self.names[n].clone())
                                    .collect(),
                            );
                        }
                        _ => {}
                    }
                } else {
                    mark[node] = 2;
                    path.pop();
                }
            }
        }
        None
    }
}

/// What the hand-off does first about the landings the flights in the air
/// wait for, when it maps tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Before {
    /// Nothing (today without switches).
    Nothing,
    /// The hand-off's thread lands the flights in the air itself
    /// (`TARPON_LAND_BEFORE_MAPPING=1`, night/launch 57dc66fd3; only where
    /// it holds the lock a landing needs).
    LandsThem,
    /// The hand-off's thread waits on the CPU for the signal of every
    /// landing a flight in the air waits for, holding no lock a landing
    /// needs (step 1).
    WaitsSignals,
}

/// One hand-off with tiles to map, behind the flights in the air.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Case {
    /// `TARPON_MAX_FLIGHTS`: `window - 1` flights are in the air at the
    /// hand-off, each (from the second) waiting on the GPU for the landing
    /// of the one before it.
    pub(crate) window: usize,
    /// The hand-off runs on the submit worker under `Host::submitted` (a
    /// split launch, native boundaries, `TARPON_ASYNC_LAUNCH` off); else
    /// on `tarpon-launch`, which holds no lock of tarpon-gpu.
    pub(crate) sync_handoff: bool,
    /// `TARPON_D3D12_TILES_CPU_WAIT=2`; else 0 (ordered on the GPU).
    pub(crate) tiles_cpu_wait: bool,
    /// The lane of a landing's staging copies (1 with
    /// `TARPON_ASYNC_QUEUE=1`); `None`: the landings stage nothing.
    pub(crate) staging_lane: Option<usize>,
    /// The submit worker, holding `Host::submitted`, waits for
    /// `tarpon-launch` to take the hand-off (`wait_all_launched`, the head
    /// drained) while it prepares the next flight.
    pub(crate) submit_waits_launch: bool,
    /// Step 1: a landing takes a lock of its own, not `Host::submitted`.
    pub(crate) own_land_lock: bool,
    /// With its own lock, a landing still takes `Host::submitted` for a
    /// lost mark's probe (`Host::lost`, which takes a fence value and may
    /// replace the queue). Step 1a.3 leaves the probe to the next holder of
    /// `Host::submitted` instead.
    pub(crate) land_needs_submitted: bool,
    /// The submit worker, holding `Host::submitted`, waits for the landing
    /// of flight 1 before it goes on preparing (step 1a.2: a marking flight
    /// does not stay behind a landing flight, and lands it first; a ledger
    /// push with only the landing flight ahead). Only once landings run
    /// beside the preparation (`own_land_lock`) can such a landing be in
    /// progress on another thread.
    pub(crate) prep_waits_landing: bool,
    /// Step 1a.4: the submit worker, holding `Host::submitted`, takes the
    /// landing lock (the window's `AfterLanding`, a landing path after a
    /// ledger push with only the landing flight ahead, the late arm,
    /// `land_through`): it waits for landing 1 to release it, holds it
    /// (landing what is due itself) and lets it go before the hand-off.
    /// Only with `own_land_lock`.
    pub(crate) prep_takes_land_lock: bool,
    pub(crate) before: Before,
    /// Step 1b as built (`WaitsSignals`): another thread launches a flight
    /// between the hand-off's wait and its taking of the encoder lock (a
    /// mapping not made by the launch itself, `UpdateTileMappings` of a
    /// title thread). That flight waits on the GPU for the landing of the
    /// newest flight in the air, which the wait did not cover.
    pub(crate) launch_between: bool,
    /// Step 1b as built: under the encoder lock the gate looks again and,
    /// where a wait was announced meanwhile, lets the lock go and waits for
    /// that landing too (our D3D12's `tiles::reserved::mapped`).
    pub(crate) looks_again: bool,
    /// The hand-off's wait for the signals (`WaitsSignals`) taken with the
    /// encoder lock held (the wrong place: why the gate waits before
    /// `submit::Batch::new`).
    pub(crate) waits_under_encoder_lock: bool,
    /// PIPELAND2: the handed-off flight waits on the GPU for the landing of
    /// the newest flight in the air, because its preparation queued work on
    /// that flight's ledger instead of landing it (`TARPON_PIPELAND=shown`:
    /// the refresh of host copies showing what the flights write; the same
    /// wait as `TARPON_REFRESH_BEHIND`'s or staging behind's).
    pub(crate) handoff_waits_newest: bool,
}

const LANES: [&str; 2] = ["GPU lane 0", "GPU lane 1"];

impl Case {
    /// The worst interleaving of the case as a wait graph.
    pub(crate) fn graph(&self) -> Graph {
        let mut g = Graph::default();
        let in_air = self.window.saturating_sub(1);
        let handoff: &'static str = if self.sync_handoff {
            "submit worker"
        } else {
            "tarpon-launch"
        };
        // The landings' signals and lock needs are made first, their waits
        // filled in below.
        let signals: Vec<usize> = (1..=in_air)
            .map(|i| g.event(format!("landing {i} signalled")))
            .collect();
        let releases: Vec<usize> = (1..=in_air)
            .map(|i| g.event(format!("landing {i} released the landing lock")))
            .collect();

        // The flights in the air on lane 0, in commit order.
        let mut ran = Vec::new();
        for i in 1..=in_air {
            if i >= 2 {
                let w = g.step(LANES[0], format!("flight {i} waits for landing {}", i - 1));
                g.wait(w, signals[i - 2]);
            }
            ran.push(g.step(LANES[0], format!("flight {i} done")));
        }

        // Locks the hand-off side takes first: (lock, its release, taken
        // only after the submit worker waited for landing 1).
        let mut held: Vec<(&'static str, usize, bool)> = Vec::new();
        let submit_releases = if self.sync_handoff || self.submit_waits_launch {
            g.step("submit worker", "takes Host::submitted");
            // Released once the hand-off (sync) or the launch worker's
            // taking of it (async) is done: filled in below.
            Some(g.event("submit worker releases Host::submitted"))
        } else {
            None
        };
        if let Some(r) = submit_releases {
            held.push(("Host::submitted", r, false));
        }
        if self.prep_waits_landing && in_air >= 1 {
            let w = g.step(
                "submit worker",
                "waits for landing 1 (preparing a flight that may not stay behind it)",
            );
            g.wait(w, signals[0]);
        }
        let takes_land_lock = self.prep_takes_land_lock && self.own_land_lock && in_air >= 1;
        if takes_land_lock {
            let t = g.step(
                "submit worker",
                "takes the landing lock (waits for landing 1 under way beside it)",
            );
            g.wait(t, releases[0]);
            let r = g.step("submit worker", "releases the landing lock");
            // Landing 1 took it first; the later ones wait for this release.
            held.push(("the landing lock", r, true));
        }
        let land_lock = if self.own_land_lock {
            "the landing lock"
        } else {
            "Host::submitted"
        };

        // What the hand-off does first. The landings it waits for (or makes)
        // happen before it takes the encoder lock and commits the mapping;
        // the others after (the worst order).
        let lands_on_handoff = self.before == Before::LandsThem && self.sync_handoff;
        let mut early = match self.before {
            Before::Nothing => 0,
            Before::LandsThem if lands_on_handoff => in_air,
            Before::LandsThem => 0,
            Before::WaitsSignals => in_air.saturating_sub(1),
        };
        let waits = self.before == Before::WaitsSignals;
        // The encoder lock taken before the wait (`waits_under_encoder_lock`):
        // released once the hand-off is done; every landing that takes it
        // waits for that.
        let enc_early = (waits && self.waits_under_encoder_lock).then(|| {
            g.step(handoff, "takes the encoder lock (before its wait)");
            let r = g.event("the hand-off releases the encoder lock");
            held.push(("encoder lock", r, false));
            r
        });
        let lander: &'static str = if lands_on_handoff {
            handoff
        } else {
            "tarpon-flight"
        };
        // A lock the submit worker takes after its wait for landing 1 is
        // taken by landing 1 first (if at all): no edge from that landing to
        // its release.
        let prep_waited = (self.prep_waits_landing || takes_land_lock) && in_air >= 1;
        let land = |g: &mut Graph, held: &[(&'static str, usize, bool)], i: usize| {
            let held: Vec<(&'static str, usize)> = held
                .iter()
                .filter(|&&(_, _, after)| !(after && i == 1))
                .map(|&(l, r, _)| (l, r))
                .collect();
            let held = &held[..];
            let t = g.step(lander, format!("landing {i} takes {land_lock}"));
            if lander != handoff {
                for &(lock, release) in held {
                    if lock == land_lock {
                        g.wait(t, release);
                    }
                }
            }
            if self.own_land_lock && self.land_needs_submitted {
                let p = g.step(
                    lander,
                    format!("landing {i} takes Host::submitted for a lost mark's probe"),
                );
                if lander != handoff {
                    for &(lock, release) in held {
                        if lock == "Host::submitted" {
                            g.wait(p, release);
                        }
                    }
                }
            }
            let d = g.step(lander, format!("landing {i} sees flight {i} done"));
            g.wait(d, ran[i - 1]);
            if let Some(lane) = self.staging_lane {
                let e = g.step(
                    lander,
                    format!("landing {i} takes the encoder lock for its staging copies"),
                );
                if lander != handoff {
                    for &(lock, release) in held {
                        if lock == "encoder lock" {
                            g.wait(e, release);
                        }
                    }
                }
                let c = g.step(LANES[lane], format!("landing {i}'s staging copies"));
                let w = g.step(lander, format!("landing {i} waits for its staging copies"));
                g.wait(w, c);
            }
            let s = g.step(lander, format!("landing {i} signals"));
            g.wait(signals[i - 1], s);
            let r = g.step(lander, format!("landing {i} releases {land_lock}"));
            g.wait(releases[i - 1], r);
        };
        for i in 1..=early {
            land(&mut g, &held, i);
        }
        if waits && early > 0 {
            let w = g.step(
                handoff,
                "waits for the landings the flights in the air wait for",
            );
            g.wait(w, signals[early - 1]);
        }
        // A flight launched by another thread after that wait, before the
        // hand-off takes the encoder lock: on lane 0 behind the others, it
        // waits on the GPU for the landing of the newest flight in the air.
        if waits && self.launch_between && in_air >= 1 {
            let w = g.step(
                LANES[0],
                format!("a flight launched meanwhile waits for landing {in_air}"),
            );
            g.wait(w, signals[in_air - 1]);
            g.step(LANES[0], "the flight launched meanwhile done");
            if self.looks_again {
                // The look under the lock fails: the lock goes, the wait
                // takes that landing too, then the lock again.
                g.step(
                    handoff,
                    "looks under the encoder lock: a wait announced meanwhile; lets it go",
                );
                land(&mut g, &held, in_air);
                let w = g.step(
                    handoff,
                    format!("waits for landing {in_air} too, then takes the encoder lock again"),
                );
                g.wait(w, signals[in_air - 1]);
                early = in_air;
            }
        }

        // The mapping.
        let mut handoff_done;
        if self.tiles_cpu_wait {
            if enc_early.is_none() {
                g.step(handoff, "takes the encoder lock");
            }
            let w = g.step(
                handoff,
                "waits on the CPU for every committed command buffer",
            );
            for lane in LANES {
                if let Some(l) = g.last(lane) {
                    g.wait(w, l);
                }
            }
            g.step(handoff, "maps the tiles");
            let r = g.step(handoff, "releases the encoder lock");
            held.push(("encoder lock", r, prep_waited && handoff == "submit worker"));
            handoff_done = r;
        } else {
            let marker = g.step(LANES[1], "marker: lane 1's work so far done");
            let mapped = g.step(LANES[0], "tiles mapped (after lane 0's work before)");
            g.wait(mapped, marker);
            let w = g.step(LANES[1], "lane 1 waits for the tiles event");
            g.wait(w, mapped);
            handoff_done = g.step(handoff, "commits the mapping");
        }
        handoff_done = g
            .step(handoff, format!("hands off flight {}", in_air + 1))
            .max(handoff_done);
        // The handed-off flight on lane 0, behind everything committed
        // before it, waiting for the newest landing's signal.
        if self.handoff_waits_newest && in_air >= 1 {
            let w = g.step(
                LANES[0],
                format!(
                    "flight {} waits for landing {in_air} (its preparation queued on that ledger)",
                    in_air + 1
                ),
            );
            g.wait(w, handoff_done);
            g.wait(w, signals[in_air - 1]);
            g.step(LANES[0], format!("flight {} done", in_air + 1));
        }
        if let Some(r) = enc_early {
            g.wait(r, handoff_done);
        }
        if let Some(r) = submit_releases {
            if self.sync_handoff {
                g.wait(r, handoff_done);
            } else {
                let w = g.step(
                    "submit worker",
                    "waits for tarpon-launch to take the hand-off",
                );
                g.wait(w, handoff_done);
                g.wait(r, w);
            }
        }
        for i in early + 1..=in_air {
            land(&mut g, &held, i);
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn today(window: usize) -> Case {
        Case {
            window,
            sync_handoff: false,
            tiles_cpu_wait: false,
            staging_lane: Some(1),
            submit_waits_launch: true,
            own_land_lock: false,
            land_needs_submitted: false,
            prep_waits_landing: false,
            prep_takes_land_lock: false,
            before: Before::Nothing,
            launch_between: false,
            looks_again: false,
            waits_under_encoder_lock: false,
            handoff_waits_newest: false,
        }
    }

    /// Two threads that each take the lock the other holds: each one's take
    /// waits for the other's release, which follows its own take.
    #[test]
    fn a_lock_cycle_is_found() {
        let mut g = Graph::default();
        g.step("a", "takes x");
        let a = g.step("a", "takes y");
        let a_gives = g.step("a", "gives x and y");
        g.step("b", "takes y");
        let b = g.step("b", "takes x");
        let b_gives = g.step("b", "gives x and y");
        g.wait(a, b_gives);
        g.wait(b, a_gives);
        assert_eq!(g.cycle().map(|c| c.len()), Some(4));
        let mut h = Graph::default();
        let x = h.step("a", "1");
        let y = h.step("b", "1");
        h.wait(y, x);
        assert_eq!(h.cycle(), None);
    }

    /// The cycles found name the events a reader expects (printed with
    /// `--nocapture`).
    #[test]
    fn cycles_read_as_expected() {
        let n84 = Case {
            sync_handoff: true,
            tiles_cpu_wait: true,
            staging_lane: None,
            ..today(3)
        };
        for (what, c) in [("n84", n84), ("window 3 today", today(3))] {
            let cycle = c.graph().cycle().expect("a cycle");
            println!("{what}:\n  {}", cycle.join("\n  -> "));
            assert!(
                cycle
                    .iter()
                    .any(|e| e.contains("flight 2 waits for landing 1")),
                "{cycle:?}"
            );
        }
    }

    /// The window of two is free of cycles in every setting: no flight in
    /// the air waits for a landing when the next is handed off.
    #[test]
    fn window_two_has_no_cycle() {
        for sync_handoff in [false, true] {
            for tiles_cpu_wait in [false, true] {
                for staging_lane in [None, Some(0), Some(1)] {
                    let c = Case {
                        sync_handoff,
                        tiles_cpu_wait,
                        staging_lane,
                        ..today(2)
                    };
                    assert_eq!(c.graph().cycle(), None, "{c:?}");
                }
            }
        }
    }

    /// n84/n85 (MAX_FLIGHTS=4, TILES_CPU_WAIT=2): the submit worker holds
    /// Host::submitted across the mapping's CPU wait; a flight in the air
    /// waits on the GPU for a landing that needs that lock.
    #[test]
    fn n84_is_a_cycle() {
        for window in [3, 4] {
            let c = Case {
                sync_handoff: true,
                tiles_cpu_wait: true,
                staging_lane: None,
                ..today(window)
            };
            let cycle = c.graph().cycle().expect("the n84 deadlock");
            assert!(
                cycle.iter().any(|e| e.contains("Host::submitted")),
                "{cycle:?}"
            );
        }
    }

    /// LAND_BEFORE_MAPPING (57dc66fd3) breaks it on the synchronous path.
    #[test]
    fn landing_before_mapping_breaks_n84() {
        for window in [3, 4] {
            let c = Case {
                sync_handoff: true,
                tiles_cpu_wait: true,
                before: Before::LandsThem,
                ..today(window)
            };
            assert_eq!(c.graph().cycle(), None, "{c:?}");
        }
    }

    /// With the GPU ordering the mapping (TILES_CPU_WAIT=0) and the landing's
    /// staging copies on lane 1, a window of three is a GPU cycle across the
    /// lanes: the mapping waits for flight 2, flight 2 for landing 1, landing
    /// 1 for its copies, and the copies on lane 1 for the mapping.
    #[test]
    fn window_three_is_a_cross_lane_cycle_today() {
        let cycle = today(3).graph().cycle().expect("a cross-lane cycle");
        assert!(cycle.iter().any(|e| e.contains("tiles")), "{cycle:?}");
        assert!(
            cycle.iter().any(|e| e.contains("staging copies")),
            "{cycle:?}"
        );
    }

    /// Staging copies on lane 0, behind the flight that waits for their
    /// landing, never run (why staging behind needs `TARPON_ASYNC_QUEUE=1`).
    #[test]
    fn staging_on_the_waiting_lane_is_a_cycle_even_without_a_mapping_wait() {
        for tiles_cpu_wait in [false, true] {
            let c = Case {
                staging_lane: Some(0),
                tiles_cpu_wait,
                ..today(3)
            };
            assert!(c.graph().cycle().is_some(), "{c:?}");
        }
    }

    /// Waiting for the landings' signals on today's lock is a cycle where the
    /// submit worker holds Host::submitted while it waits for the launch
    /// worker: the landing needs the lock.
    #[test]
    fn waiting_for_signals_needs_the_landing_lock_free() {
        let c = Case {
            before: Before::WaitsSignals,
            ..today(3)
        };
        assert!(c.graph().cycle().is_some());
    }

    /// Step 1: landings under a lock of their own, and a hand-off that maps
    /// tiles waits first for the signals of the landings the flights in the
    /// air wait for, holding nothing a landing needs. No cycle in any
    /// setting up to a window of four (with staging on lane 1, as staging
    /// behind requires).
    #[test]
    fn step_one_is_acyclic() {
        for window in 2..=4 {
            for sync_handoff in [false, true] {
                for tiles_cpu_wait in [false, true] {
                    for submit_waits_launch in [false, true] {
                        for staging_lane in [None, Some(1)] {
                            let c = Case {
                                window,
                                sync_handoff,
                                tiles_cpu_wait,
                                staging_lane,
                                submit_waits_launch,
                                own_land_lock: true,
                                land_needs_submitted: false,
                                prep_waits_landing: false,
                                prep_takes_land_lock: false,
                                before: Before::WaitsSignals,
                                launch_between: false,
                                looks_again: false,
                                waits_under_encoder_lock: false,
                                handoff_waits_newest: false,
                            };
                            assert_eq!(c.graph().cycle(), None, "{c:?}");
                        }
                    }
                }
            }
        }
    }

    /// Step 1a.2's new wait (the preparation, under `Host::submitted`, waits
    /// for a landing in progress) is a cycle with today's lock (the landing
    /// needs `Host::submitted`), which is why it is only reachable after
    /// step 1a.4, and why today a preparation lands the flight itself.
    #[test]
    fn preparation_waiting_for_a_landing_needs_the_landing_lock() {
        for window in 2..=3 {
            let c = Case {
                prep_waits_landing: true,
                ..today(window)
            };
            let cycle = c.graph().cycle().expect("a lock cycle");
            assert!(
                cycle.iter().any(|e| e.contains("waits for landing 1")),
                "{cycle:?}"
            );
        }
    }

    /// With the landing lock, a landing that still takes `Host::submitted`
    /// for a lost mark's probe closes the same cycle; with the probe left to
    /// the next holder of `Host::submitted` (step 1a.3) step 1 with the new
    /// wait stays acyclic in every setting up to a window of four.
    #[test]
    fn step_one_with_the_preparation_waiting_needs_the_lost_probe_deferred() {
        let c = Case {
            own_land_lock: true,
            land_needs_submitted: true,
            prep_waits_landing: true,
            before: Before::WaitsSignals,
            ..today(2)
        };
        let cycle = c.graph().cycle().expect("the lost probe's cycle");
        assert!(
            cycle.iter().any(|e| e.contains("lost mark's probe")),
            "{cycle:?}"
        );
        for window in 2..=4 {
            for sync_handoff in [false, true] {
                for tiles_cpu_wait in [false, true] {
                    for submit_waits_launch in [false, true] {
                        for staging_lane in [None, Some(1)] {
                            let c = Case {
                                window,
                                sync_handoff,
                                tiles_cpu_wait,
                                staging_lane,
                                submit_waits_launch,
                                own_land_lock: true,
                                land_needs_submitted: false,
                                prep_waits_landing: true,
                                prep_takes_land_lock: false,
                                before: Before::WaitsSignals,
                                launch_between: false,
                                looks_again: false,
                                waits_under_encoder_lock: false,
                                handoff_waits_newest: false,
                            };
                            assert_eq!(c.graph().cycle(), None, "{c:?}");
                        }
                    }
                }
            }
        }
    }

    /// Step 1a.4 as built: landings under the landing lock (the lost probe
    /// deferred), the submit worker taking it under `Host::submitted` and
    /// waiting for landing 1 (window, pushes, late arm, `land_through`).
    /// At a window of two it is acyclic in every setting, with no wait of
    /// the hand-off (1b not built) as with it. At three without 1b the
    /// cross-lane cycle of today stays (why `MAX_FLIGHTS=3` waits for 1b);
    /// with 1b it is acyclic up to four.
    #[test]
    fn step_one_a_four_is_acyclic_at_window_two() {
        for window in 2..=4 {
            for sync_handoff in [false, true] {
                for tiles_cpu_wait in [false, true] {
                    for submit_waits_launch in [false, true] {
                        for staging_lane in [None, Some(1)] {
                            for prep_waits_landing in [false, true] {
                                for before in [Before::Nothing, Before::WaitsSignals] {
                                    let c = Case {
                                        window,
                                        sync_handoff,
                                        tiles_cpu_wait,
                                        staging_lane,
                                        submit_waits_launch,
                                        own_land_lock: true,
                                        land_needs_submitted: false,
                                        prep_waits_landing,
                                        prep_takes_land_lock: true,
                                        before,
                                        launch_between: false,
                                        looks_again: false,
                                        waits_under_encoder_lock: false,
                                        handoff_waits_newest: false,
                                    };
                                    let cycle = c.graph().cycle();
                                    if window == 2 || before == Before::WaitsSignals {
                                        assert_eq!(cycle, None, "{c:?}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Window three, today's tile mode, staging on lane 1, no 1b: the
        // cross-lane cycle.
        let c = Case {
            own_land_lock: true,
            prep_takes_land_lock: true,
            ..today(3)
        };
        assert!(c.graph().cycle().is_some(), "{c:?}");
    }

    /// The submit worker's take of the landing lock is a cycle where the
    /// landing still takes `Host::submitted` for a lost mark's probe: the
    /// deferral of 1a.3 is what makes 1a.4's waits safe.
    #[test]
    fn taking_the_landing_lock_needs_the_lost_probe_deferred() {
        let c = Case {
            own_land_lock: true,
            land_needs_submitted: true,
            prep_takes_land_lock: true,
            ..today(2)
        };
        let cycle = c.graph().cycle().expect("the lost probe's cycle");
        assert!(
            cycle.iter().any(|e| e.contains("lost mark's probe")),
            "{cycle:?}"
        );
    }

    /// Without the wait for the signals, the own landing lock alone does not
    /// make a window of three safe (the cross-lane cycle stays).
    #[test]
    fn own_lock_alone_is_not_enough() {
        let c = Case {
            own_land_lock: true,
            ..today(3)
        };
        assert!(c.graph().cycle().is_some());
    }
    /// Step 1b as built (`TARPON_PIPELAND=mapwait` with `landlock`): the
    /// landing lock with the lost probe deferred, the submit worker taking
    /// it (and waiting for landing 1 or not), and a mapping that waits on
    /// the CPU, before the encoder lock, for the landings the flights in the
    /// air wait for, and looks again under it. With or without a flight
    /// launched by another thread in between, no cycle in any setting up to
    /// the window of four (`PROVEN_WINDOW`).
    fn step_one_b(window: usize) -> impl Iterator<Item = Case> {
        let mut cases = Vec::new();
        for sync_handoff in [false, true] {
            for tiles_cpu_wait in [false, true] {
                for submit_waits_launch in [false, true] {
                    for staging_lane in [None, Some(1)] {
                        for prep_waits_landing in [false, true] {
                            for launch_between in [false, true] {
                                cases.push(Case {
                                    window,
                                    sync_handoff,
                                    tiles_cpu_wait,
                                    staging_lane,
                                    submit_waits_launch,
                                    own_land_lock: true,
                                    land_needs_submitted: false,
                                    prep_waits_landing,
                                    prep_takes_land_lock: true,
                                    before: Before::WaitsSignals,
                                    launch_between,
                                    looks_again: true,
                                    waits_under_encoder_lock: false,
                                    handoff_waits_newest: false,
                                });
                            }
                        }
                    }
                }
            }
        }
        cases.into_iter()
    }

    #[test]
    fn step_one_b_as_built_is_acyclic_up_to_window_four() {
        let mut n = 0;
        for window in 2..=crate::pipeland::PROVEN_WINDOW {
            for c in step_one_b(window) {
                assert_eq!(c.graph().cycle(), None, "{c:?}");
                n += 1;
            }
        }
        assert_eq!(n, 3 * 64);
    }

    /// The same cases without 1b (the mapping waits for nothing first): at
    /// a window of three with today's tile mode and staging on lane 1 the
    /// cross-lane cycle is there, whatever the rest (why `MAX_FLIGHTS=3`
    /// needs 1b); at two there is none.
    #[test]
    fn without_one_b_window_three_still_cycles() {
        for window in [2, 3] {
            for c in step_one_b(window) {
                let c = Case {
                    before: Before::Nothing,
                    looks_again: false,
                    launch_between: false,
                    ..c
                };
                let cycle = c.graph().cycle();
                if window == 2 {
                    assert_eq!(cycle, None, "{c:?}");
                } else if !c.tiles_cpu_wait && c.staging_lane == Some(1) {
                    let cycle = cycle.expect("the cross-lane cycle");
                    assert!(cycle.iter().any(|e| e.contains("tiles")), "{cycle:?}");
                    assert!(
                        cycle.iter().any(|e| e.contains("staging copies")),
                        "{cycle:?}"
                    );
                }
            }
        }
    }

    /// Why the gate looks again under the encoder lock: a flight launched
    /// between its wait and the lock waits for a landing the wait did not
    /// cover, and the mapping committed behind it closes the cycle (at a
    /// window of two too, for a mapping not made by the launch itself).
    #[test]
    fn the_gate_must_look_again_under_the_encoder_lock() {
        for window in 2..=4 {
            for tiles_cpu_wait in [false, true] {
                let c = Case {
                    launch_between: true,
                    looks_again: false,
                    tiles_cpu_wait,
                    ..step_one_b(window).next().expect("a case")
                };
                assert_eq!(c.staging_lane, None);
                let c = Case {
                    staging_lane: Some(1),
                    ..c
                };
                let cycle = c.graph().cycle().expect("a cycle without the second look");
                assert!(
                    cycle.iter().any(|e| e.contains("launched meanwhile")),
                    "{cycle:?}"
                );
                assert_eq!(
                    Case {
                        looks_again: true,
                        ..c
                    }
                    .graph()
                    .cycle(),
                    None,
                    "{c:?}"
                );
            }
        }
    }

    /// Why the gate waits before the encoder lock: a landing's staging
    /// copies need it, so a wait for that landing under it is a CPU cycle.
    #[test]
    fn the_gate_must_wait_before_the_encoder_lock() {
        for window in 3..=4 {
            for tiles_cpu_wait in [false, true] {
                let c = Case {
                    tiles_cpu_wait,
                    staging_lane: Some(1),
                    waits_under_encoder_lock: true,
                    handoff_waits_newest: false,
                    ..step_one_b(window).next().expect("a case")
                };
                let cycle = c.graph().cycle().expect("a cycle under the lock");
                assert!(
                    cycle.iter().any(|e| e.contains("encoder lock")),
                    "{cycle:?}"
                );
            }
        }
    }

    /// PIPELAND2 (`TARPON_PIPELAND=shown`): the preparation no longer
    /// lands the flight ahead (the settle); its flight waits on the GPU for
    /// that landing instead. With that wait every case of today's window of
    /// two and every case of step 1b as built (windows 2 to 4) stays
    /// acyclic: nothing ahead of the handed-off flight waits for it.
    #[test]
    fn the_handoff_waiting_for_the_newest_landing_adds_no_cycle() {
        let mut n = 0;
        for window in 2..=crate::pipeland::PROVEN_WINDOW {
            for c in step_one_b(window) {
                for prep_waits_landing in [false, true] {
                    let c = Case {
                        handoff_waits_newest: true,
                        prep_waits_landing,
                        ..c
                    };
                    assert_eq!(c.graph().cycle(), None, "{c:?}");
                    n += 1;
                }
            }
        }
        assert_eq!(n, 2 * 3 * 64);
        for sync_handoff in [false, true] {
            for tiles_cpu_wait in [false, true] {
                for staging_lane in [None, Some(1)] {
                    let c = Case {
                        sync_handoff,
                        tiles_cpu_wait,
                        staging_lane,
                        handoff_waits_newest: true,
                        ..today(2)
                    };
                    assert_eq!(c.graph().cycle(), None, "{c:?}");
                }
            }
        }
        // The wait is in the graph: the handed-off flight's lane step
        // depends on the newest landing's signal.
        let c = Case {
            handoff_waits_newest: true,
            ..today(2)
        };
        assert!(c.graph().names.iter().any(|n| n
            == "GPU lane 0: flight 2 waits for landing 1 (its preparation queued on that ledger)"));
    }
}
