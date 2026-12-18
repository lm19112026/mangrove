//! A CPU model of one thread of a lowered module, for native tests that check
//! what a translation computes where no D3D12 device is at hand (macOS).
//!
//! Only what straight compute programs need is modelled: integer and float
//! arithmetic, casts, compares, selects, phis and branches, and a few DXIL
//! operations, with every resource answering as [`Env`] says (loads read 0).
//! Stores are recorded. Anything else ends the run with its name, so a test
//! never passes on an operation the model skipped.
//!
//! [`capture`] runs a closure (a translation) and evaluates each module the
//! closure writes ([`observe`], called where the module is written).

use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V};
use std::cell::RefCell;

/// What the resources of the modelled thread hold.
#[derive(Clone, Debug, Default)]
pub(crate) struct Env {
    /// What every `getDimensions` returns (a null view: all 0).
    pub dims: [u32; 4],
    /// Non-zero: every load answers a dword of its offset and index, the
    /// same each time and for every lane (like memory no one writes).
    pub noise: u32,
}

/// One store a run made: the operation's name, its offset or index
/// argument, the values and the write mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Store {
    pub op: String,
    pub at: u32,
    pub values: Vec<u32>,
    pub mask: u8,
}

impl Store {
    /// The dwords of a raw store, by byte offset (the masked channels).
    fn dwords(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.values
            .iter()
            .enumerate()
            .filter(|(k, _)| self.mask >> k & 1 == 1)
            .map(|(k, &v)| (self.at + 4 * k as u32, v))
    }
}

/// Stores of a run, in order.
#[derive(Clone, Debug, Default)]
pub(crate) struct Run {
    pub stores: Vec<Store>,
}

impl Run {
    /// The dword a raw store left at byte `at`, the last one there.
    pub fn dword(&self, at: u32) -> Option<u32> {
        self.stores
            .iter()
            .flat_map(Store::dwords)
            .filter(|&(a, _)| a == at)
            .map(|(_, v)| v)
            .last()
    }
}

/// A capture in progress: its resources and the runs so far.
type Capture = (Env, Vec<Result<Run, String>>);

thread_local! {
    static HOOK: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

/// Runs `f` and evaluates every module it writes on this thread under `env`.
pub(crate) fn capture<R>(env: Env, f: impl FnOnce() -> R) -> (R, Vec<Result<Run, String>>) {
    HOOK.with(|h| *h.borrow_mut() = Some((env, Vec::new())));
    let r = f();
    let runs = HOOK
        .with(|h| h.borrow_mut().take())
        .map_or_else(Vec::new, |(_, runs)| runs);
    (r, runs)
}

thread_local! {
    static GRAB: RefCell<Option<Option<Module>>> = const { RefCell::new(None) };
}

/// Runs `f` and keeps the last module it writes on this thread.
pub(crate) fn grab<R>(f: impl FnOnce() -> R) -> (R, Option<Module>) {
    GRAB.with(|g| *g.borrow_mut() = Some(None));
    let r = f();
    let m = GRAB.with(|g| g.borrow_mut().take()).flatten();
    (r, m)
}

/// Evaluates `m` if a [`capture`] is running on this thread.
pub(crate) fn observe(m: &Module) {
    GRAB.with(|g| {
        if let Some(slot) = g.borrow_mut().as_mut() {
            *slot = Some(m.clone());
        }
    });
    let env = HOOK.with(|h| h.borrow().as_ref().map(|(env, _)| env.clone()));
    if let Some(env) = env {
        let run = run(m, &env);
        HOOK.with(|h| {
            if let Some((_, runs)) = h.borrow_mut().as_mut() {
                runs.push(run);
            }
        });
    }
}

#[derive(Clone, Debug)]
enum Val {
    /// An integer of `bits` bits, kept masked.
    Int(u64, u32),
    F(f32),
    Agg(Vec<Val>),
    /// A handle, an undefined value.
    Opaque,
    /// Element `.1` of group-shared array `.0`.
    Ptr(u32, u32),
}

impl Val {
    fn int(&self) -> Result<u64, String> {
        match self {
            Val::Int(x, _) => Ok(*x),
            v => Err(format!("{v:?} where an integer was expected")),
        }
    }
    fn f(&self) -> Result<f32, String> {
        match self {
            Val::F(x) => Ok(*x),
            v => Err(format!("{v:?} where a float was expected")),
        }
    }
    fn u32(&self) -> Result<u32, String> {
        match self {
            Val::Int(x, _) => Ok(*x as u32),
            Val::F(x) => Ok(x.to_bits()),
            v => Err(format!("{v:?} where a dword was expected")),
        }
    }
}

fn mask(x: u64, bits: u32) -> u64 {
    if bits >= 64 {
        x
    } else {
        x & ((1u64 << bits) - 1)
    }
}

fn signed(x: u64, bits: u32) -> i64 {
    let s = 64 - bits.min(64);
    ((x << s) as i64) >> s
}

struct Thread<'a> {
    m: &'a Module,
    env: &'a Env,
    vals: Vec<Option<Val>>,
    run: Run,
}

impl Thread<'_> {
    fn bits(&self, ty: super::Ty) -> Option<u32> {
        match self.m.types[ty.0 as usize] {
            TypeDef::Int(b) => Some(b),
            _ => None,
        }
    }

    fn constant(&self, i: u32) -> Val {
        let (ty, c) = &self.m.consts[i as usize];
        match c {
            Const::Int(x) => {
                let b = self.bits(*ty).unwrap_or(64);
                Val::Int(mask(*x as u64, b), b)
            }
            Const::Float(bits) => Val::F(f32::from_bits(*bits)),
            Const::Undef => match self.bits(*ty) {
                Some(b) => Val::Int(0, b),
                None if matches!(self.m.types[ty.0 as usize], TypeDef::Float) => Val::F(0.0),
                None => Val::Opaque,
            },
            Const::Aggregate(ids) => Val::Agg(ids.iter().map(|&k| self.constant(k)).collect()),
        }
    }

    fn get(&self, v: V) -> Result<Val, String> {
        match v {
            V::Const(i) => Ok(self.constant(i)),
            V::Inst(i) => self.vals[i as usize]
                .clone()
                .ok_or_else(|| format!("instruction {i} read before it ran")),
            V::Global(g) => Ok(Val::Ptr(g, 0)),
            V::Func(_) => Ok(Val::Opaque),
        }
    }

    fn bin(&self, op: Bin, a: Val, b: Val) -> Result<Val, String> {
        if let (Val::F(a), Val::F(b)) = (&a, &b) {
            return Ok(Val::F(match op {
                Bin::Add => a + b,
                Bin::Sub => a - b,
                Bin::Mul => a * b,
                Bin::SDiv | Bin::UDiv => a / b,
                _ => return Err(format!("float {op:?}")),
            }));
        }
        let Val::Int(x, bits) = a else {
            return Err(format!("{op:?} of {a:?}"));
        };
        let y = b.int()?;
        let sh = (y & 63) as u32;
        let r = match op {
            Bin::Add => x.wrapping_add(y),
            Bin::Sub => x.wrapping_sub(y),
            Bin::Mul => x.wrapping_mul(y),
            Bin::UDiv => x.checked_div(y).unwrap_or(0),
            Bin::SDiv => {
                let (sx, sy) = (signed(x, bits), signed(y, bits));
                if sy == 0 {
                    0
                } else {
                    sx.wrapping_div(sy) as u64
                }
            }
            Bin::URem => x.checked_rem(y).unwrap_or(0),
            Bin::Shl => {
                if sh >= bits {
                    0
                } else {
                    x << sh
                }
            }
            Bin::LShr => {
                if sh >= bits {
                    0
                } else {
                    x >> sh
                }
            }
            Bin::AShr => (signed(x, bits) >> sh.min(bits - 1)) as u64,
            Bin::And => x & y,
            Bin::Or => x | y,
            Bin::Xor => x ^ y,
        };
        Ok(Val::Int(mask(r, bits), bits))
    }

    fn cast(&self, op: Cast, v: Val, to: super::Ty) -> Result<Val, String> {
        let to_bits = self.bits(to);
        Ok(match (op, v, to_bits) {
            (Cast::Trunc | Cast::ZExt, Val::Int(x, _), Some(b)) => Val::Int(mask(x, b), b),
            (Cast::SExt, Val::Int(x, from), Some(b)) => {
                Val::Int(mask(signed(x, from) as u64, b), b)
            }
            (Cast::FpToUi, Val::F(f), Some(b)) => Val::Int(mask(f as u64, b), b),
            (Cast::FpToSi, Val::F(f), Some(b)) => Val::Int(mask(f as i64 as u64, b), b),
            (Cast::UiToFp, Val::Int(x, _), None) => Val::F(x as f32),
            (Cast::SiToFp, Val::Int(x, bits), None) => Val::F(signed(x, bits) as f32),
            (Cast::Bitcast, Val::Int(x, 32), None) => Val::F(f32::from_bits(x as u32)),
            (Cast::Bitcast, Val::F(f), Some(32)) => Val::Int(u64::from(f.to_bits()), 32),
            (Cast::Bitcast, v, _) => v,
            (op, v, _) => return Err(format!("{op:?} of {v:?}")),
        })
    }

    fn cmp(&self, pred: u8, a: Val, b: Val) -> Result<Val, String> {
        use super::pred::*;
        let t = match (a, b) {
            (Val::F(x), Val::F(y)) => {
                let un = x.is_nan() || y.is_nan();
                match pred {
                    FALSE => false,
                    OEQ => !un && x == y,
                    OGT => !un && x > y,
                    OGE => !un && x >= y,
                    OLT => !un && x < y,
                    OLE => !un && x <= y,
                    // ONE, which the translation does not emit (`pred`).
                    6 => !un && x != y,
                    ORD => !un,
                    UNO => un,
                    UEQ => un || x == y,
                    UGT => un || x > y,
                    UGE => un || x >= y,
                    ULT => un || x < y,
                    ULE => un || x <= y,
                    UNE => un || x != y,
                    TRUE => true,
                    p => return Err(format!("float compare {p}")),
                }
            }
            (Val::Int(x, bits), b) => {
                let y = b.int()?;
                let (sx, sy) = (signed(x, bits), signed(y, bits));
                match pred {
                    EQ => x == y,
                    NE => x != y,
                    IUGT => x > y,
                    IUGE => x >= y,
                    IULT => x < y,
                    IULE => x <= y,
                    SGT => sx > sy,
                    SGE => sx >= sy,
                    SLT => sx < sy,
                    SLE => sx <= sy,
                    p => return Err(format!("integer compare {p}")),
                }
            }
            (a, _) => return Err(format!("compare of {a:?}")),
        };
        Ok(Val::Int(u64::from(t), 1))
    }

    fn call(&mut self, f: u32, args: &[Val]) -> Result<Val, String> {
        let name = self.m.funcs[f as usize].name.as_str();
        let short = name
            .strip_prefix("dx.op.")
            .ok_or_else(|| format!("a call of {name}"))?;
        let kind = short.split('.').next().unwrap_or(short);
        let int32 = |x: u32| Val::Int(u64::from(x), 32);
        Ok(match kind {
            "createHandle"
            | "createHandleFromBinding"
            | "createHandleFromHeap"
            | "annotateHandle" => Val::Opaque,
            "threadId" | "groupId" | "threadIdInGroup" | "flattenedThreadIdInGroup" => int32(0),
            "getDimensions" => Val::Agg(self.env.dims.iter().map(|&d| int32(d)).collect()),
            "cbufferLoadLegacy" | "cbufferLoad" | "bufferLoad" | "rawBufferLoad"
            | "textureLoad" => {
                let mut zero = if short.ends_with(".f32") {
                    Val::F(0.0)
                } else {
                    int32(0)
                };
                if self.env.noise != 0 && !short.ends_with(".f32") {
                    let mut h = u64::from(self.env.noise).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    for a in args.iter().skip(2).take(2) {
                        h = (h ^ a.int().unwrap_or(0)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        h ^= h >> 29;
                    }
                    zero = int32((h >> 20) as u32 & 0xFFFF);
                }
                Val::Agg(vec![
                    zero.clone(),
                    zero.clone(),
                    zero.clone(),
                    zero,
                    int32(0),
                ])
            }
            "unary" => match args[0].int()? {
                6 => Val::F(args[1].f()?.abs()),
                op => return Err(format!("dx.op.unary opcode {op}")),
            },
            "binary" => {
                let op = args[0].int()?;
                match op {
                    35 => Val::F(args[1].f()?.max(args[2].f()?)),
                    36 => Val::F(args[1].f()?.min(args[2].f()?)),
                    37..=40 => {
                        let (Val::Int(a, bits), Val::Int(b, _)) = (&args[1], &args[2]) else {
                            return Err(format!("binary {op} of non-integers"));
                        };
                        let (sa, sb) = (signed(*a, *bits), signed(*b, *bits));
                        let r = match op {
                            37 => sa.max(sb) as u64,
                            38 => sa.min(sb) as u64,
                            39 => *a.max(b),
                            _ => *a.min(b),
                        };
                        Val::Int(mask(r, *bits), *bits)
                    }
                    _ => return Err(format!("dx.op.binary opcode {op}")),
                }
            }
            "rawBufferStore" | "bufferStore" => {
                let values = args[4..8].iter().map(Val::u32).collect::<Result<_, _>>()?;
                self.run.stores.push(Store {
                    op: kind.to_string(),
                    at: args[2].u32()?,
                    values,
                    mask: args[8].int()? as u8,
                });
                Val::Opaque
            }
            // A resource's atomic: the old value, 0 where every resource is.
            "atomicBinOp" | "atomicCompareExchange" => int32(0),
            _ => return Err(format!("{name} is not modelled")),
        })
    }

    fn exec(&mut self, i: u32) -> Result<(), String> {
        let inst = &self.m.insts[i as usize];
        let v = match &inst.op {
            Op::Bin(op, a, b) => self.bin(*op, self.get(*a)?, self.get(*b)?)?,
            Op::Cast(op, a) => self.cast(*op, self.get(*a)?, inst.ty)?,
            Op::Cmp(p, a, b) => self.cmp(*p, self.get(*a)?, self.get(*b)?)?,
            Op::Select(c, t, f) => {
                if self.get(*c)?.int()? & 1 == 1 {
                    self.get(*t)?
                } else {
                    self.get(*f)?
                }
            }
            Op::Extract(agg, k) => match self.get(*agg)? {
                Val::Agg(fields) => fields
                    .get(*k as usize)
                    .cloned()
                    .ok_or_else(|| format!("field {k} of an aggregate"))?,
                v => return Err(format!("extract from {v:?}")),
            },
            Op::Call(f, args) => {
                let args = args
                    .iter()
                    .map(|&a| self.get(a))
                    .collect::<Result<Vec<_>, _>>()?;
                self.call(*f, &args)?
            }
            op => return Err(format!("{op:?} is not modelled")),
        };
        self.vals[i as usize] = Some(v);
        Ok(())
    }
}

/// Runs the module's single function from block 0 to its return.
fn run(m: &Module, env: &Env) -> Result<Run, String> {
    let mut t = Thread {
        m,
        env,
        vals: vec![None; m.insts.len()],
        run: Run::default(),
    };
    let (mut block, mut from) = (0usize, usize::MAX);
    for _ in 0..1_000_000 {
        let b = &m.blocks[block];
        // Phis read the values of the block left, all at once.
        let mut incoming = Vec::new();
        for &p in &b.phis {
            let Op::Phi(ins) = &m.insts[p as usize].op else {
                unreachable!()
            };
            let (v, _) = ins
                .iter()
                .find(|(_, pred)| *pred == from)
                .ok_or_else(|| format!("phi {p} has no value from block {from}"))?;
            incoming.push((p, t.get(*v)?));
        }
        for (p, v) in incoming {
            t.vals[p as usize] = Some(v);
        }
        for &i in &b.body {
            t.exec(i)?;
        }
        from = block;
        block = match b
            .term
            .ok_or_else(|| format!("block {block} has no terminator"))?
        {
            Term::Ret => return Ok(t.run),
            Term::Br(next) => next,
            Term::CondBr(c, yes, no) => {
                if t.get(c)?.int()? & 1 == 1 {
                    yes
                } else {
                    no
                }
            }
        };
    }
    Err("no return after a million blocks".into())
}

// ---- a whole group ----

/// A group of threads to run together: host waves of `wave` lanes (the
/// thread with flat id `t` is lane `t % wave` of wave `t / wave`), their
/// group-shared arrays, and the group barrier.
#[derive(Clone, Debug)]
pub(crate) struct Group {
    /// Threads per dimension (a group of one row: `[n, 1, 1]`).
    pub threads: [u32; 3],
    pub wave: u32,
    /// Picks the order the waves run in between synchronisations.
    pub seed: u64,
    /// Group barriers do nothing (a mutation check: the race finder must
    /// then find what the barriers kept apart).
    pub skip_barriers: bool,
}

/// What a group's run left.
#[derive(Clone, Debug, Default)]
pub(crate) struct GroupRun {
    /// The dwords raw stores wrote, by byte offset.
    pub out: std::collections::BTreeMap<u32, u32>,
    /// Group-shared accesses by different waves between two group barriers
    /// that conflict (a write against a read or a write of another value,
    /// atomics against plain accesses), as the run found them.
    pub races: Vec<String>,
    /// Group barriers the threads passed (once each, not per thread).
    #[allow(dead_code)]
    pub barriers: usize,
    /// The most instructions (to the slice) one thread ran: a thread that
    /// waited out a spin ran a lot.
    pub max_steps: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum At {
    Run,
    /// Waiting at the wave operation `inst`.
    Wave(u32),
    Barrier,
    Done,
}

struct Lane<'a> {
    /// Instructions the lane has run in all its slices (a lane that waits
    /// on another by spinning yields after each slice).
    steps: u64,
    t: Thread<'a>,
    block: usize,
    pc: usize,
    from: usize,
    at: At,
    id: u32,
}

/// Who touched a group-shared dword since the last barrier.
#[derive(Default)]
struct Touch {
    readers: u64,
    writers: u64,
    atomics: u64,
    value: Option<u32>,
}

struct Shared {
    arrays: Vec<Vec<u32>>,
    touched: std::collections::HashMap<(u32, u32), Touch>,
    out: std::collections::BTreeMap<u32, u32>,
    races: Vec<String>,
}

impl Shared {
    /// Notes an access by wave `w`; `kind` 0 read, 1 write, 2 atomic.
    fn touch(&mut self, g: u32, i: u32, w: u32, kind: u8, value: u32) {
        let t = self.touched.entry((g, i)).or_default();
        let me = 1u64 << w;
        let others = |m: u64| m & !me != 0;
        let clash = match kind {
            0 => others(t.writers) || others(t.atomics),
            1 => {
                others(t.readers)
                    || others(t.atomics)
                    || (others(t.writers) && t.value != Some(value))
            }
            _ => others(t.readers) || others(t.writers),
        };
        if clash && self.races.len() < 8 {
            self.races.push(format!(
                "wave {w} {} of group-shared array {g} element {i} meets readers {:#x}, writers {:#x}, atomics {:#x}",
                ["read", "write", "atomic"][kind as usize],
                t.readers,
                t.writers,
                t.atomics
            ));
        }
        match kind {
            0 => t.readers |= me,
            1 => {
                t.writers |= me;
                t.value = Some(value);
            }
            _ => t.atomics |= me,
        }
    }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Runs the module's function on every thread of `group` to the end and
/// returns the output and what the run found out about the exchanges. A
/// wave operation runs when every lane of its wave that has not left is
/// waiting at the same one; a group barrier when every thread that has not
/// left waits at one. Anything the model lacks ends the run with its name.
pub(crate) fn run_group(m: &Module, env: &Env, group: &Group) -> Result<GroupRun, String> {
    let n = group.threads.iter().product::<u32>();
    let mut lanes: Vec<Lane<'_>> = (0..n)
        .map(|id| Lane {
            t: Thread {
                m,
                env,
                vals: vec![None; m.insts.len()],
                run: Run::default(),
            },
            block: 0,
            pc: 0,
            from: usize::MAX,
            at: At::Run,
            id,
            steps: 0,
        })
        .collect();
    let mut sh = Shared {
        arrays: m
            .globals
            .iter()
            .map(|g| match m.types[g.ty.0 as usize] {
                TypeDef::Array(len, _) => vec![0; len as usize],
                _ => vec![0; 1],
            })
            .collect(),
        touched: Default::default(),
        out: Default::default(),
        races: Vec::new(),
    };
    let waves = n.div_ceil(group.wave);
    let mut rng = group.seed;
    let mut barriers = 0;
    for l in &mut lanes {
        enter(l, m)?;
    }
    for round in 0..2_000_000u32 {
        // Every runnable lane runs to its next synchronisation, the waves
        // in an order the seed picks.
        let mut order: Vec<u32> = (0..waves).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, (splitmix(&mut rng) % (i as u64 + 1)) as usize);
        }
        let mut progressed = false;
        for &w in &order {
            for id in w * group.wave..((w + 1) * group.wave).min(n) {
                let l = &mut lanes[id as usize];
                if l.at == At::Run {
                    advance(l, m, group, &mut sh)?;
                    progressed = true;
                }
            }
        }
        // Wave operations.
        for &w in &order {
            let ids: Vec<usize> = (w * group.wave..((w + 1) * group.wave).min(n))
                .map(|i| i as usize)
                .collect();
            let waiting: Vec<usize> = ids
                .iter()
                .copied()
                .filter(|&i| matches!(lanes[i].at, At::Wave(_)))
                .collect();
            if waiting.is_empty() || ids.iter().any(|&i| lanes[i].at == At::Run) {
                continue;
            }
            let At::Wave(first) = lanes[waiting[0]].at else {
                unreachable!()
            };
            if waiting.iter().any(|&i| lanes[i].at != At::Wave(first)) {
                return Err(format!(
                    "wave {w}: lanes wait at different wave operations ({:?})",
                    waiting.iter().map(|&i| lanes[i].at).collect::<Vec<_>>()
                ));
            }
            wave_op(&mut lanes, &waiting, m, first, group.wave)?;
            for &i in &waiting {
                lanes[i].at = At::Run;
                lanes[i].pc += 1;
            }
            progressed = true;
        }
        if progressed {
            continue;
        }
        if lanes.iter().all(|l| l.at == At::Done) {
            return Ok(GroupRun {
                out: sh.out,
                races: sh.races,
                barriers,
                max_steps: lanes.iter().map(|l| l.steps).max().unwrap_or(0),
            });
        }
        let live: Vec<&Lane<'_>> = lanes.iter().filter(|l| l.at != At::Done).collect();
        if live.iter().all(|l| l.at == At::Barrier) {
            barriers += 1;
            sh.touched.clear();
            for l in &mut lanes {
                if l.at == At::Barrier {
                    l.at = At::Run;
                    l.pc += 1;
                }
            }
            continue;
        }
        return Err(format!(
            "deadlock in round {round}: lanes wait at {:?}",
            live.iter()
                .map(|l| (l.id, l.at))
                .take(8)
                .collect::<Vec<_>>()
        ));
    }
    Err("no end after two million rounds".into())
}

/// Phis of the block a lane has entered, all at once.
fn enter(l: &mut Lane<'_>, m: &Module) -> Result<(), String> {
    let b = &m.blocks[l.block];
    let mut incoming = Vec::new();
    for &p in &b.phis {
        let Op::Phi(ins) = &m.insts[p as usize].op else {
            unreachable!()
        };
        let (v, _) = ins
            .iter()
            .find(|(_, pred)| *pred == l.from)
            .ok_or_else(|| format!("phi {p} has no value from block {}", l.from))?;
        incoming.push((p, l.t.get(*v)?));
    }
    for (p, v) in incoming {
        l.t.vals[p as usize] = Some(v);
    }
    l.pc = 0;
    Ok(())
}

fn advance(l: &mut Lane<'_>, m: &Module, g: &Group, sh: &mut Shared) -> Result<(), String> {
    let wave = l.id / g.wave;
    let int32 = |x: u32| Val::Int(u64::from(x), 32);
    for _ in 0..SLICE {
        let b = &m.blocks[l.block];
        if l.pc >= b.body.len() {
            let next = match b.term.ok_or("a block without a terminator")? {
                Term::Ret => {
                    l.at = At::Done;
                    return Ok(());
                }
                Term::Br(next) => next,
                Term::CondBr(c, yes, no) => {
                    if l.t.get(c)?.int()? & 1 == 1 {
                        yes
                    } else {
                        no
                    }
                }
            };
            l.from = l.block;
            l.block = next;
            enter(l, m)?;
            continue;
        }
        let i = b.body[l.pc];
        let inst = &m.insts[i as usize];
        let result = match &inst.op {
            Op::Call(f, args) => {
                let name = m.funcs[*f as usize].name.as_str();
                let args = args
                    .iter()
                    .map(|&a| l.t.get(a))
                    .collect::<Result<Vec<_>, _>>()?;
                match name.strip_prefix("dx.op.").unwrap_or(name) {
                    "barrier" => {
                        if args[1].int()? & 1 == 1 && !g.skip_barriers {
                            l.at = At::Barrier;
                            return Ok(());
                        }
                        None
                    }
                    n if n.starts_with("waveActive")
                        || n == "waveIsFirstLane"
                        || n.starts_with("wavePrefix")
                        || n == "waveReadLaneAt.i32"
                        || n == "waveReadLaneFirst.i32" =>
                    {
                        l.at = At::Wave(i);
                        return Ok(());
                    }
                    "waveGetLaneIndex" => Some(int32(l.id % g.wave)),
                    "flattenedThreadIdInGroup.i32" => Some(int32(l.id)),
                    "threadIdInGroup.i32" => {
                        let [x, y, _] = g.threads;
                        Some(int32(match args[1].int()? {
                            0 => l.id % x,
                            1 => l.id / x % y,
                            _ => l.id / (x * y),
                        }))
                    }
                    "unaryBits.i32" => {
                        let x = args[1].u32()?;
                        Some(int32(match args[0].int()? {
                            31 => x.count_ones(),
                            32 => {
                                if x == 0 {
                                    u32::MAX
                                } else {
                                    x.trailing_zeros()
                                }
                            }
                            33 => {
                                if x == 0 {
                                    u32::MAX
                                } else {
                                    x.leading_zeros()
                                }
                            }
                            op => return Err(format!("unaryBits opcode {op}")),
                        }))
                    }
                    "tertiary.f32" => {
                        let (a, b, c) = (args[1].f()?, args[2].f()?, args[3].f()?);
                        Some(Val::F(match args[0].int()? {
                            46 => a * b + c,
                            47 => a.mul_add(b, c),
                            op => return Err(format!("tertiary.f32 opcode {op}")),
                        }))
                    }
                    "rawBufferStore.i32" => {
                        let (at, mask) = (args[2].u32()?, args[8].int()? as u8);
                        for k in 0..4u32 {
                            if mask >> k & 1 == 1 {
                                sh.out.insert(at + 4 * k, args[4 + k as usize].u32()?);
                            }
                        }
                        None
                    }
                    _ => {
                        l.t.exec(i)?;
                        l.pc += 1;
                        continue;
                    }
                }
            }
            Op::Gep(_, base, idx) => {
                let Val::Ptr(arr, _) = l.t.get(*base)? else {
                    return Err("a getelementptr from something that is not an array".into());
                };
                Some(Val::Ptr(
                    arr,
                    idx.last().map_or(Ok(0), |&v| l.t.get(v)?.u32())?,
                ))
            }
            Op::Load(p) => {
                let Val::Ptr(arr, at) = l.t.get(*p)? else {
                    return Err("a load through something that is not an array element".into());
                };
                let v = *sh.arrays[arr as usize]
                    .get(at as usize)
                    .ok_or(format!("load past the end of array {arr}: {at}"))?;
                sh.touch(arr, at, wave, 0, v);
                Some(Val::Int(u64::from(v), 32))
            }
            Op::Store(p, v) => {
                let Val::Ptr(arr, at) = l.t.get(*p)? else {
                    return Err("a store through something that is not an array element".into());
                };
                let v = l.t.get(*v)?.u32()?;
                *sh.arrays[arr as usize]
                    .get_mut(at as usize)
                    .ok_or(format!("store past the end of array {arr}: {at}"))? = v;
                sh.touch(arr, at, wave, 1, v);
                None
            }
            Op::AtomicRmw(op, p, v) => {
                let Val::Ptr(arr, at) = l.t.get(*p)? else {
                    return Err("an atomic through something that is not an array element".into());
                };
                let v = l.t.get(*v)?.u32()?;
                let cell = sh.arrays[arr as usize]
                    .get_mut(at as usize)
                    .ok_or("atomic past the end")?;
                let old = *cell;
                *cell = match op {
                    super::Rmw::Xchg => v,
                    super::Rmw::Add => old.wrapping_add(v),
                    super::Rmw::And => old & v,
                    super::Rmw::Or => old | v,
                    super::Rmw::Xor => old ^ v,
                    super::Rmw::UMax => old.max(v),
                    super::Rmw::UMin => old.min(v),
                    op => return Err(format!("atomic {op:?}")),
                };
                sh.touch(arr, at, wave, 2, 0);
                Some(Val::Int(u64::from(old), 32))
            }
            _ => {
                l.t.exec(i)?;
                l.pc += 1;
                continue;
            }
        };
        if let Some(v) = result {
            l.t.vals[i as usize] = Some(v);
        }
        l.pc += 1;
    }
    // A slice over: the lane runs on at the next round, after the others
    // had theirs (what a spin on another wave's words needs).
    l.steps += u64::from(SLICE);
    if l.steps > 400_000_000 {
        return Err("a thread ran two hundred million instructions without leaving".into());
    }
    Ok(())
}

/// Instructions a lane runs before the others get their turn.
const SLICE: u32 = 400;

/// Runs the wave operation `inst` for the `waiting` lanes of one wave (all
/// the lanes of it that have not left), and gives each its result.
fn wave_op(
    lanes: &mut [Lane<'_>],
    waiting: &[usize],
    m: &Module,
    inst: u32,
    wave: u32,
) -> Result<(), String> {
    let Op::Call(f, _) = &m.insts[inst as usize].op else {
        unreachable!()
    };
    let name = m.funcs[*f as usize].name.clone();
    let name = name.strip_prefix("dx.op.").unwrap_or(&name);
    let Op::Call(_, arg_vals) = &m.insts[inst as usize].op else {
        unreachable!()
    };
    // Each waiting lane's arguments.
    let mut args = Vec::new();
    for &i in waiting {
        let a = arg_vals
            .iter()
            .map(|&a| lanes[i].t.get(a))
            .collect::<Result<Vec<_>, _>>()?;
        args.push(a);
    }
    let lane_of = |i: usize| (lanes[i].id % wave) as usize;
    let int32 = |x: u32| Val::Int(u64::from(x), 32);
    let mut results: Vec<Val> = Vec::new();
    match name {
        "waveActiveBallot" => {
            let mut mask = 0u32;
            for (k, &i) in waiting.iter().enumerate() {
                if args[k][1].int()? & 1 == 1 {
                    mask |= 1 << lane_of(i);
                }
            }
            for _ in waiting {
                results.push(Val::Agg(vec![int32(mask), int32(0), int32(0), int32(0)]));
            }
        }
        "waveActiveOp.i32" | "waveActiveOp.f32" | "wavePrefixOp.i32" | "wavePrefixOp.f32" => {
            let float = name.ends_with(".f32");
            let prefix = name.starts_with("wavePrefix");
            let op = args[0][2].int()?;
            let unsigned = args[0].get(3).map_or(Ok(0), Val::int)? == 1;
            // Lane order.
            let mut order: Vec<usize> = (0..waiting.len()).collect();
            order.sort_by_key(|&k| lane_of(waiting[k]));
            let combine = |a: Val, b: Val| -> Result<Val, String> {
                Ok(match (a, b) {
                    (Val::F(a), Val::F(b)) => Val::F(match op {
                        0 => a + b,
                        1 => a * b,
                        2 => a.min(b),
                        3 => a.max(b),
                        _ => return Err(format!("float wave op {op}")),
                    }),
                    (Val::Int(a, bits), Val::Int(b, _)) => {
                        let (sa, sb) = (signed(a, bits), signed(b, bits));
                        Val::Int(
                            mask(
                                match op {
                                    0 => a.wrapping_add(b),
                                    1 => a.wrapping_mul(b),
                                    2 => {
                                        if unsigned {
                                            a.min(b)
                                        } else {
                                            sa.min(sb) as u64
                                        }
                                    }
                                    3 => {
                                        if unsigned {
                                            a.max(b)
                                        } else {
                                            sa.max(sb) as u64
                                        }
                                    }
                                    4 => a & b,
                                    5 => a | b,
                                    6 => a ^ b,
                                    _ => return Err(format!("wave op {op}")),
                                },
                                bits,
                            ),
                            bits,
                        )
                    }
                    (a, b) => return Err(format!("wave op of {a:?} and {b:?}")),
                })
            };
            let identity = |op: u64| -> Val {
                match (float, op) {
                    (true, 1) => Val::F(1.0),
                    (true, _) => Val::F(0.0),
                    (false, 1) => int32(1),
                    (false, _) => int32(0),
                }
            };
            if prefix {
                results = vec![identity(op); waiting.len()];
                let mut acc: Option<Val> = None;
                for &k in &order {
                    results[k] = acc.clone().unwrap_or_else(|| identity(op));
                    let x = args[k][1].clone();
                    acc = Some(match acc {
                        Some(a) => combine(a, x)?,
                        None => x,
                    });
                }
            } else {
                let mut acc: Option<Val> = None;
                for &k in &order {
                    let x = args[k][1].clone();
                    acc = Some(match acc {
                        Some(a) => combine(a, x)?,
                        None => x,
                    });
                }
                results = vec![acc.unwrap_or_else(|| identity(op)); waiting.len()];
            }
        }
        "waveIsFirstLane" => {
            let first = (0..waiting.len())
                .min_by_key(|&k| lane_of(waiting[k]))
                .ok_or("no lanes")?;
            results = (0..waiting.len())
                .map(|k| Val::Int(u64::from(k == first), 1))
                .collect();
        }
        "waveReadLaneFirst.i32" | "waveReadLaneFirst.f32" => {
            let first = (0..waiting.len())
                .min_by_key(|&k| lane_of(waiting[k]))
                .ok_or("no lanes")?;
            results = vec![args[first][1].clone(); waiting.len()];
        }
        "waveReadLaneAt.i32" | "waveReadLaneAt.f32" => {
            for k in 0..waiting.len() {
                let want = args[k][2].int()? as usize;
                let from = (0..waiting.len()).find(|&j| lane_of(waiting[j]) == want);
                results.push(match from {
                    Some(j) => args[j][1].clone(),
                    None => int32(0),
                });
            }
        }
        _ => return Err(format!("{name} is not modelled")),
    }
    for (k, &i) in waiting.iter().enumerate() {
        lanes[i].t.vals[inst as usize] = Some(results[k].clone());
    }
    Ok(())
}
