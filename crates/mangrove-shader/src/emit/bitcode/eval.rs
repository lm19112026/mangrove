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

/// Evaluates `m` if a [`capture`] is running on this thread.
pub(crate) fn observe(m: &Module) {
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
    /// A handle, a pointer, an undefined value.
    Opaque,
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
            V::Global(_) | V::Func(_) => Ok(Val::Opaque),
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
                let zero = if short.ends_with(".f32") {
                    Val::F(0.0)
                } else {
                    int32(0)
                };
                Val::Agg(vec![
                    zero.clone(),
                    zero.clone(),
                    zero.clone(),
                    zero,
                    int32(0),
                ])
            }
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
