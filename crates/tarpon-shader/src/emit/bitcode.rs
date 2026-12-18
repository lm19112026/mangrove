//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;

use crate::structure::Map;
pub(crate) mod branches;
#[cfg(test)]
pub(crate) mod eval;
pub(crate) mod merges;
mod no_denormal;
pub(crate) mod sink;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    /// `half`: native 16-bit floats ([`Uses::native16`]).
    Half,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
#[cfg_attr(test, derive(Clone))]
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// The fast-math flag allowing a division to be a reciprocal (LLVM 3.7's
/// `arcp`, bit 4 of a binary operation's flags operand).
pub(crate) const ALLOW_RECIPROCAL: u64 = 1 << 4;

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

impl Bin {
    /// Whether `self`, on an integer type, is pure and non-trapping
    /// (safe for intra-block CSE on identical SSA operands).
    fn is_pure_int(self) -> bool {
        !matches!(self, Self::UDiv | Self::SDiv | Self::URem)
    }
}

/// Bounded backward scan window within a single basic block for local CSE.
/// Caps both module-build time and live-range growth.
const LOCAL_CSE_WINDOW: usize = 64;

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    // (no Sub = 2: DXIL has no atomic subtraction, and the card's compiler
    // refuses one on LDS; see Lower::lds_sub)
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // 6 (ONE) is not emitted: the AMD D3D12 driver treats it as UNE, so
    // `v_cmp_lg` lowers as OLT | OGT instead.
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

#[cfg_attr(test, derive(Clone))]
struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

#[cfg_attr(test, derive(Clone))]
enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: Map<TypeDef, u32>,
    consts: Vec<(Ty, Const)>,
    const_ids: Map<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: HashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    /// Blocks whose end moved to another block ([`Module::forward`]).
    forwarded: Map<usize, usize>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// Structures chosen between by a condition: `(cond, other)` by the
    /// one taken where `cond` holds. [`Module::extract`] chooses the field.
    pub chosen: Map<V, (V, V)>,
    /// Loads whose first four fields may lie on the next page of title
    /// memory: per field, the condition under which it does and the load
    /// (of that one dword, through that page's view) whose first field is
    /// then taken instead. [`Module::extract`] chooses.
    pub tails: Map<V, [Option<(V, V)>; 4]>,
    /// Fast-math flags of floating-point binary operations, by instruction
    /// (LLVM 3.7's bits: 1 unsafe algebra, 2 no NaNs, 4 no infinities, 8 no
    /// signed zeros, 16 allow reciprocal); none for the others.
    fmf: Map<u32, u64>,
    /// Loads whose fields read 0 unless a condition holds: per field, the
    /// condition (`lower::records`, a view's dwords past its end).
    /// [`Module::extract`] chooses.
    pub zeroed: Map<V, [Option<V>; 4]>,
    /// Read-only calls that load what the console's scalar memory loads
    /// (`s_buffer_load`, `s_load`) read, by instruction: `bitcode::sink`
    /// moves them to their uses (`TARPON_SHADER_REGPRESS`).
    pub scalar_reads: crate::structure::Set<u32>,
}

impl Module {
    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = self.types.len() as u32;
        self.types.push(def.clone());
        self.type_ids.insert(def, t);
        Ty(t)
    }

    pub fn void(&mut self) -> Ty {
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        self.ty(TypeDef::Float)
    }
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        // The key is built once and only copied on a miss: a hit (the common
        // case) must not clone an aggregate's fields.
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    #[cfg(test)]
    pub fn has_function(&self, name: &str) -> bool {
        self.func_ids.contains_key(name)
    }

    #[cfg(test)]
    pub fn has_i32_const(&self, v: u32) -> bool {
        let want = Const::Int(i64::from(v as i32));
        self.consts.iter().any(|(_, c)| *c == want)
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    /// How many blocks the function has so far.
    /// The number of instructions made so far.
    pub(crate) fn inst_count(&self) -> usize {
        self.insts.len()
    }

    /// Tags the read-only calls made since instruction `first` as scalar
    /// memory reads ([`Module::scalar_reads`]).
    pub(crate) fn tag_scalar_reads(&mut self, first: usize) {
        for i in first..self.insts.len() {
            if let Op::Call(f, _) = self.insts[i].op
                && self.funcs[f as usize].attr == Some(Attr::ReadOnly)
            {
                self.scalar_reads.insert(i as u32);
            }
        }
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        let block = self.end_of(block);
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    /// The block `block` now ends in: where code added to it goes after a
    /// [`Module::forward`].
    pub fn end_of(&self, mut block: usize) -> usize {
        while let Some(&next) = self.forwarded.get(&block) {
            block = next;
        }
        block
    }

    /// Moves the end of `block` to `to` (a block that follows it): what is
    /// added to `block` from here on, instructions and its terminator, goes
    /// to `to`. For code that holds the block it started in across a wait
    /// that split it.
    pub fn forward(&mut self, block: usize, to: usize) {
        let to = self.end_of(to);
        if block != to {
            self.forwarded.insert(block, to);
            // `block` now leads only to the wait's loop (its terminator): the
            // phis that took values along its old edges take them from `to`.
            let head = match self.blocks[block].term {
                Some(Term::Br(h)) => Some(h),
                _ => None,
            };
            for b in 0..self.blocks.len() {
                if Some(b) == head {
                    continue;
                }
                for k in 0..self.blocks[b].phis.len() {
                    let i = self.blocks[b].phis[k] as usize;
                    if let Op::Phi(ins) = &mut self.insts[i].op {
                        for (_, from) in ins.iter_mut() {
                            if *from == block {
                                *from = to;
                            }
                        }
                    }
                }
            }
        }
    }

    fn find_in_block(&self, block: usize, ty: Ty, matches_op: impl Fn(&Op) -> bool) -> Option<V> {
        let body = &self.blocks[self.end_of(block)].body;
        let start = body.len().saturating_sub(LOCAL_CSE_WINDOW);
        for &i in body[start..].iter().rev() {
            let inst = &self.insts[i as usize];
            if inst.ty == ty && matches_op(&inst.op) {
                return Some(V::Inst(i));
            }
        }
        None
    }

    fn raw_extract(&mut self, block: usize, ty: Ty, agg: V, index: u32) -> V {
        if let Some(prev) = self.find_in_block(
            block,
            ty,
            |op| matches!(*op, Op::Extract(a, k) if a == agg && k == index),
        ) {
            return prev;
        }
        self.push(block, ty, Op::Extract(agg, index))
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        if matches!(self.types[ty.0 as usize], TypeDef::Int(32)) {
            let av = self.int_value(a).map(|x| x as u32);
            let bv = self.int_value(b).map(|x| x as u32);
            match op {
                Bin::Add | Bin::Or | Bin::Xor => {
                    if bv == Some(0) {
                        return a;
                    }
                    if av == Some(0) {
                        return b;
                    }
                }
                Bin::Sub => {
                    if bv == Some(0) {
                        return a;
                    }
                }
                Bin::And => {
                    if bv == Some(u32::MAX) {
                        return a;
                    }
                    if av == Some(u32::MAX) {
                        return b;
                    }
                }
                _ => {}
            }
        }
        if op.is_pure_int()
            && matches!(self.types[ty.0 as usize], TypeDef::Int(_))
            && let Some(prev) = self.find_in_block(
                block,
                ty,
                |prev_op| matches!(*prev_op, Op::Bin(o, x, y) if o == op && x == a && y == b),
            )
        {
            return prev;
        }
        self.push(block, ty, Op::Bin(op, a, b))
    }
    /// [`Module::bin`] of floats with the fast-math flags `flags`.
    pub fn bin_flags(&mut self, block: usize, op: Bin, a: V, b: V, flags: u64) -> V {
        let v = self.bin(block, op, a, b);
        if let V::Inst(i) = v {
            self.fmf.insert(i, flags);
        }
        v
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        if op == Cast::Bitcast
            && matches!(self.types[to.0 as usize], TypeDef::Float | TypeDef::Int(32))
        {
            let from = self.type_of(v);
            if from == to {
                return v;
            }
            if matches!(
                self.types[from.0 as usize],
                TypeDef::Float | TypeDef::Int(32)
            ) && let V::Inst(prev) = v
                && let Op::Cast(Cast::Bitcast, orig) = self.insts[prev as usize].op
                && self.type_of(orig) == to
            {
                return orig;
            }
        }
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        if matches!(pred, pred::EQ..=pred::SLE)
            && matches!(self.types[self.type_of(a).0 as usize], TypeDef::Int(_))
            && let Some(prev) = self.find_in_block(
                block,
                t,
                |prev_op| matches!(*prev_op, Op::Cmp(p, x, y) if p == pred && x == a && y == b),
            )
        {
            return prev;
        }
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        if matches!(self.types[self.type_of(c).0 as usize], TypeDef::Int(1))
            && let Some(cond) = self.int_value(c)
        {
            return if cond != 0 { t } else { f };
        }
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        let x = self.raw_extract(block, ty, agg, index);
        let x = match self.chosen.get(&agg).copied() {
            Some((cond, other)) => {
                let y = self.raw_extract(block, ty, other, index);
                self.select(block, cond, x, y)
            }
            None => x,
        };
        let tail = self
            .tails
            .get(&agg)
            .and_then(|fields| *fields.get(index as usize)?);
        let x = match tail {
            Some((cond, other)) => {
                let y = self.raw_extract(block, ty, other, 0);
                self.select(block, cond, y, x)
            }
            None => x,
        };
        match self
            .zeroed
            .get(&agg)
            .and_then(|fields| *fields.get(index as usize)?)
        {
            Some(inside) => {
                let zero = match self.types[ty.0 as usize] {
                    TypeDef::Float => self.f32(0),
                    _ => self.int_const(ty, 0),
                };
                self.select(block, inside, x, zero)
            }
            None => x,
        }
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        let incoming = incoming
            .into_iter()
            .map(|(v, from)| (v, self.end_of(from)))
            .collect();
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        let block = self.end_of(block);
        self.blocks[block].term = Some(t);
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// Whether body instruction `i` is written even if nothing reads it: it
    /// has effects (stores, atomics, calls of operations that are neither
    /// read-none nor read-only).
    fn rooted(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Call(f, _) => !matches!(
                self.funcs[*f as usize].attr,
                Some(Attr::ReadNone | Attr::ReadOnly)
            ),
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            _ => false,
        }
    }

    /// What the instructions [`Module::write`] writes use, of what the
    /// shader flags declare (which must match it, or the validator refuses
    /// the module: "Flags must match usage").
    pub fn uses(&self) -> Uses {
        self.uses_with_plan(&self.plan())
    }

    fn uses_with_plan(&self, plan: &Plan) -> Uses {
        let wide = |t: Ty| self.types[t.0 as usize] == TypeDef::Int(64);
        let low = |t: Ty| matches!(self.types[t.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut u = Uses::default();
        for b in plan.layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b
                .phis
                .iter()
                .chain(&b.body)
                .filter(|&&i| plan.live[i as usize])
            {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native16 |= low(inst.ty);
                for_each_operand(&inst.op, |v| {
                    u.int64 |= wide(self.type_of(v));
                    u.native16 |= low(self.type_of(v));
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.createHandleFromHeap") {
                    // Arguments: opcode, index, sampler heap, non-uniform.
                    let sampler = args
                        .get(2)
                        .and_then(|&a| self.int_value(a))
                        .is_some_and(|x| x != 0);
                    u.heap |= !sampler;
                    u.sampler_heap |= sampler;
                }
                u.wave |= name.starts_with("dx.op.wave") || name.starts_with("dx.op.quad");
            }
        }
        u
    }

    /// Which instructions are written: those [`Module::rooted`], the
    /// branch conditions, and whatever they read, transitively (a phi or a
    /// value nothing reads is dropped: lowering makes size queries for
    /// descriptor words no path reads, 556 of ActivateRays' 587). A worklist
    /// visits each instruction once, so a long chain of merges costs one
    /// pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in b.body.iter().filter(|&&i| self.rooted(i)) {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// The calls [`Module::write`] writes, in block order.
    pub(crate) fn live_calls(&self) -> Vec<V> {
        let plan = self.plan();
        let mut calls = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if plan.live[i as usize] && matches!(self.insts[i as usize].op, Op::Call(..)) {
                    calls.push(V::Inst(i));
                }
            }
        }
        calls
    }

    /// The function's name and the arguments (the `dx.op` opcode first) of
    /// call `v`; `None` for anything else.
    pub(crate) fn call_parts(&self, v: V) -> Option<(&str, &[V])> {
        let V::Inst(i) = v else { return None };
        match &self.insts[i as usize].op {
            Op::Call(f, args) => Some((&self.funcs[*f as usize].name, args)),
            _ => None,
        }
    }

    /// The value of `v` when it is a sum of integer constants (lowering adds
    /// offsets up unfolded), else `None`.
    pub(crate) fn int_sum(&self, v: V) -> Option<i64> {
        match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Bin(Bin::Add, a, b) => Some(i64::from(
                    (self.int_sum(a)? as i32).wrapping_add(self.int_sum(b)? as i32),
                )),
                _ => None,
            },
            v => self.int_value(v),
        }
    }

    /// The integer fields of the constant aggregate `v`.
    pub(crate) fn aggregate_ints(&self, v: V) -> Option<Vec<i64>> {
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Aggregate(ids) => ids
                .iter()
                .map(|&f| match self.consts[f as usize].1 {
                    Const::Int(x) => Some(x),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    /// A copy of the computation of `v` in `block`, where it stands in a
    /// block that runs first: constants, arithmetic, selects and the calls
    /// `call_ok` names are copied (with their operands, once each, in
    /// `memo`); a phi, a memory access or any other call has no copy, and
    /// the whole computation is refused (`None`).
    pub(crate) fn copy_computation(
        &mut self,
        v: V,
        block: usize,
        memo: &mut Map<V, V>,
        call_ok: &dyn Fn(&str, &[V]) -> bool,
    ) -> Option<V> {
        let V::Inst(i) = v else { return Some(v) };
        if let Some(&done) = memo.get(&v) {
            return Some(done);
        }
        let Inst { ty, op } = self.insts[i as usize].clone();
        let mut ops = Vec::new();
        let mut args_ok = true;
        for_each_operand(&op, |x| ops.push(x));
        let mut copies = Vec::with_capacity(ops.len());
        for x in ops {
            match self.copy_computation(x, block, memo, call_ok) {
                Some(c) => copies.push(c),
                None => {
                    args_ok = false;
                    break;
                }
            }
        }
        if !args_ok {
            return None;
        }
        let mut next = copies.into_iter();
        let mut take = || next.next().expect("an operand");
        let made = match op {
            Op::Bin(o, ..) => {
                let (a, b) = (take(), take());
                self.push(block, ty, Op::Bin(o, a, b))
            }
            Op::Cmp(p, ..) => {
                let (a, b) = (take(), take());
                self.push(block, ty, Op::Cmp(p, a, b))
            }
            Op::Cast(c, _) => {
                let a = take();
                self.push(block, ty, Op::Cast(c, a))
            }
            Op::Select(..) => {
                let (c, a, b) = (take(), take(), take());
                self.push(block, ty, Op::Select(c, a, b))
            }
            Op::Extract(_, k) => {
                let a = take();
                self.push(block, ty, Op::Extract(a, k))
            }
            Op::Call(f, args) => {
                if !call_ok(&self.funcs[f as usize].name, &args) {
                    return None;
                }
                let copies: Vec<V> = (0..args.len()).map(|_| take()).collect();
                self.push(block, ty, Op::Call(f, copies))
            }
            Op::Phi(_)
            | Op::Gep(..)
            | Op::Load(_)
            | Op::Store(..)
            | Op::AtomicRmw(..)
            | Op::CmpXchg(..) => {
                return None;
            }
        };
        memo.insert(v, made);
        Some(made)
    }

    /// Moves the entry block's content to a new block, which this returns,
    /// and leaves the entry block empty, ready for code that runs first
    /// (the caller ends it with a branch to the new block); branches and
    /// phi entries that named the entry block name the new one.
    pub(crate) fn move_entry_down(&mut self) -> usize {
        let n = self.blocks.len();
        let old = std::mem::take(&mut self.blocks[0]);
        self.blocks.push(old);
        let to = |b: &mut usize| {
            if *b == 0 {
                *b = n;
            }
        };
        for blk in &mut self.blocks {
            match &mut blk.term {
                Some(Term::Br(b)) => to(b),
                Some(Term::CondBr(_, t, f)) => {
                    to(t);
                    to(f);
                }
                Some(Term::Ret) | None => {}
            }
        }
        for inst in &mut self.insts {
            if let Op::Phi(incoming) = &mut inst.op {
                for (_, b) in incoming {
                    to(b);
                }
            }
        }
        n
    }

    /// Block `b`'s terminator, a branch on a constant taking its one edge
    /// (lowering leaves many: lane conditions structurisation knows, edges
    /// no lane takes).
    fn term(&self, b: usize) -> Option<Term> {
        match self.blocks[b].term {
            Some(Term::CondBr(c, t, f)) => match self.int_value(c) {
                Some(x) => Some(Term::Br(if x != 0 { t } else { f })),
                None => Some(Term::CondBr(c, t, f)),
            },
            t => t,
        }
    }

    /// Calls of functions named `name` that [`Module::write`] writes, and the
    /// blocks holding them.
    #[cfg(test)]
    pub fn written_call_blocks(&self, name: &str) -> Vec<usize> {
        let plan = self.plan();
        let mut blocks = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if plan.live[i as usize]
                    && matches!(self.insts[i as usize].op, Op::Call(f, _) if self.funcs[f as usize].name == name)
                {
                    blocks.push(b);
                }
            }
        }
        blocks
    }

    /// [`Module::written_call_blocks`] of the calls whose first operand
    /// after the `dx.op` opcode is `x`.
    #[cfg(test)]
    pub fn written_call_blocks_on(&self, name: &str, x: V) -> Vec<usize> {
        let plan = self.plan();
        let mut blocks = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if plan.live[i as usize]
                    && matches!(&self.insts[i as usize].op, Op::Call(f, args) if self.funcs[*f as usize].name == name && args.get(1) == Some(&x))
                {
                    blocks.push(b);
                }
            }
        }
        blocks
    }

    /// The names of the functions [`Module::write`]'s calls call, counted.
    #[cfg(test)]
    pub fn written_op_names(&self) -> std::collections::BTreeMap<String, usize> {
        let plan = self.plan();
        let mut names = std::collections::BTreeMap::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if let (true, Op::Call(f, _)) = (plan.live[i as usize], &self.insts[i as usize].op)
                {
                    *names
                        .entry(self.funcs[*f as usize].name.clone())
                        .or_insert(0) += 1;
                }
            }
        }
        names
    }

    /// Calls of functions named `name` that [`Module::write`] writes.
    #[cfg(test)]
    pub fn written_calls(&self, name: &str) -> usize {
        self.written_call_blocks(name).len()
    }

    /// Per written `dx.op.unary.f32` call, its DXIL opcode and whether its
    /// operand was flushed via `bitcast(select((x & 0x7F80_0000) == 0, x & 0x8000_0000, x))`.
    #[cfg(test)]
    pub fn written_unary_f32_flushes(&self) -> Vec<(u32, bool)> {
        let plan = self.plan();
        let mut out = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if !plan.live[i as usize] {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                if self.funcs[*f as usize].name != "dx.op.unary.f32" {
                    continue;
                }
                let opcode = args.first().and_then(|&v| self.int_value(v));
                let flushed = args.get(1).is_some_and(|&v| self.is_ftz_f32(v));
                out.push((opcode.unwrap_or(0) as u32, flushed));
            }
        }
        out
    }

    #[cfg(test)]
    fn is_ftz_f32(&self, v: V) -> bool {
        let V::Inst(w) = v else { return false };
        let Op::Cast(Cast::Bitcast, V::Inst(sel)) = self.insts[w as usize].op else {
            return false;
        };
        let Op::Select(V::Inst(den), V::Inst(sign), x) = self.insts[sel as usize].op else {
            return false;
        };
        let Op::Cmp(pred::EQ, V::Inst(exp), zero) = self.insts[den as usize].op else {
            return false;
        };
        if self.int_value(zero) != Some(0) {
            return false;
        }
        let Op::Bin(Bin::And, x_exp, exp_mask) = self.insts[exp as usize].op else {
            return false;
        };
        let Op::Bin(Bin::And, x_sign, sign_mask) = self.insts[sign as usize].op else {
            return false;
        };
        x_exp == x
            && x_sign == x
            && self.int_value(exp_mask) == Some(0x7F80_0000)
            && self.int_value(sign_mask).map(|v| v as u32) == Some(0x8000_0000)
    }

    /// The blocks, instructions (phis included) and conditional branches
    /// [`Module::write`] writes.
    #[cfg(test)]
    pub fn written_shape(&self) -> (usize, usize, usize) {
        let plan = self.plan();
        let mut shape = (plan.layout.len(), 0, 0);
        for &b in &plan.layout {
            let blk = &self.blocks[b];
            let live = |&&i: &&u32| plan.live[i as usize];
            shape.1 += blk.phis.iter().chain(&blk.body).filter(live).count();
            shape.2 += usize::from(matches!(self.term(b), Some(Term::CondBr(..))));
        }
        shape
    }

    /// The arguments of each call of a function named `name` that
    /// [`Module::write`] writes, as integers where they are constants or
    /// sums of constants (lowering adds offsets up unfolded), else `None`.
    #[cfg(test)]
    pub fn written_call_args(&self, name: &str) -> Vec<Vec<Option<i64>>> {
        fn sum(m: &Module, v: V) -> Option<i64> {
            match v {
                V::Inst(i) => match m.insts[i as usize].op {
                    Op::Bin(Bin::Add, a, b) => Some(i64::from(
                        (sum(m, a)? as i32).wrapping_add(sum(m, b)? as i32),
                    )),
                    _ => None,
                },
                v => m.int_value(v),
            }
        }
        let plan = self.plan();
        let mut calls = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && plan.live[i as usize]
                    && self.funcs[*f as usize].name == name
                {
                    calls.push(args.iter().map(|&a| sum(self, a)).collect());
                }
            }
        }
        calls
    }

    /// The globals and functions [`Module::write`] declares, each kept
    /// one's new index and their number: functions declared and not called,
    /// and constant globals nothing reads, are left out (the validator
    /// refuses them).
    fn kept(&self, plan: &Plan) -> ((Vec<u32>, u32), (Vec<u32>, u32)) {
        let mut called = vec![false; self.funcs.len()];
        let mut read = vec![false; self.globals.len()];
        for m in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = m {
                read[*g as usize] = true;
            }
        }
        for b in plan.layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b
                .phis
                .iter()
                .chain(&b.body)
                .filter(|&&i| plan.live[i as usize])
            {
                let op = &self.insts[i as usize].op;
                if let Op::Call(f, _) = *op {
                    called[f as usize] = true;
                }
                for_each_operand(op, |v| {
                    if let V::Global(g) = v {
                        read[g as usize] = true;
                    }
                });
            }
        }
        let number = |keep: &mut dyn Iterator<Item = bool>| {
            let mut n = 0;
            let ids = keep
                .map(|k| {
                    n += u32::from(k);
                    if k { n - 1 } else { u32::MAX }
                })
                .collect();
            (ids, n)
        };
        let globals = number(
            &mut self
                .globals
                .iter()
                .zip(&read)
                .map(|(g, &r)| g.init.is_none() || r),
        );
        let funcs = number(&mut self.funcs.iter().zip(&called).map(|(f, &c)| f.body || c));
        (globals, funcs)
    }

    /// What [`Module::write`] writes: the instructions ([`Module::live`]),
    /// the blocks reached from the entry through terminators as
    /// [`Module::term`] gives them, in reverse postorder (every block after
    /// its forward predecessors: drivers take a branch to an earlier block
    /// for a loop's back edge), and the empty blocks folded away.
    ///
    /// An empty block (only a branch) with one predecessor is folded into
    /// it: the predecessor branches to its target instead. For an empty
    /// latch (a branch back to its loop header) this makes the exiting block
    /// the latch, as in DXC's loops (the AMD driver hangs on divergent loops
    /// otherwise); a forward one goes unless it splits a critical edge
    /// (lowering splits them so that loops have dedicated exits and
    /// preheaders, as DXC emits them), or its predecessor would reach the
    /// target twice (the target's phis have one entry per predecessor).
    fn plan(&self) -> Plan {
        let live = self.live();
        let succs = |b: usize| successors(self.term(b));
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut plan = Plan {
            live,
            seen,
            layout: Vec::new(),
            pos: Vec::new(),
            fold: vec![None; self.blocks.len()],
        };
        for &b in &post {
            let blk = &self.blocks[b];
            let empty = b != 0
                && blk
                    .phis
                    .iter()
                    .chain(&blk.body)
                    .all(|&i| !plan.live[i as usize]);
            if let (Some(Term::Br(h)), true, [p]) = (self.term(b), empty, &preds[b][..])
                && plan.to(h) != b
            {
                plan.fold[b] = Some((*p, h));
                let (from, at) = (plan.src(b), plan.to(h));
                let critical = succs(from).len() > 1 && preds[at].len() > 1 && pos[h] > pos[b];
                if critical || succs(from).iter().filter(|&&s| plan.to(s) == at).count() != 1 {
                    plan.fold[b] = None;
                }
            }
        }
        plan.layout = post
            .into_iter()
            .filter(|&b| plan.fold[b].is_none())
            .collect();
        plan.pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in plan.layout.iter().enumerate() {
            plan.pos[b] = n as u64;
        }
        plan
    }

    pub fn write(&self) -> Vec<u8> {
        let plan = self.plan();
        // Only a module that made a 16-bit type can write one: the rest skip
        // the pass.
        let native16 = [TypeDef::Half, TypeDef::Int(16)]
            .iter()
            .any(|t| self.type_ids.contains_key(t))
            && self.uses_with_plan(&plan).native16;
        let (live, layout) = (&plan.live, &plan.layout);
        let term_of = |b: usize| self.term(b);
        let target = |t: usize| plan.pos[plan.to(t)];
        let from = |b: usize| plan.pos[plan.src(b)];

        let ((kept_globals, g_n), (kept, n)) = self.kept(&plan);

        let mut w = Writer::default();
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            let mut r = vec![id, 0xFFFF_FFFF];
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    let mut r = vec![0];
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record(19, &chars(n));
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    let mut r = vec![0, u64::from(ret.0)];
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record(2, &chars("dxil-ms-dx"));
        w.record(3, &chars(if native16 { NATIVE16_LAYOUT } else { LAYOUT }));
        let first_const = u64::from(g_n) + u64::from(n);
        for g in self
            .globals
            .iter()
            .zip(&kept_globals)
            .filter(|(_, k)| **k != u32::MAX)
            .map(|(g, _)| g)
        {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in self
            .funcs
            .iter()
            .zip(&kept)
            .filter(|(_, k)| **k != u32::MAX)
            .map(|(f, _)| f)
        {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = g_n;
        let funcs = globals + n;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    let r: Vec<u64> = ids.iter().map(|&i| const_id(i)).collect();
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().chain(&b.body).filter(|&&i| live[i as usize]) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => kept_globals[i as usize],
                V::Func(i) => globals + kept[i as usize],
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record(1, &chars(s)),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    let r: Vec<u64> = ops
                        .iter()
                        .map(|o| o.map_or(0, |m| u64::from(m.0) + 1))
                        .collect();
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record(4, &chars(name));
            let r: Vec<u64> = nodes.iter().map(|m| u64::from(m.0)).collect();
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            let mut r = vec![id as u64];
            r.extend(chars(kind));
            w.record(6, &r);
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self
            .globals
            .iter()
            .zip(&kept_globals)
            .filter(|(_, k)| **k != u32::MAX)
            .map(|(g, _)| &g.name);
        let kept_names = self
            .funcs
            .iter()
            .zip(&kept)
            .filter(|(_, k)| **k != u32::MAX)
            .map(|(f, _)| &f.name);
        for (i, name) in names.chain(kept_names).enumerate() {
            let mut r = vec![i as u64];
            r.extend(chars(name));
            w.record(1, &r);
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        // The operands of variable-length records, reused across them.
        let mut r: Vec<u64> = Vec::new();
        for &x in layout {
            let b = &self.blocks[x];
            for &i in b.phis.iter().chain(&b.body).filter(|&&i| live[i as usize]) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(
                        a < inst_id,
                        "forward reference outside a phi: {i} {:?} reads {v:?} {:?}",
                        inst.op,
                        match v {
                            V::Inst(o) => Some(&self.insts[o as usize].op),
                            _ => None,
                        }
                    );
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => match self.fmf.get(&i) {
                        Some(&f) => w.record(2, &[rel(*a), rel(*b), *op as u64, f]),
                        None => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    },
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming.iter().filter(|&&(_, b)| plan.edge(self, b, x)) {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match term_of(x).expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// DXIL's data layout with minimum precision: 16-bit types stored in 32 bits.
const LAYOUT: &str =
    "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64";
/// DXIL's data layout with native 16-bit types (DXC's with
/// `-enable-16bit-types`), for a module that writes one ([`Uses::native16`]).
const NATIVE16_LAYOUT: &str =
    "e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64";

/// What the written instructions use of the features shader flags declare
/// ([`Module::uses`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Uses {
    /// Handles from the resource heap.
    pub heap: bool,
    /// Handles from the sampler heap.
    pub sampler_heap: bool,
    /// Wave and quad operations.
    pub wave: bool,
    /// 64-bit integers.
    pub int64: bool,
    /// 16-bit types (`half`, `i16`): native low precision, which DXIL
    /// declares with its own data layout and shader flags.
    pub native16: bool,
}

/// What [`Module::write`] writes ([`Module::plan`]).
struct Plan {
    /// Per instruction: written.
    live: Vec<bool>,
    /// Per block: reached from the entry.
    seen: Vec<bool>,
    /// The blocks written, in order.
    layout: Vec<usize>,
    /// Per block: its place in `layout` (`u64::MAX` if not written).
    pos: Vec<u64>,
    /// Per folded block: its one predecessor and its target.
    fold: Vec<Option<(usize, usize)>>,
}

impl Plan {
    /// The block a branch to `t` lands in (through folded blocks).
    fn to(&self, mut t: usize) -> usize {
        while let Some((_, h)) = self.fold[t] {
            t = h;
        }
        t
    }

    /// The block an edge from `b` leaves from (through folded blocks).
    fn src(&self, mut b: usize) -> usize {
        while let Some((p, _)) = self.fold[b] {
            b = p;
        }
        b
    }

    /// Whether a phi of block `x` keeps its entry from block `b`: the edge
    /// is still there (not a constant branch's other edge, not from a block
    /// left out).
    fn edge(&self, m: &Module, b: usize, x: usize) -> bool {
        self.seen[b] && successors(m.term(b)).iter().any(|&s| self.to(s) == x)
    }
}

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

fn chars(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width == 64 || v >> width == 0);
        self.cur |= v << self.bits;
        self.bits += width;
        while self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        while v >= hi {
            self.emit(v & (hi - 1) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vbr_and_blocks() {
        let mut w = Writer::default();
        w.vbr(5, 6);
        w.vbr(100, 6); // two chunks: 100 = 0b1100100 -> 0b100100 | 32, then 3
        assert_eq!(w.cur, 5 | (0b10_0100 << 6) | (3 << 12));
        let mut w = Writer::default();
        w.enter(8, 3);
        w.record(1, &[1]);
        w.exit();
        let bytes = w.finish();
        // header word, length word, one record word, end word.
        assert_eq!(bytes.len() % 4, 0);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(signed(-3), 7);
        assert_eq!(signed(2), 4);
    }

    /// A structured shader's shape: `stages` if/else diamonds in a row, each
    /// merge with one phi per register (as the lowering makes them), then a
    /// loop, and a tail that reads only the first `read` registers.
    fn synthetic(regs: usize, stages: usize, read: usize) -> Module {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.synthetic", fty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let mut b = m.new_block();
        let mut cur: Vec<V> = (0..regs).map(|r| m.i32(r as u32)).collect();
        for s in 0..stages {
            let c = m.cmp(b, pred::EQ, cur[0], cur[s % regs]);
            let (t, e, j) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, t, e));
            let x = m.call(t, f, vec![cur[s % regs], cur[(s + 1) % regs]]);
            m.terminate(t, Term::Br(j));
            m.terminate(e, Term::Br(j));
            cur = (0..regs)
                .map(|r| {
                    let p = m.phi(j, i32t);
                    let tv = if r == s % regs { x } else { cur[r] };
                    m.set_phi(p, vec![(tv, t), (cur[r], e)]);
                    p
                })
                .collect();
            b = j;
        }
        // A loop: header phis fed back from an empty latch (which is folded).
        let (head, body, latch, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let phis: Vec<V> = (0..regs).map(|_| m.phi(head, i32t)).collect();
        let one = m.i32(1);
        let stepped: Vec<V> = phis
            .iter()
            .map(|&p| m.bin(body, Bin::Add, p, one))
            .collect();
        let c = m.cmp(body, pred::IULT, stepped[0], cur[0]);
        m.terminate(head, Term::Br(body));
        m.terminate(body, Term::CondBr(c, latch, exit));
        m.terminate(latch, Term::Br(head));
        for r in 0..regs {
            m.set_phi(phis[r], vec![(cur[r], b), (stepped[r], latch)]);
        }
        let mut acc = stepped[0];
        for &v in &stepped[1..read.max(1)] {
            acc = m.bin(exit, Bin::Add, acc, v);
        }
        // What the program does with it (a store, say): the rest is live
        // because this reads it.
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let _ = m.call(exit, sink, vec![acc, cur[0]]);
        m.terminate(exit, Term::Ret);
        m
    }

    /// FNV-1a, to pin a written module's exact bytes.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Liveness as `write` computed it before the worklist: whole passes over
    /// the instructions until one changes nothing.
    fn live_by_passes(m: &Module) -> Vec<bool> {
        let mut live = vec![false; m.insts.len()];
        for b in &m.blocks {
            for &i in b.body.iter().filter(|&&i| m.rooted(i)) {
                live[i as usize] = true;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = b.term {
                live[c as usize] = true;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (i, inst) in m.insts.iter().enumerate() {
                if live[i] {
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(j) = v
                            && !live[j as usize]
                        {
                            live[j as usize] = true;
                            changed = true;
                        }
                    });
                }
            }
        }
        live
    }

    #[test]
    fn worklist_liveness_matches_passes() {
        for (regs, stages, read) in [(1, 0, 1), (1, 1, 1), (4, 3, 1), (8, 17, 3), (16, 40, 16)] {
            let m = synthetic(regs, stages, read);
            let live = m.live();
            assert_eq!(live, live_by_passes(&m), "{regs} regs x {stages} stages");
        }
    }

    #[test]
    fn unread_phis_are_dropped() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, join) = (m.new_block(), m.new_block());
        let (a, b) = (m.i32(1), m.i32(2));
        m.terminate(entry, Term::Br(join));
        let read = m.phi(join, i32t);
        let unread = m.phi(join, i32t);
        // A cycle of phis that only feed each other stays dead.
        let cyc_a = m.phi(join, i32t);
        let cyc_b = m.phi(join, i32t);
        m.set_phi(read, vec![(a, entry)]);
        m.set_phi(unread, vec![(b, entry)]);
        m.set_phi(cyc_a, vec![(cyc_b, entry)]);
        m.set_phi(cyc_b, vec![(cyc_a, entry)]);
        let sum = m.bin(join, Bin::Add, read, b);
        // An unread sum would be dropped too: a store keeps it.
        let void = m.void();
        let sink_ty = m.func_ty(void, vec![i32t]);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let _ = m.call(join, sink, vec![sum]);
        m.terminate(join, Term::Ret);
        let ids = |v: V| match v {
            V::Inst(i) => i as usize,
            _ => unreachable!(),
        };
        let live = m.live();
        assert!(live[ids(read)] && live[ids(sum)]);
        assert!(!live[ids(unread)] && !live[ids(cyc_a)] && !live[ids(cyc_b)]);
        assert_eq!(live, live_by_passes(&m));
    }

    #[test]
    fn empty_latch_with_dead_phis_is_folded() {
        // Two identical loops except one has an unread phi in its empty latch;
        // both must fold the latch and emit identical bitcode.
        let build = |with_dead_phi: bool| {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(void, vec![i32t]);
            let f = m.function("sink", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let (entry, head, body, latch, exit) = (
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
            );
            let (z, one, ten) = (m.i32(0), m.i32(1), m.i32(10));
            m.terminate(entry, Term::Br(head));
            let i = m.phi(head, i32t);
            m.terminate(head, Term::Br(body));
            let next = m.bin(body, Bin::Add, i, one);
            let cond = m.cmp(body, pred::IULT, next, ten);
            m.terminate(body, Term::CondBr(cond, latch, exit));
            if with_dead_phi {
                let dead = m.phi(latch, i32t);
                m.set_phi(dead, vec![(next, body)]);
            }
            m.terminate(latch, Term::Br(head));
            m.set_phi(i, vec![(z, entry), (next, latch)]);
            let _ = m.call(exit, f, vec![next]);
            m.terminate(exit, Term::Ret);
            m.write()
        };
        assert_eq!(build(false), build(true));
    }

    /// A module with `main`, `n` blocks and a call with effects to keep
    /// values alive (what a store does).
    fn module(n: usize) -> (Module, Vec<usize>, V) {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let ty = m.func_ty(void, vec![i32t]);
        let sink = m.function("dx.op.sink", ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let blocks = (0..n).map(|_| m.new_block()).collect();
        (m, blocks, sink)
    }

    /// A branch on a constant takes its one edge: what only the other side
    /// reaches is not written, and a phi loses that side's entry and keeps
    /// the others.
    #[test]
    fn a_constant_branch_drops_its_other_side_and_that_side_s_phi_entry() {
        let (mut m, b, sink) = module(6);
        let [entry, p, q, a, dead, join] = b[..] else {
            unreachable!()
        };
        let i32t = m.int(32);
        let (one, two, three) = (m.i32(1), m.i32(2), m.i32(3));
        let x = m.cmp(entry, pred::EQ, one, two);
        m.terminate(entry, Term::CondBr(x, p, q));
        let t = m.bool(true);
        m.terminate(p, Term::CondBr(t, a, dead));
        m.terminate(q, Term::Br(join));
        let _ = m.call(a, sink, vec![one]);
        m.terminate(a, Term::Br(join));
        let _ = m.call(dead, sink, vec![two]);
        m.terminate(dead, Term::Br(join));
        let phi = m.phi(join, i32t);
        m.set_phi(phi, vec![(one, a), (two, dead), (three, q)]);
        let _ = m.call(join, sink, vec![phi]);
        m.terminate(join, Term::Ret);
        let plan = m.plan();
        assert!(!plan.seen[dead] && !plan.layout.contains(&dead));
        assert!(!plan.edge(&m, dead, join), "the dead side's entry goes");
        assert!(
            plan.edge(&m, a, join) && plan.edge(&m, q, join),
            "the others stay"
        );
        // `q` splits a critical edge (entry has two successors, the join
        // two predecessors): it stays.
        assert_eq!(plan.fold[q], None);
        let _ = m.write();
    }

    /// A loop whose back edge is a constant branch's other edge is no loop:
    /// the latch is not written and the header's phi keeps the entry's
    /// value only.
    #[test]
    fn a_loop_whose_back_edge_is_never_taken() {
        let (mut m, b, sink) = module(4);
        let [entry, head, latch, exit] = b[..] else {
            unreachable!()
        };
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        m.terminate(entry, Term::Br(head));
        let i = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, i, one);
        let f = m.bool(false);
        m.terminate(head, Term::CondBr(f, latch, exit));
        m.terminate(latch, Term::Br(head));
        m.set_phi(i, vec![(zero, entry), (next, latch)]);
        let _ = m.call(exit, sink, vec![next]);
        m.terminate(exit, Term::Ret);
        let plan = m.plan();
        assert!(!plan.seen[latch]);
        assert!(plan.edge(&m, entry, head) && !plan.edge(&m, latch, head));
        assert_eq!(plan.layout, [entry, head, exit]);
        let _ = m.write();
    }

    /// An empty block that is a phi's predecessor: folded only where its
    /// predecessor then reaches the phi's block once, the phi's entry then
    /// coming from that predecessor.
    #[test]
    fn empty_blocks_before_a_phi_fold_only_where_the_entry_can_move() {
        let (mut m, b, sink) = module(7);
        let [entry, f, t, p2, f2, q2, t2] = b[..] else {
            unreachable!()
        };
        let i32t = m.int(32);
        let (one, two) = (m.i32(1), m.i32(2));
        // entry branches to `t` both directly and through empty `f`, with
        // different values: `f` stays.
        let x = m.cmp(entry, pred::EQ, one, two);
        m.terminate(entry, Term::CondBr(x, f, t));
        m.terminate(f, Term::Br(t));
        let phi = m.phi(t, i32t);
        m.set_phi(phi, vec![(one, entry), (two, f)]);
        let _ = m.call(t, sink, vec![phi]);
        let y = m.cmp(t, pred::EQ, phi, two);
        m.terminate(t, Term::CondBr(y, p2, q2));
        // `p2` reaches `t2` only through empty `f2`, which has one
        // predecessor and splits no critical edge: folded, its entry now
        // `p2`'s.
        let _ = m.call(p2, sink, vec![one]);
        m.terminate(p2, Term::Br(f2));
        m.terminate(f2, Term::Br(t2));
        let _ = m.call(q2, sink, vec![two]);
        m.terminate(q2, Term::Br(t2));
        let phi2 = m.phi(t2, i32t);
        m.set_phi(phi2, vec![(one, f2), (two, q2)]);
        let _ = m.call(t2, sink, vec![phi2]);
        m.terminate(t2, Term::Ret);
        let plan = m.plan();
        assert_eq!(plan.fold[f], None);
        assert_eq!(plan.fold[f2], Some((p2, t2)));
        assert_eq!((plan.src(f2), plan.to(f2)), (p2, t2));
        assert!(plan.edge(&m, f2, t2) && plan.edge(&m, q2, t2));
        assert!(!plan.layout.contains(&f2));
        let _ = m.write();
    }

    /// A value only a dropped value reads is dropped too; operations with
    /// effects (calls neither read-none nor read-only: stores, atomics,
    /// discard, barriers, marks; stores and atomic instructions) never are.
    #[test]
    fn only_values_with_effects_or_readers_are_written() {
        let (mut m, b, sink) = module(1);
        let entry = b[0];
        let (i32t, void) = (m.int(32), m.void());
        let ty = m.func_ty(i32t, vec![i32t]);
        let pure = m.function("dx.op.pure", ty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.reads", ty, Some(Attr::ReadOnly), false);
        let barrier_ty = m.func_ty(void, vec![i32t]);
        let barrier = m.function("dx.op.barrier", barrier_ty, Some(Attr::NoDuplicate), false);
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.bin(entry, Bin::Add, one, two);
        let unread = m.bin(entry, Bin::Mul, x, two);
        let p = m.call(entry, pure, vec![one]);
        let r = m.call(entry, reads, vec![one]);
        let kept = m.bin(entry, Bin::Sub, two, one);
        let s = m.call(entry, sink, vec![kept]);
        let bar = m.call(entry, barrier, vec![one]);
        let cell = m.global("cell", i32t, 3);
        m.store(entry, cell, one);
        let old = m.atomic(entry, Rmw::Add, cell, two);
        m.terminate(entry, Term::Ret);
        let live = m.live();
        let at = |v: V| match v {
            V::Inst(i) => live[i as usize],
            _ => unreachable!(),
        };
        assert!(
            !at(x) && !at(unread) && !at(p) && !at(r),
            "unread pure values"
        );
        assert!(
            at(kept) && at(s) && at(bar) && at(old),
            "effects and what they read"
        );
        // The store has no value of its own: it is the instruction after the
        // atomic's operand list, kept as its body entry.
        let store = m.blocks[entry]
            .body
            .iter()
            .any(|&i| matches!(m.insts[i as usize].op, Op::Store(..)) && live[i as usize]);
        assert!(store);
        let _ = m.write();
    }

    /// A constant global only dropped values read is not declared; one a
    /// written load reads is.
    #[test]
    fn constant_globals_nothing_reads_are_left_out() {
        let (mut m, b, sink) = module(1);
        let entry = b[0];
        let i32t = m.int(32);
        let arr = m.array(2, i32t);
        let (one, two) = (m.i32(1), m.i32(2));
        let init = m.aggregate(arr, &[one, two]);
        let unread = m.constant_global("unread", init);
        let read = m.constant_global("read", init);
        let zero = m.i32(0);
        let p = m.element(entry, unread, zero);
        let _ = m.load(entry, p);
        let q = m.element(entry, read, one);
        let x = m.load(entry, q);
        let _ = m.call(entry, sink, vec![x]);
        m.terminate(entry, Term::Ret);
        let plan = m.plan();
        let ((globals, n), _) = m.kept(&plan);
        let (V::Global(u), V::Global(r)) = (unread, read) else {
            unreachable!()
        };
        assert_eq!(
            (globals[u as usize], globals[r as usize], n),
            (u32::MAX, 0, 1)
        );
        let _ = m.write();
    }

    /// What the shader flags declare is what written instructions use: a
    /// heap handle or a 64-bit operation only a dropped value or a never
    /// taken edge reaches counts for nothing.
    #[test]
    fn uses_count_only_what_is_written() {
        let (mut m, b, sink) = module(3);
        let [entry, live, dead] = b[..] else {
            unreachable!()
        };
        let (i32t, i64t, handle_t) = (m.int(32), m.int(64), m.int(8));
        let i1t = m.int(1);
        let heap_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let (op, zero, no) = (m.i32(218), m.i32(0), m.bool(false));
        let yes = m.bool(true);
        // An unread heap handle and 64-bit add where the program goes; a
        // read sampler-heap handle behind a constant branch's other edge.
        let _ = m.call(entry, heap, vec![op, zero, no, no]);
        let five = m.int_const(i64t, 5);
        let _ = m.bin(entry, Bin::Add, five, five);
        m.terminate(entry, Term::CondBr(yes, live, dead));
        let one = m.i32(1);
        let _ = m.call(live, sink, vec![one]);
        m.terminate(live, Term::Ret);
        let h = m.call(dead, heap, vec![op, zero, yes, no]);
        let _ = m.call(dead, sink, vec![one]);
        let _ = h;
        m.terminate(dead, Term::Ret);
        assert_eq!(m.uses(), Uses::default());
        // Read where the program goes: counted.
        let h = m.call(live, heap, vec![op, zero, no, no]);
        let wide = m.bin(live, Bin::Add, five, five);
        let t = m.cast(live, Cast::Trunc, wide, i32t);
        let _ = (m.call(live, sink, vec![t]), h);
        let u = m.uses();
        assert!(u.int64 && !u.heap && !u.sampler_heap, "{u:?}");
    }

    #[test]
    fn successors_of_each_terminator() {
        assert!(successors(None).is_empty());
        assert!(successors(Some(Term::Ret)).is_empty());
        assert_eq!(&*successors(Some(Term::Br(7))), &[7]);
        assert_eq!(&*successors(Some(Term::CondBr(V::Const(0), 3, 5))), &[3, 5]);
    }

    /// Types and constants are numbered as they are first made, and asking
    /// again (an aggregate included) finds the same one.
    #[test]
    fn types_and_constants_are_numbered_in_first_interning_order() {
        let mut m = Module::default();
        let (i32t, f32t) = (m.int(32), m.float());
        let (a, b, c) = (m.i32(7), m.f32(7), m.i32(9));
        let table = m.array(2, i32t);
        let (t1, t2) = (m.aggregate(table, &[a, c]), m.aggregate(table, &[c, a]));
        assert_eq!([i32t, f32t, table], [Ty(0), Ty(1), Ty(2)]);
        assert_eq!([a, b, c, t1, t2], [0, 1, 2, 3, 4].map(V::Const));
        assert_eq!(
            (m.int(32), m.float(), m.array(2, i32t)),
            (i32t, f32t, table)
        );
        assert_eq!([m.i32(7), m.f32(7), m.i32(9)], [a, b, c]);
        assert_eq!(m.aggregate(table, &[c, a]), t2);
        assert_eq!(m.aggregate(table, &[a, c]), t1);
        assert_eq!((m.types.len(), m.consts.len()), (3, 5));
    }

    #[test]
    fn local_cse_deduplicates_raw_extracts_and_preserves_chosen_and_tails() {
        let (mut m, b, sink) = module(2);
        let [entry, next] = b[..] else { unreachable!() };
        let (i32t, f32t, void) = (m.int(32), m.float(), m.void());
        let pair_ii = m.named_struct("pair.ii", vec![i32t, i32t]);
        let pair_fi = m.named_struct("pair.fi", vec![f32t, i32t]);
        let load_ii_ty = m.func_ty(pair_ii, vec![]);
        let load_ii = m.function("dx.op.load_ii", load_ii_ty, Some(Attr::ReadOnly), false);
        let load_fi_ty = m.func_ty(pair_fi, vec![]);
        let load_fi = m.function("dx.op.load_fi", load_fi_ty, Some(Attr::ReadOnly), false);
        let sink_f_ty = m.func_ty(void, vec![f32t]);
        let sink_f = m.function("dx.op.sink_f", sink_f_ty, Some(Attr::NoUnwind), false);

        // Two loads separated by a store get distinct SSA aggregates, so their
        // extracts must not merge.
        let cell = m.global("cell", i32t, 3);
        let one = m.i32(1);
        let a = m.call(entry, load_ii, vec![]);
        let a0_first = m.extract(entry, a, 0);
        let a0_second = m.extract(entry, a, 0);
        let a1 = m.extract(entry, a, 1);
        assert_eq!(
            a0_first, a0_second,
            "same block/aggregate/field reuses raw extract"
        );
        assert_ne!(a0_first, a1, "distinct field stays distinct");

        m.store(entry, cell, one);
        let b_agg = m.call(entry, load_ii, vec![]);
        let b0 = m.extract(entry, b_agg, 0);
        assert_ne!(a0_first, b0, "distinct load after store stays distinct");

        // Distinct aggregate type with same field index stays distinct.
        let fi = m.call(entry, load_fi, vec![]);
        let fi0_a = m.extract(entry, fi, 0);
        let fi0_b = m.extract(entry, fi, 0);
        assert_eq!(fi0_a, fi0_b);
        assert_ne!(fi0_a, a0_first);

        // `chosen` deduplicates both underlying raw extracts while keeping the
        // per-extract `select(cond, x, y)`.
        let cond = m.cmp(entry, pred::EQ, a0_first, b0);
        let c_main = m.call(entry, load_ii, vec![]);
        let c_other = m.call(entry, load_ii, vec![]);
        m.chosen.insert(c_main, (cond, c_other));
        let c0_first = m.extract(entry, c_main, 0);
        let c0_second = m.extract(entry, c_main, 0);
        assert_ne!(c0_first, c0_second, "select wrapper stays intact");
        let V::Inst(i_c0_first) = c0_first else {
            unreachable!()
        };
        let V::Inst(i_c0_second) = c0_second else {
            unreachable!()
        };
        let Op::Select(c1, x1, y1) = m.insts[i_c0_first as usize].op else {
            panic!("expected chosen select");
        };
        let Op::Select(c2, x2, y2) = m.insts[i_c0_second as usize].op else {
            panic!("expected chosen select");
        };
        assert_eq!(
            (c1, x1, y1),
            (c2, x2, y2),
            "chosen shares both raw extracts"
        );

        // `tails` deduplicates both underlying raw extracts on patched fields
        // and directly reuses unpatched fields.
        let t_cond = m.cmp(entry, pred::NE, a0_first, b0);
        let t_main = m.call(entry, load_ii, vec![]);
        let t_tail = m.call(entry, load_ii, vec![]);
        m.tails
            .insert(t_main, [Some((t_cond, t_tail)), None, None, None]);
        let t0_first = m.extract(entry, t_main, 0);
        let t0_second = m.extract(entry, t_main, 0);
        let V::Inst(i_t0_first) = t0_first else {
            unreachable!()
        };
        let V::Inst(i_t0_second) = t0_second else {
            unreachable!()
        };
        let Op::Select(tc1, ty1, tx1) = m.insts[i_t0_first as usize].op else {
            panic!("expected tails select");
        };
        let Op::Select(tc2, ty2, tx2) = m.insts[i_t0_second as usize].op else {
            panic!("expected tails select");
        };
        assert_eq!(
            (tc1, ty1, tx1),
            (tc2, ty2, tx2),
            "tails shares both raw extracts"
        );
        assert_eq!(m.extract(entry, t_main, 1), m.extract(entry, t_main, 1));

        for v in [
            a0_first, a0_second, a1, b0, c0_first, c0_second, t0_first, t0_second,
        ] {
            let _ = m.call(entry, sink, vec![v]);
        }
        let _ = m.call(entry, sink_f, vec![fi0_a]);
        let _ = m.call(entry, sink_f, vec![fi0_b]);
        m.terminate(entry, Term::Br(next));

        // Same aggregate & field in another block must not merge across blocks.
        let a0_next = m.extract(next, a, 0);
        assert_ne!(a0_next, a0_first, "no cross-block CSE");
        let _ = m.call(next, sink, vec![a0_next]);
        m.terminate(next, Term::Ret);

        let plan = m.plan();
        let written_extracts = |blk: usize| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&i| {
                    plan.live[i as usize] && matches!(m.insts[i as usize].op, Op::Extract(..))
                })
                .count()
        };
        // In `entry`: a.0, a.1, b.0, fi.0, c_main.0, c_other.0, t_main.0, t_tail.0 = 8 raw extracts
        // (`t_main.1` is unread so dropped by liveness).
        assert_eq!(written_extracts(entry), 8);
        assert_eq!(written_extracts(next), 1);
        let _ = m.write();
    }

    #[test]
    fn local_cse_deduplicates_pure_int_bin_and_cmp_within_window_only() {
        let (mut m, b, sink) = module(2);
        let [entry, next] = b[..] else { unreachable!() };
        let (i32t, f32t, void) = (m.int(32), m.float(), m.void());
        let src_ty = m.func_ty(i32t, vec![]);
        let src = m.function("dx.op.src_i32", src_ty, Some(Attr::ReadOnly), false);
        let pure_ty = m.func_ty(i32t, vec![i32t]);
        let pure = m.function("dx.op.pure", pure_ty, Some(Attr::ReadNone), false);
        let src_f_ty = m.func_ty(f32t, vec![]);
        let src_f = m.function("dx.op.src_f32", src_f_ty, Some(Attr::ReadOnly), false);
        let sink_f_ty = m.func_ty(void, vec![f32t]);
        let sink_f = m.function("dx.op.sink_f32", sink_f_ty, Some(Attr::NoUnwind), false);

        let x = m.call(entry, src, vec![]);
        let y = m.call(entry, src, vec![]);
        let xf = m.call(entry, src_f, vec![]);
        let yf = m.call(entry, src_f, vec![]);

        // Pure integer Bin ops merge on strictly identical (op, a, b).
        for op in [
            Bin::Add,
            Bin::Sub,
            Bin::Mul,
            Bin::Shl,
            Bin::LShr,
            Bin::AShr,
            Bin::And,
            Bin::Or,
            Bin::Xor,
        ] {
            let v1 = m.bin(entry, op, x, y);
            let v2 = m.bin(entry, op, x, y);
            assert_eq!(v1, v2, "pure int {op:?} should CSE");
            let swapped = m.bin(entry, op, y, x);
            assert_ne!(v1, swapped, "swapped operands stay distinct for {op:?}");
            let _ = m.call(entry, sink, vec![v1]);
            let _ = m.call(entry, sink, vec![swapped]);
        }

        // Division/remainder and float Bin ops never merge.
        for op in [Bin::UDiv, Bin::SDiv, Bin::URem] {
            let v1 = m.bin(entry, op, x, y);
            let v2 = m.bin(entry, op, x, y);
            assert_ne!(v1, v2, "{op:?} must not CSE");
            let _ = m.call(entry, sink, vec![v1]);
            let _ = m.call(entry, sink, vec![v2]);
        }
        for op in [Bin::Add, Bin::Sub, Bin::Mul] {
            let f1 = m.bin(entry, op, xf, yf);
            let f2 = m.bin(entry, op, xf, yf);
            assert_ne!(f1, f2, "float {op:?} must not CSE");
            let _ = m.call(entry, sink_f, vec![f1]);
            let _ = m.call(entry, sink_f, vec![f2]);
        }

        // Integer Cmp merges on strictly identical (pred, a, b); float Cmp and
        // different predicates or operand order do not.
        let mut entry_eq = None;
        for p in [pred::EQ, pred::NE, pred::IULT, pred::SLT, pred::SGE] {
            let c1 = m.cmp(entry, p, x, y);
            let c2 = m.cmp(entry, p, x, y);
            assert_eq!(c1, c2, "int cmp {p} should CSE");
            let swapped = m.cmp(entry, p, y, x);
            assert_ne!(c1, swapped, "swapped int cmp stays distinct");
            if p == pred::EQ {
                entry_eq = Some(c1);
            }
        }
        assert_ne!(m.cmp(entry, pred::EQ, x, y), m.cmp(entry, pred::NE, x, y));
        for p in [pred::OEQ, pred::OLT, pred::UNE] {
            let fc1 = m.cmp(entry, p, xf, yf);
            let fc2 = m.cmp(entry, p, xf, yf);
            assert_ne!(fc1, fc2, "float cmp {p} must not CSE");
        }

        // Calls (even ReadNone) never merge (wave ops depend on active lanes).
        let p1 = m.call(entry, pure, vec![x]);
        let p2 = m.call(entry, pure, vec![x]);
        assert_ne!(p1, p2, "ReadNone call must not CSE");
        let _ = m.call(entry, sink, vec![p1]);
        let _ = m.call(entry, sink, vec![p2]);

        // Bounded lookback window: once more than LOCAL_CSE_WINDOW distinct
        // instructions sit between two identical ops, the earlier one is not
        // reused.
        let base_add = m.bin(entry, Bin::Add, x, p1);
        assert_eq!(m.bin(entry, Bin::Add, x, p1), base_add);
        for k in 1..=(LOCAL_CSE_WINDOW as u32 + 1) {
            let c = m.i32(k);
            let _ = m.bin(entry, Bin::Xor, x, c);
        }
        let far_add = m.bin(entry, Bin::Add, x, p1);
        assert_ne!(far_add, base_add, "CSE is bounded to LOCAL_CSE_WINDOW");
        let _ = m.call(entry, sink, vec![base_add]);
        let _ = m.call(entry, sink, vec![far_add]);

        m.terminate(entry, Term::Br(next));

        // Cross-block identical int Bin/Cmp must not merge.
        let cross_add = m.bin(next, Bin::Add, x, p1);
        assert_ne!(cross_add, far_add, "no cross-block Bin CSE");
        let cross_cmp = m.cmp(next, pred::EQ, x, y);
        assert_ne!(cross_cmp, entry_eq.unwrap(), "no cross-block Cmp CSE");
        let _ = m.call(next, sink, vec![cross_add]);
        m.terminate(next, Term::Ret);
        let _ = m.write();
    }

    /// The written bytes are pinned (anew when the writer began to drop
    /// unread values: the module's last call became one with effects).
    #[test]
    fn written_bytes_unchanged() {
        for ((regs, stages, read), len, hash) in [
            ((64, 64, 64), 38_956, 0xf0d5_9e83_b39d_a635),
            ((128, 256, 32), 252_532, 0x5961_0d0b_12c3_4414),
        ] {
            let bytes = synthetic(regs, stages, read).write();
            assert_eq!((bytes.len(), fnv(&bytes)), (len, hash), "{regs}x{stages}");
        }
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p tarpon-shader bitcode -- --ignored --nocapture"]
    fn bench_write() {
        for (regs, stages, read) in [(64, 64, 64), (128, 256, 32), (256, 512, 256)] {
            let runs = 5;
            let tb = std::time::Instant::now();
            let mut m = Module::default();
            for _ in 0..runs {
                m = std::hint::black_box(synthetic(regs, stages, read));
            }
            let per_build = tb.elapsed() / runs;
            let bytes = m.write();
            let t = std::time::Instant::now();
            for _ in 0..runs {
                std::hint::black_box(m.write());
            }
            let per = t.elapsed() / runs;
            println!(
                "build+write {regs} regs x {stages} stages ({} insts): build {per_build:?}, write {per:?}, {} bytes, fnv {:#018x}",
                m.insts.len(),
                bytes.len(),
                fnv(&bytes)
            );
        }
    }
    #[test]
    fn i32_identities_constant_select_and_inverse_bitcasts_fold() {
        let (mut m, b, sink) = module(1);
        let entry = b[0];
        let (i32t, f32t, i16t, i1t, void) = (m.int(32), m.float(), m.int(16), m.int(1), m.void());
        let src_ty = m.func_ty(i32t, vec![]);
        let src = m.function("dx.op.src_i32", src_ty, Some(Attr::ReadOnly), false);
        let src_f_ty = m.func_ty(f32t, vec![]);
        let src_f = m.function("dx.op.src_f32", src_f_ty, Some(Attr::ReadOnly), false);
        let sink_f_ty = m.func_ty(void, vec![f32t]);
        let sink_f = m.function("dx.op.sink_f32", sink_f_ty, Some(Attr::NoUnwind), false);

        let x = m.call(entry, src, vec![]);
        let y = m.call(entry, src, vec![]);
        let xf = m.call(entry, src_f, vec![]);
        let (zero, ones, one) = (m.i32(0), m.i32(u32::MAX), m.i32(1));

        // i32 identity folding preserves the operand directly.
        assert_eq!(m.bin(entry, Bin::Add, x, zero), x);
        assert_eq!(m.bin(entry, Bin::Add, zero, x), x);
        assert_eq!(m.bin(entry, Bin::Sub, x, zero), x);
        assert_eq!(m.bin(entry, Bin::And, x, ones), x);
        assert_eq!(m.bin(entry, Bin::And, ones, x), x);
        assert_eq!(m.bin(entry, Bin::Or, x, zero), x);
        assert_eq!(m.bin(entry, Bin::Or, zero, x), x);
        assert_eq!(m.bin(entry, Bin::Xor, x, zero), x);
        assert_eq!(m.bin(entry, Bin::Xor, zero, x), x);

        // Non-identities and non-i32 widths stay emitted.
        let neg = m.bin(entry, Bin::Sub, zero, x);
        assert_ne!(neg, x);
        let cleared = m.bin(entry, Bin::And, x, zero);
        assert_ne!(cleared, zero);
        let fzero = m.f32(0);
        let fadd = m.bin(entry, Bin::Add, xf, fzero);
        assert_ne!(fadd, xf);
        let x16 = m.cast(entry, Cast::Trunc, x, i16t);
        let zero16 = m.int_const(i16t, 0);
        let add16 = m.bin(entry, Bin::Add, x16, zero16);
        assert_ne!(add16, x16);

        // Constant i1 select folds; undef and dynamic conditions stay emitted.
        let t = m.bool(true);
        let f = m.bool(false);
        let u = m.undef(i1t);
        let dyn_c = m.cmp(entry, pred::EQ, x, one);
        assert_eq!(m.select(entry, t, x, y), x);
        assert_eq!(m.select(entry, f, x, y), y);
        let sel_u = m.select(entry, u, x, y);
        let sel_d = m.select(entry, dyn_c, x, y);
        assert!(matches!(sel_u, V::Inst(_)) && sel_u != x && sel_u != y);
        assert!(matches!(sel_d, V::Inst(_)) && sel_d != x && sel_d != y);

        // Inverse i32 <-> f32 bitcasts collapse in both directions; intermediate
        // survives if another sink reads it.
        let x_as_f = m.cast(entry, Cast::Bitcast, x, f32t);
        assert_eq!(m.cast(entry, Cast::Bitcast, x_as_f, i32t), x);
        let xf_as_i = m.cast(entry, Cast::Bitcast, xf, i32t);
        assert_eq!(m.cast(entry, Cast::Bitcast, xf_as_i, f32t), xf);
        let shared_f = m.cast(entry, Cast::Bitcast, y, f32t);
        let roundtrip_y = m.cast(entry, Cast::Bitcast, shared_f, i32t);
        assert_eq!(roundtrip_y, y);
        let _ = m.call(entry, sink_f, vec![shared_f]);

        // Numeric casts must not fold even when types round-trip.
        let as_fp = m.cast(entry, Cast::SiToFp, x, f32t);
        let back_i = m.cast(entry, Cast::FpToSi, as_fp, i32t);
        assert_ne!(back_i, x);

        let _ = m.call(entry, sink, vec![neg]);
        let _ = m.call(entry, sink, vec![cleared]);
        let _ = m.call(entry, sink, vec![sel_u]);
        let _ = m.call(entry, sink, vec![sel_d]);
        let _ = m.call(entry, sink, vec![back_i]);
        let _ = m.call(entry, sink, vec![roundtrip_y]);
        let _ = m.call(entry, sink_f, vec![fadd]);
        let zext16 = m.cast(entry, Cast::ZExt, add16, i32t);
        let _ = m.call(entry, sink, vec![zext16]);
        m.terminate(entry, Term::Ret);

        let plan = m.plan();
        // `x_as_f` and `xf_as_i` have no remaining live users and are dead;
        // `shared_f` is still read by `sink_f` and stays live.
        let V::Inst(i_x_as_f) = x_as_f else {
            unreachable!()
        };
        let V::Inst(i_xf_as_i) = xf_as_i else {
            unreachable!()
        };
        let V::Inst(i_shared_f) = shared_f else {
            unreachable!()
        };
        assert!(!plan.live[i_x_as_f as usize]);
        assert!(!plan.live[i_xf_as_i as usize]);
        assert!(plan.live[i_shared_f as usize]);
        let _ = m.write();
    }
}
