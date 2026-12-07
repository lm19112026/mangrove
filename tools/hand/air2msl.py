#!/usr/bin/env python3
"""air2msl.py DIS OUT.metal ENTRY [--tg X,Y,Z]: a mechanical, statement-for-
statement transcription of one converted compute program (the disassembly of
its AIR, `xcrun metal-objdump -d X.metallib`) into native Metal source.

Why mechanical: a hand kernel must compute bit-identically to the converter's
program, so the first version is the converter's own program, one MSL
statement per AIR instruction, and is then polished (merged, SIMD32-native,
fewer checks) only where the comparison test keeps passing.

Model:
  * every SSA value is declared once at the top of the function and assigned
    in place (so `goto` never crosses an initialisation);
  * a basic block is a label, a branch is `goto`, a phi is an assignment on
    each incoming edge (through temporaries: a parallel copy);
  * integers are the unsigned type of their width, signed operations cast at
    the use; i1 is bool;
  * pointers are `device|constant|threadgroup uchar *` by address space, a
    GEP is byte arithmetic, a load or store casts to the access type.
The disassembly and the generated source stay out of version control when
they come from a title's shader dump; this script is the part that is ours.
"""
import re
import struct
import sys

AS = {0: 'thread', 1: 'device', 2: 'constant', 3: 'threadgroup'}
INT = {1: 'bool', 8: 'uchar', 16: 'ushort', 32: 'uint', 64: 'ulong'}
SINT = {8: 'char', 16: 'short', 32: 'int', 64: 'long'}


NAMED = {}


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- types
class T:
    """kind: int(bits) | half | float | vec(n, elem) | ptr(as) | void | struct"""

    def __init__(self, kind, bits=0, n=0, elem=None, space=0, fields=None):
        self.kind, self.bits, self.n, self.elem = kind, bits, n, elem
        self.space, self.fields = space, fields

    def msl(self):
        k = self.kind
        if k == 'int':
            return INT[self.bits]
        if k in ('half', 'float'):
            return k
        if k == 'vec':
            base = self.elem.msl()
            return f'{base}{self.n}'
        if k == 'ptr':
            return f'{AS[self.space]} uchar *'
        if k == 'void':
            return 'void'
        raise Unsupported(f'type {k}')

    def align(self):
        if self.kind == 'struct':
            return max(f.align() for f in self.fields)
        if self.kind == 'vec':
            return self.size()
        return self.size()

    def is_float(self):
        return self.kind in ('half', 'float') or (
            self.kind == 'vec' and self.elem.is_float())

    def size(self):
        k = self.kind
        if k == 'int':
            return max(1, self.bits // 8)
        if k == 'half':
            return 2
        if k == 'float':
            return 4
        if k == 'ptr':
            return 8
        if k == 'vec':
            return self.elem.size() * (4 if self.n == 3 else self.n)
        if k == 'struct':
            off = 0
            for f in self.fields:
                a = f.align()
                off = (off + a - 1) // a * a + f.size()
            return off
        raise Unsupported(f'size of {k}')


I1, I8, I16, I32, I64 = (T('int', b) for b in (1, 8, 16, 32, 64))
FLOAT, HALF = T('float'), T('half')


def parse_type(s, i):
    """Parses a type at s[i:], returns (T, next index)."""
    while s[i] == ' ':
        i += 1
    if s[i] == '<':
        m = re.match(r'<(\d+) x ', s[i:])
        n = int(m.group(1))
        e, j = parse_type(s, i + m.end())
        assert s[j] == '>', s[i:i + 40]
        t, j = T('vec', n=n, elem=e), j + 1
    elif s[i] == '{':
        j, fields = i + 1, []
        while True:
            while s[j] == ' ':
                j += 1
            if s[j] == '}':
                j += 1
                break
            f, j = parse_type(s, j)
            fields.append(f)
            while s[j] == ' ':
                j += 1
            if s[j] == ',':
                j += 1
        t = T('struct', fields=fields)
    elif s[i] == '[':
        m = re.match(r'\[(\d+) x ', s[i:])
        e, j = parse_type(s, i + m.end())
        assert s[j] == ']'
        t, j = T('array', n=int(m.group(1)), elem=e), j + 1
    elif s[i] == '%':
        m = re.match(r'%[\w.$]+', s[i:])
        t, j = T('named'), i + m.end()
        t.name = m.group(0)
        if t.name in NAMED and NAMED[t.name] is not None:
            t = NAMED[t.name]
    else:
        m = re.match(r'i(\d+)|half|float|double|void|label', s[i:])
        name = m.group(0)
        j = i + m.end()
        if name[0] == 'i':
            t = T('int', int(name[1:]))
        else:
            t = T(name)
    # pointer suffixes: `addrspace(N)*` or `*`
    while True:
        m = re.match(r'\s*(addrspace\((\d+)\))?\*', s[j:])
        if not m:
            break
        if t.kind == 'named' and '_texture' in t.name:
            # a texture handle: 8 bytes, reinterpreted at its use
            t = T('int', 64)
        else:
            t = T('ptr', space=int(m.group(2) or 0), elem=t)
        j += m.end()
    return t, j


# ---------------------------------------------------------------- values
def float_const(tok, ty):
    if tok.startswith('0x'):
        if tok.startswith('0xH'):
            return f'as_type<half>((ushort)0x{tok[3:]})'
        bits = struct.unpack('<Q', bytes.fromhex(tok[2:].rjust(16, '0'))[::-1])[0]
        f = struct.unpack('<d', struct.pack('<Q', bits))[0]
        w = struct.unpack('<I', struct.pack('<f', f))[0]
        return f'as_type<float>(0x{w:08x}u)'
    v = float(tok)
    w = struct.unpack('<I', struct.pack('<f', v))[0]
    if ty.kind == 'half':
        h = struct.unpack('<H', struct.pack('<e', v))[0]
        return f'as_type<half>((ushort)0x{h:04x})'
    return f'as_type<float>(0x{w:08x}u)'


class Fn:
    def __init__(self):
        self.names = {}      # llvm name -> msl name
        self.types = {}      # llvm name -> T
        self.decls = []
        self.count = 0
        self.extra = []
        self.globals = {}    # @name -> (T of array elem, count, space)

    def new(self, llname, ty):
        if llname in self.names:
            return self.names[llname]
        self.count += 1
        m = f'v{self.count}'
        self.names[llname] = m
        self.types[llname] = ty
        if ty.kind != 'void':
            self.decls.append((m, ty))
        return m

    def val(self, tok, ty):
        """The MSL expression of operand `tok` of type `ty`."""
        tok = re.sub(r'^((nonnull|noundef|readonly|nocapture)\s+)+', '', tok.strip())
        if tok.startswith('%'):
            return self.names[tok]
        if tok.startswith('@'):
            return f'((threadgroup uchar *){self.globals[tok]})'
        if ty.kind == 'ptr':
            if tok == 'null':
                return f'(({AS[ty.space]} uchar *)0)'
            if tok in ('undef', 'poison'):
                return f'(({AS[ty.space]} uchar *)0)'
            m = re.match(r'getelementptr (?:inbounds )?\(\[(\d+) x i32\], \[\d+ x i32\] addrspace\(3\)\* (@\w+), i64 0, i64 (\d+)\)$', tok)
            if m:
                return f'((threadgroup uchar *)&{self.globals[m.group(2)]}[{m.group(3)}])'
            m = re.match(r'inttoptr \(i64 (\d+) to .*\)$', tok)
            if m:
                return f'(({AS[ty.space]} uchar *){m.group(1)}ul)'
            raise Unsupported(f'pointer operand {tok}')
        if tok in ('undef', 'poison', 'zeroinitializer'):
            return f'({ty.msl()})0'
        if ty.kind == 'int':
            if tok == 'true':
                return 'true'
            if tok == 'false':
                return 'false'
            v = int(tok)
            if ty.bits == 1:
                return 'true' if v else 'false'
            v &= (1 << ty.bits) - 1
            suffix = 'ul' if ty.bits == 64 else 'u'
            return f'(({INT[ty.bits]}){v}{suffix})'
        if ty.kind in ('half', 'float'):
            return float_const(tok, ty)
        if ty.kind == 'vec':
            m = re.match(r'<(.*)>$', tok)
            if m:
                parts, depth, cur = [], 0, ''
                for ch in m.group(1):
                    if ch == ',' and depth == 0:
                        parts.append(cur)
                        cur = ''
                        continue
                    cur += ch
                parts.append(cur)
                elems = []
                for p in parts:
                    et, j = parse_type(p.strip(), 0)
                    elems.append(self.val(p.strip()[j:].strip(), et))
                return f'{ty.msl()}({", ".join(elems)})'
        raise Unsupported(f'operand {tok} of {ty.kind}')


def split_args(s):
    """Splits a comma list at depth 0 of (), <>, [], {}."""
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch in '(<[{':
            depth += 1
        elif ch in ')>]}':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def typed(s):
    """`T value` -> (T, value text)."""
    t, j = parse_type(s, 0)
    return t, s[j:].strip()


# ---------------------------------------------------------------- calls
FLOAT1 = {
    'air.fast_fabs.f32': 'fabs', 'air.fast_rsqrt.f32': 'rsqrt',
    'air.fast_sqrt.f32': 'sqrt', 'air.fast_rint.f32': 'rint',
    'air.fast_fract.f32': 'fract', 'air.fast_trunc.f32': 'trunc',
    'air.fast_cos.f32': 'cos', 'air.fast_exp2.f32': 'exp2',
    'air.fast_sin.f32': 'sin', 'air.fast_log2.f32': 'log2',
    'air.fast_saturate.f32': 'saturate', 'air.fast_floor.f32': 'floor',
}
FLOAT2 = {'air.fast_fmax.f32': 'fmax', 'air.fast_fmin.f32': 'fmin'}


def sig(t):
    return SINT[t.bits]


def call_expr(fn, name, rty, args):
    """args: list of (T, expr)."""
    a = [e for _, e in args]
    if name == 'air.fma.f32':
        return f'fma({a[0]}, {a[1]}, {a[2]})'
    if name in FLOAT1:
        return f'{FLOAT1[name]}({a[0]})'
    if name in FLOAT2:
        return f'{FLOAT2[name]}({a[0]}, {a[1]})'
    if name == 'air.fast_clamp.f32':
        return f'clamp({a[0]}, {a[1]}, {a[2]})'
    if name == 'air.convert.f.f32.f.f16':
        return f'float({a[0]})'
    if re.match(r'air\.dot\.v[234]f32$', name):
        return f'dot({a[0]}, {a[1]})'
    m = re.match(r'llvm\.([us])(min|max)\.i(\d+)$', name)
    if m and m.group(3) in ('8', '16', '64'):
        w = int(m.group(3))
        f = m.group(2)
        if m.group(1) == 's':
            return f'({INT[w]}){f}(({SINT[w]}){a[0]}, ({SINT[w]}){a[1]})'
        return f'{f}({a[0]}, {a[1]})'
    if name == 'llvm.umin.i32' or name == 'air.min.u.i32':
        return f'min({a[0]}, {a[1]})'
    if name == 'llvm.umax.i32':
        return f'max({a[0]}, {a[1]})'
    if name in ('llvm.smin.i32', 'air.min.s.i32'):
        return f'(uint)min((int){a[0]}, (int){a[1]})'
    if name in ('llvm.smax.i32', 'air.max.s.i32'):
        return f'(uint)max((int){a[0]}, (int){a[1]})'
    if name == 'llvm.abs.i32':
        return f'(uint)abs((int){a[0]})'
    if name == 'air.reverse_bits.i32':
        return f'reverse_bits({a[0]})'
    if name == 'air.ctz.i32':
        return f'ctz({a[0]})'
    if name == 'air.simd_broadcast_first.u.i32':
        return f'simd_broadcast_first({a[0]})'
    if name == 'air.simd_is_first':
        return 'simd_is_first()'
    if name == 'air.simd_ballot.i32':
        return f'(uint)(ulong)simd_ballot({a[0]})'
    if name == 'air.simd_shuffle.u.i32':
        return f'simd_shuffle({a[0]}, {a[1]})'
    if name == 'air.simd_sum.u.i32':
        return f'simd_sum({a[0]})'
    if name == 'air.simd_prefix_exclusive_sum.u.i32':
        return f'simd_prefix_exclusive_sum({a[0]})'
    if name == 'air.atomic.global.cmpxchg.weak.i32':
        return (f'(uint)atomic_compare_exchange_weak_explicit((device atomic_uint *){a[0]}, '
                f'(thread uint *){a[1]}, {a[2]}, memory_order_relaxed, memory_order_relaxed)')
    m = re.match(r'air\.atomic\.global\.(or|and|add)\.s\.i32$', name)
    if m:
        op = {'or': 'or', 'and': 'and', 'add': 'add'}[m.group(1)]
        return (f'atomic_fetch_{op}_explicit((device atomic_uint *){a[0]}, '
                f'{a[1]}, memory_order_relaxed)')
    raise Unsupported(f'call {name}')


# ---------------------------------------------------------------- parse
LABEL = re.compile(r'^(\S+?):\s*(;.*)?$')
INSTR_DEF = re.compile(r'^\s*(%[^\s=]+)\s*=\s*(.*)$')


def clean(line):
    # a trailing `; comment` outside of strings
    k = line.find(' ; ')
    if k >= 0:
        line = line[:k]
    return line.rstrip()


def read_function(path):
    lines = open(path).read().split('\n')
    globals_ = {}
    for l in lines:
        m = re.match(r'^(@\S+) = .* addrspace\((\d)\) global (\[.*?\]) ', l)
        if m:
            globals_[m.group(1)] = m.group(3)
    for l in lines:
        m = re.match(r'^(%[\w.$]+) = type (\{.*\})$', l)
        if m:
            NAMED[m.group(1)] = parse_type(m.group(2), 0)[0]
    start = next(i for i, l in enumerate(lines) if l.startswith('define '))
    end = next(i for i in range(start, len(lines)) if lines[i] == '}')
    return lines[start], lines[start + 1:end], globals_


def translate(path, entry, tg=None):
    header, body, glob_decls = read_function(path)
    fn = Fn()
    out = []
    # --- parameters
    params = header[header.index('(') + 1:header.rindex(')')]
    plist = split_args(params)
    ptypes = []
    for p in plist:
        t, j = parse_type(p, 0)
        name = p[j:].split()[0]
        ptypes.append((t, name))
    # the kernel's own inputs, by what each is in the AIR metadata order
    meta = {}
    for l in open(path).read().split('\n'):
        m = re.match(r'^!\d+ = !\{i32 (\d+), !"air\.(\w+)"', l)
        if m:
            meta[int(m.group(1))] = m.group(2)
    sig_params = []
    pre = []
    seen_attr = {}
    for idx, (t, name) in enumerate(ptypes):
        kind = meta.get(idx)
        m = fn.new(name, t if t.kind != 'ptr' else T('ptr', space=2))
        fn.decls = [d for d in fn.decls if d[0] != m]
        if kind in seen_attr and kind != 'indirect_buffer':
            pre.append(f'auto {m} = {seen_attr[kind]};')
            sig_params.append(None)
            continue
        seen_attr[kind] = m
        if kind == 'thread_index_in_simdgroup':
            sig_params.append(f'uint {m}_ [[thread_index_in_simdgroup]]')
            pre.append(f'uint {m} = {m}_;')
        elif kind == 'thread_position_in_threadgroup':
            sig_params.append(f'uint3 {m}_ [[thread_position_in_threadgroup]]')
            pre.append(f'uint3 {m} = {m}_;')
        elif kind == 'threadgroup_position_in_grid':
            sig_params.append(f'uint3 {m}_ [[threadgroup_position_in_grid]]')
            pre.append(f'uint3 {m} = {m}_;')
        elif kind == 'thread_position_in_grid':
            sig_params.append(f'uint3 {m}_ [[thread_position_in_grid]]')
            pre.append(f'uint3 {m} = {m}_;')
        elif kind == 'thread_index_in_quadgroup':
            sig_params.append(f'ushort {m}_ [[thread_index_in_quadgroup]]')
            pre.append(f'ushort {m} = {m}_;')
        elif kind == 'thread_index_in_threadgroup':
            sig_params.append(f'uint {m}_ [[thread_index_in_threadgroup]]')
            pre.append(f'uint {m} = {m}_;')
        elif kind == 'indirect_buffer':
            mm = re.search(r'air\.arg_type_name", !"struct\.(\w+)"', open(path).read()[open(path).read().find(f'!{23+idx-6}'):]) if False else None
            sig_params.append(None)  # filled below
        else:
            raise Unsupported(f'kernel input {idx} {kind}')
    # indirect buffers: by the struct name and location index in the metadata
    text = open(path).read()
    bufs = {}
    for m in re.finditer(r'^!\d+ = !\{i32 (\d+), !"air\.indirect_buffer", !"air\.location_index", i32 (\d+),.*?!"air\.arg_type_name", !"struct\.(\w+)"', text, re.M):
        bufs[int(m.group(1))] = (int(m.group(2)), m.group(3))
    for idx, sp in enumerate(sig_params):
        if sp is None and ptypes[idx][1] in fn.names and meta.get(idx) != 'indirect_buffer':
            continue
        if sp is None:
            loc, sname = bufs[idx]
            m = fn.names[ptypes[idx][1]]
            sig_params[idx] = f'constant uchar *{m} [[buffer({loc})]]'
    # --- globals (threadgroup arrays)
    tg_decls = []
    for g, ty in glob_decls.items():
        et, j = parse_type(ty, 0)
        m = re.match(r'\[(\d+) x (\w+)\]', ty)
        n, e = int(m.group(1)), m.group(2)
        cty = {'i32': 'uint'}[e]
        gname = 'g_' + g[1:]
        tg_decls.append(f'threadgroup {cty} {gname}[{n}];')
        fn.globals[g] = gname
    # --- blocks
    blocks = []  # (label, [lines])
    cur = ('entry', [])
    first = True
    for l in body:
        l = clean(l)
        if not l.strip():
            continue
        m = LABEL.match(l) if not l.startswith(' ') else None
        if m:
            if not (first and not cur[1]):
                blocks.append(cur)
            first = False
            cur = (m.group(1), [])
            continue
        if first and cur[0] == 'entry' and not cur[1]:
            first = False
        cur[1].append(l.strip())
    blocks.append(cur)
    if blocks[0][0] == 'entry' and not body[0].rstrip().endswith(':') and not LABEL.match(clean(body[0])):
        blocks[0] = (str(len(plist)), blocks[0][1])
    first_label = blocks[0][0]
    # an unnamed entry block gets the first numeric label that follows
    blockno = {}
    for k, (lb, _) in enumerate(blocks):
        blockno[lb] = k
    lab = lambda x: str(blockno[x.lstrip('%')])
    # pre-pass: phis per block, and value types
    phis = {}
    for label, ins in blocks:
        for l in ins:
            m = INSTR_DEF.match(l)
            if m and m.group(2).startswith('phi '):
                t, j = parse_type(m.group(2)[4:], 0)
                fn.new(m.group(1), t)
                inc = re.findall(r'\[\s*([^,\]]+?),\s*(%[^\s\]]+)\s*\]', m.group(2)[4 + j:])
                phis.setdefault(label, []).append((m.group(1), t, inc))
    body_out = []
    cur_label = None

    def edge(frm, to):
        """Assignments for the phis of `to` along the edge frm -> to."""
        ps = phis.get(to, [])
        if not ps:
            return ''
        tmps, asg = [], []
        for k, (name, t, inc) in enumerate(ps):
            src = next((v for v, b in inc if b == '%' + frm or b == frm), None)
            if src is None:
                # the incoming block is named without the % sign in labels
                src = next((v for v, b in inc if b.lstrip('%') == frm), None)
            if src is None:
                raise Unsupported(f'phi {name} has no edge from {frm}')
            e = fn.val(src, t)
            tmps.append(f'{t.msl()} t{k} = {e};')
            asg.append(f'{fn.names[name]} = t{k};')
        return '{ ' + ' '.join(tmps + asg) + ' }'

    for label, ins in blocks:
        body_out.append(f'case {lab(label)}: {{')
        for l in ins:
            m = INSTR_DEF.match(l)
            dst, rhs = (m.group(1), m.group(2)) if m else (None, l)
            body_out.extend(instr(fn, dst, rhs, label, edge, lab))
        body_out.append('}')
    # --- assemble
    out.append('#include <metal_stdlib>')
    out.append('using namespace metal;')
    out.append('')
    # the converter's AIR: plain fadd/fmul/fdiv/fcmp, fast intrinsics (the
    # call statements carry their own `fast` block)
    out.append('#pragma METAL fp math_mode(safe)')
    out.append('#pragma METAL fp contract(off)')
    out.append('')
    mw = re.search(r'air\.max_work_group_size", i32 (\d+)', text)
    attr = f', max_total_threads_per_threadgroup({mw.group(1)})' if mw else ''
    out.append(f'[[kernel{attr}]] void {entry}(' if attr else f'kernel void {entry}(')
    out.append('    ' + ',\n    '.join(p for p in sig_params if p) + ') {')
    for d in tg_decls:
        out.append('    ' + d)
    for p in pre:
        out.append('    ' + p)
    for d in fn.extra:
        out.append('    ' + d)
    for name, ty in fn.decls:
        out.append(f'    {ty.msl()} {name};')
    out.append('    uint pc = 0;')
    out.append('    while (true) { switch (pc) {')
    for l in body_out:
        out.append('    ' + l)
    out.append('    default: return;')
    out.append('    } }')
    out.append('}')
    return '\n'.join(out) + '\n'


ICMP = {'eq': '==', 'ne': '!=', 'ugt': '>', 'uge': '>=', 'ult': '<', 'ule': '<=',
        'sgt': '>', 'sge': '>=', 'slt': '<', 'sle': '<='}
FCMP = {'oeq': '==', 'one': '!=', 'ogt': '>', 'oge': '>=', 'olt': '<', 'ole': '<=',
        'ueq': '==', 'une': '!=', 'ugt': '>', 'uge': '>=', 'ult': '<', 'ule': '<='}
FLAGS = r'(?:(?:nuw|nsw|exact|inbounds|fast|reassoc|nsz|arcp|contract|afn|nnan|ninf|disjoint|samesign)\s+)*'


def intop(op, ty, a, b):
    U = ty.msl()
    if ty.bits == 1:
        return {'and': f'({a} & {b})', 'or': f'({a} | {b})', 'xor': f'({a} ^ {b})'}[op]
    S = SINT[ty.bits]
    return {
        'add': f'({U})({a} + {b})', 'sub': f'({U})({a} - {b})',
        'mul': f'({U})({a} * {b})', 'and': f'({U})({a} & {b})',
        'or': f'({U})({a} | {b})', 'xor': f'({U})({a} ^ {b})',
        'shl': f'({U})({a} << {b})', 'lshr': f'({U})({a} >> {b})',
        'ashr': f'({U})(({S}){a} >> {b})',
        'udiv': f'({U})({a} / {b})', 'urem': f'({U})({a} % {b})',
        'sdiv': f'({U})(({S}){a} / ({S}){b})', 'srem': f'({U})(({S}){a} % ({S}){b})',
    }[op]


def vec_of(ty):
    return ty.kind == 'vec'


def instr(fn, dst, rhs, label, edge, lab):
    """Returns the MSL lines for one AIR instruction."""
    def put(ty, expr):
        m = fn.new(dst, ty)
        return [f'{m} = {expr};']

    # terminators
    m = re.match(r'ret void', rhs)
    if m:
        return ['return;']
    m = re.match(r'br label (%\S+)$', rhs)
    if m:
        return [edge(label, m.group(1).lstrip('%')) + f' pc = {lab(m.group(1))}; continue;']
    m = re.match(r'br i1 (\S+), label (%\S+), label (%\S+)$', rhs)
    if m:
        c = fn.val(m.group(1).rstrip(','), I1)
        t, f = m.group(2).rstrip(','), m.group(3)
        return [f'if ({c}) {{ {edge(label, t.lstrip("%"))} pc = {lab(t)}; continue; }} '
                f'else {{ {edge(label, f.lstrip("%"))} pc = {lab(f)}; continue; }}']
    m = re.match(r'switch (i\d+) (\S+), label (%\S+) \[(.*)$', rhs)
    if m:
        raise Unsupported('switch is parsed in the multi-line pass')
    m = re.match(r'unreachable', rhs)
    if m:
        return ['return;']
    # binary integer / float ops
    m = re.match(rf'(add|sub|mul|and|or|xor|shl|lshr|ashr|udiv|sdiv|urem|srem) {FLAGS}(.*)$', rhs)
    if m:
        op = m.group(1)
        ty, j = parse_type(m.group(2), 0)
        a, b = [x.strip() for x in m.group(2)[j:].split(',', 1)]
        if ty.kind == 'vec':
            raise Unsupported('vector integer op')
        return put(ty, intop(op, ty, fn.val(a, ty), fn.val(b, ty)))
    m = re.match(rf'(fadd|fsub|fmul|fdiv|frem) {FLAGS}(.*)$', rhs)
    if m:
        op = {'fadd': '+', 'fsub': '-', 'fmul': '*', 'fdiv': '/', 'frem': '%'}[m.group(1)]
        ty, j = parse_type(m.group(2), 0)
        a, b = [x.strip() for x in m.group(2)[j:].split(',', 1)]
        return put(ty, f'({fn.val(a, ty)} {op} {fn.val(b, ty)})')
    m = re.match(rf'fneg {FLAGS}(.*)$', rhs)
    if m:
        ty, j = parse_type(m.group(1), 0)
        return put(ty, f'(-{fn.val(m.group(1)[j:], ty)})')
    m = re.match(rf'icmp (\w+) (.*)$', rhs)
    if m:
        pred = m.group(1)
        ty, j = parse_type(m.group(2), 0)
        a, b = [x.strip() for x in m.group(2)[j:].split(',', 1)]
        ea, eb = fn.val(a, ty), fn.val(b, ty)
        if ty.kind == 'ptr':
            ea, eb = f'(ulong){ea}', f'(ulong){eb}'
            ty = I64
        if pred.startswith('s') and ty.bits > 1:
            ea, eb = f'({SINT[ty.bits]}){ea}', f'({SINT[ty.bits]}){eb}'
        return put(I1, f'({ea} {ICMP[pred]} {eb})')
    m = re.match(rf'fcmp {FLAGS}(\w+) (.*)$', rhs)
    if m:
        pred = m.group(1)
        ty, j = parse_type(m.group(2), 0)
        a, b = [x.strip() for x in m.group(2)[j:].split(',', 1)]
        ea, eb = fn.val(a, ty), fn.val(b, ty)
        if pred == 'uno':
            return put(I1, f'(isnan({ea}) | isnan({eb}))')
        if pred == 'ord':
            return put(I1, f'(!isnan({ea}) & !isnan({eb}))')
        if pred in ('true', 'false'):
            return put(I1, pred)
        if pred[0] == 'o':
            return put(I1, f'({ea} {FCMP[pred]} {eb})')
        # unordered: true when either is NaN
        if pred == 'une':
            return put(I1, f'({ea} != {eb})')
        return put(I1, f'(({ea} {FCMP[pred]} {eb}) | isnan({ea}) | isnan({eb}))')
    m = re.match(rf'select {FLAGS}i1 (\S+), (.*)$', rhs)
    if m:
        c = fn.val(m.group(1), I1)
        ty, j = parse_type(m.group(2), 0)
        rest = m.group(2)[j:]
        a, rest = rest.split(', ', 1)
        ty2, k = parse_type(rest, 0)
        b = rest[k:]
        return put(ty, f'({c} ? {fn.val(a, ty)} : {fn.val(b, ty)})')
    # conversions
    m = re.match(rf'(bitcast|zext|sext|trunc|uitofp|sitofp|fptoui|fptosi|fptrunc|fpext|ptrtoint|inttoptr) {FLAGS}(.*) to (.*)$', rhs)
    if m:
        op = m.group(1)
        sty, j = parse_type(m.group(2), 0)
        src = m.group(2)[j:].strip()
        dty, _ = parse_type(m.group(3), 0)
        e = fn.val(src, sty)
        if op == 'bitcast':
            if sty.kind == 'ptr' and dty.kind == 'ptr':
                return put(dty, f'(({AS[dty.space]} uchar *){e})')
            if sty.kind == 'int' and dty.kind == 'int':
                return put(dty, e)
            return put(dty, f'as_type<{dty.msl()}>({e})')
        if op == 'zext':
            return put(dty, f'({dty.msl()}){e}')
        if op == 'sext':
            if sty.bits == 1:
                return put(dty, f'({dty.msl()})({e} ? -1 : 0)')
            return put(dty, f'({dty.msl()})({SINT[dty.bits]})({SINT[sty.bits]}){e}')
        if op == 'trunc':
            if dty.bits == 1:
                return put(dty, f'(bool)({e} & 1u)')
            return put(dty, f'({dty.msl()}){e}')
        if op == 'uitofp':
            return put(dty, f'({dty.msl()}){e}')
        if op == 'sitofp':
            return put(dty, f'({dty.msl()})({SINT[sty.bits]}){e}')
        if op == 'fptoui':
            return put(dty, f'({dty.msl()}){e}')
        if op == 'fptosi':
            return put(dty, f'({dty.msl()})({SINT[dty.bits]}){e}')
        if op in ('fptrunc', 'fpext'):
            return put(dty, f'({dty.msl()}){e}')
        raise Unsupported(op)
    m = re.match(r'extractelement (.*)$', rhs)
    if m:
        vt, j = parse_type(m.group(1), 0)
        rest = split_args(m.group(1)[j:])
        idx = typed(rest[1])[1]
        return put(vt.elem, f'{fn.val(rest[0], vt)}[{int(idx)}]')
    m = re.match(r'insertelement (.*)$', rhs)
    if m:
        vt, j = parse_type(m.group(1), 0)
        rest = split_args(m.group(1)[j:])
        et, ev = typed(rest[1])
        idx = int(typed(rest[2])[1])
        base = fn.val(rest[0], vt)
        o = fn.new(dst, vt)
        return [f'{o} = {base};', f'{o}[{idx}] = {fn.val(ev, et)};']
    m = re.match(r'shufflevector (.*)$', rhs)
    if m:
        vt, j = parse_type(m.group(1), 0)
        rest = split_args(m.group(1)[j:])
        a = fn.val(rest[0], vt)
        mt, mask = typed(rest[2])
        ids = [int(x) for x in re.findall(r'i32 (\d+)', mask)]
        if mask.strip() == 'zeroinitializer':
            ids = [0] * mt.n
        rt = T('vec', n=len(ids), elem=vt.elem)
        return put(rt, f'{rt.msl()}({", ".join(f"{a}[{i}]" for i in ids)})')
    m = re.match(r'getelementptr (?:inbounds )?(.*)$', rhs)
    if m:
        args = split_args(m.group(1))
        et, _ = parse_type(args[0], 0)
        pt, pv = typed(args[1])
        base = fn.val(pv, pt)
        idxs = [typed(a) for a in args[2:]]
        # byte offset: first index scales by the element size, the rest walk
        # arrays (the threadgroup tables) or structs (not supported)
        terms = []
        cur = et
        size_of = elem_size
        first = True
        for it, iv in idxs:
            e = fn.val(iv, it)
            if first:
                terms.append(f'(long){e} * {size_of(cur)}' if it.bits == 64 else
                             f'(long)(int){e} * {size_of(cur)}')
                first = False
            else:
                if cur.kind == 'struct':
                    k = int(typed(iv)[1]) if False else int(iv.strip())
                    off = 0
                    for f in cur.fields[:k]:
                        a = f.align()
                        off = (off + a - 1) // a * a + f.size()
                    a = cur.fields[k].align()
                    off = (off + a - 1) // a * a
                    terms.append(str(off))
                    cur = cur.fields[k]
                elif cur.kind == 'array':
                    cur = cur.elem
                    terms.append(f'(long){e} * {size_of(cur)}')
                else:
                    raise Unsupported('struct gep')
        off = ' + '.join(terms) or '0'
        return put(pt, f'({AS[pt.space]} uchar *)({base} + ({off}))')
    m = re.match(r'load (?:volatile )?(.*)$', rhs)
    if m:
        args = split_args(m.group(1))
        lt, _ = parse_type(args[0], 0)
        pt, pv = typed(args[1])
        p = fn.val(pv, pt)
        if lt.kind == 'ptr':
            return put(lt, f'({AS[lt.space]} uchar *)(*({AS[pt.space]} ulong *){p})')
        return put(lt, f'*({AS[pt.space]} {lt.msl()} *){p}')
    m = re.match(r'store (?:volatile )?(.*)$', rhs)
    if m:
        args = split_args(m.group(1))
        vt, vv = typed(args[0])
        pt, pv = typed(args[1])
        p = fn.val(pv, pt)
        if vt.kind == 'ptr':
            return [f'*({AS[pt.space]} ulong *){p} = (ulong){fn.val(vv, vt)};']
        return [f'*({AS[pt.space]} {vt.msl()} *){p} = {fn.val(vv, vt)};']
    m = re.match(r'phi ', rhs)
    if m:
        return []   # assigned on the edges
    m = re.match(r'(?:tail )?call (?:[a-z]+ )*(.*?) @([\w.]+)\((.*)\)\s*(?:#\d+)?$', rhs)
    if m:
        rty = m.group(1).strip()
        name = m.group(2)
        args = [typed(a) for a in split_args(m.group(3))] if m.group(3).strip() else []
        rt, _ = parse_type(rty, 0)
        if name == 'air.wg.barrier':
            return ['threadgroup_barrier(mem_flags::mem_none);']
        if name == 'air.atomic.fence':
            return ['atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);']
        if name == 'air.simdgroup.barrier':
            return ['simdgroup_barrier(mem_flags::mem_none);']
        if 'texture' in name:
            return texture_call(fn, dst, name, rt, args, put)
        ev = [(t, fn.val(v, t)) for t, v in args]
        e = call_expr(fn, name, rt, ev)
        if rt.kind == 'void':
            return [e + ';']
        out = put(rt, e)
        if name.startswith(('air.fast_', 'air.fma', 'air.dot', 'air.convert')):
            # the converter's fast intrinsics, in a block of their own
            return ['{', '#pragma METAL fp math_mode(fast)'] + out + ['}']
        return out
    m = re.match(r'extractvalue (.*), (\d+)$', rhs)
    if m:
        st, j = parse_type(m.group(1), 0)
        src = m.group(1)[j:].strip()
        k = int(m.group(2))
        if src in fn.names and src in getattr(fn, 'struct_vec', set()):
            if k == 0:
                return put(fn.types[src], fn.names[src])
            return put(T('int', 8), '(uchar)1')
        raise Unsupported('extractvalue')
    m = re.match(r'atomicrmw add (.*)$', rhs)
    if m:
        args = split_args(m.group(1).replace(' seq_cst', ''))
        pt, pv = typed(args[0])
        vt, vv = typed(args[1])
        return put(vt, f'atomic_fetch_add_explicit((threadgroup atomic_uint *){fn.val(pv, pt)}, '
                       f'{fn.val(vv, vt)}, memory_order_relaxed)')
    m = re.match(r'alloca (.*?), align (\d+)', rhs)
    if m:
        ty, _ = parse_type(m.group(1), 0)
        name = f'mem{len(fn.extra)}'
        fn.extra.append(f'thread uchar {name}[{elem_size(ty)}] __attribute__((aligned({m.group(2)})));')
        return put(T('ptr', space=0), f'(thread uchar *){name}')
    raise Unsupported(rhs[:80])


TEXELS = {'v4f32': ('float', 'float4'), 'u.v4i32': ('uint', 'uint4'),
          's.v4i32': ('int', 'int4'), 'v4f16': ('half', 'half4')}


def texture_call(fn, dst, name, rt, args, put):
    ev = [(t, fn.val(v, t)) for t, v in args]
    coherent = 'device_coherent' in name
    base = name.replace('.device_coherent', '')
    m = re.match(r'air\.(read|write)_texture_2d\.(.*)$', base)
    if m:
        elem, vec = TEXELS[m.group(2)]
        rw = ev[-1][1].strip('()').split(')')[-1].rstrip('u')
        access = 'read_write' if (m.group(1) == 'write' or '3' in ev[-1][1]) else 'read'
        # the last argument is the access kind: 0 read, 3 read_write
        tex = f'texture2d<{elem}, access::{access}>'  # no coherent(device): see the log
        h = ev[0][1]
        pre = f'{tex} *tp = ({"constant" if False else "thread"} {tex} *)&{"hh"};'
        hv = f'{{ ulong hh = {h}; '
        if m.group(1) == 'read':
            o = fn.new(dst, T('vec', n=4, elem={'float': FLOAT, 'uint': I32, 'int': I32, 'half': HALF}[elem]))
            fn.types[dst] = fn.types[dst]
            fn.struct_vec = getattr(fn, 'struct_vec', set())
            fn.struct_vec.add(dst)
            return [f'{hv}{tex} t = *(thread {tex} *)&hh; {o} = ({fn.types[dst].msl()})t.read(uint2({ev[1][1]}), (uint){ev[2][1]}); }}']
        return [f'{hv}{tex} t = *(thread {tex} *)&hh; t.write({vec}({ev[2][1]}), uint2({ev[1][1]}), (uint){ev[3][1]}); }}']
    if base == 'air.fence_texture_2d':
        return [f'{{ ulong hh = {ev[0][1]}; texture2d<uint, access::read_write> t = *(thread texture2d<uint, access::read_write> *)&hh; t.fence(); }}']
    if base == 'air.is_null_texture_2d':
        return put(I1, f'({ev[0][1]} == 0ul)')
    raise Unsupported(name)


def elem_size(t):
    if t.kind == 'array':
        return t.n * elem_size(t.elem)
    return t.size()


# switch spans several lines in the disassembly; fold them before parsing.
def fold_switches(lines):
    out, i = [], 0
    while i < len(lines):
        l = lines[i]
        if re.match(r'\s*switch ', l) and l.rstrip().endswith('['):
            j = i + 1
            while lines[j].strip() != ']':
                l += ' ' + lines[j].strip()
                j += 1
            out.append(l + ' ]')
            i = j + 1
            continue
        out.append(l)
        i += 1
    return out


_orig_read = read_function


def read_function(path):  # noqa: F811
    h, b, g = _orig_read(path)
    return h, fold_switches(b), g


_orig_instr = instr


def instr(fn, dst, rhs, label, edge, lab):  # noqa: F811
    m = re.match(r'switch (i\d+) (\S+), label (%\S+) \[(.*)\]$', rhs)
    if m:
        ty, _ = parse_type(m.group(1), 0)
        x = fn.val(m.group(2), ty)
        dflt = m.group(3)
        cases = re.findall(r'i\d+ (-?\d+), label (%[^\s\]]+)', m.group(4))
        out = [f'switch ({x}) {{']
        for v, t in cases:
            out.append(f'case {int(v) & ((1 << ty.bits) - 1)}u: {{ {edge(label, t.lstrip("%"))} pc = {lab(t)}; continue; }}')
        out.append(f'default: {{ {edge(label, dflt.lstrip("%"))} pc = {lab(dflt)}; continue; }}')
        out.append('}')
        return out
    return _orig_instr(fn, dst, rhs, label, edge, lab)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    src = translate(args[0], args[2])
    open(args[1], 'w').write(src)
    print(f'{args[1]}: {len(src.splitlines())} lines')
