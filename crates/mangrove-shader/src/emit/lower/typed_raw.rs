//! Typed buffer loads and stores through raw views
//! ([`super::super::typed_raw`], `MANGROVE_TYPED_AS_RAW=1`): the view's
//! format comes from the view-stride table at run time, the element's
//! bytes from a raw view of the same memory, and the conversion is done
//! here as D3D12's typed loads and stores do it.

use super::super::typed_raw::{
    TYPED_RAW_ELEMENTS, VIEW_RAW_LAYOUT_SHIFT, VIEW_RAW_NUMERIC_SHIFT, VIEW_RAW_PHASE_SHIFT,
    VIEW_RAW_STRIDE_BITS, VIEW_RAW_TAIL_SHIFT, VIEW_TYPED_RAW, layout, numeric,
};
use super::*;

/// How a typed access moves its channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TypedMode {
    /// Whole dwords: floats for float and normalised formats, integers for
    /// integer ones.
    Whole,
    /// Whole dwords the program reads only as halves: a 16-bit channel's
    /// bits as they are (what the unsigned twin of the view shows without
    /// the switch, [`super::super::HostShader::half_views`]).
    Halves,
    /// Sixteen bits a channel (`_format_d16_`).
    D16,
}

/// A view-stride word of a typed view made raw, taken apart, and the
/// view's end. All `i32` but the flags (`i1`).
#[derive(Debug, Clone, Copy)]
pub(super) struct RawView {
    /// The slot holds a typed view made raw.
    typed: V,
    size: V,
    phase: V,
    /// The view's end in the raw view's bytes (0 unless `typed`).
    limit: V,
    /// The raw view's size in bytes, as its descriptor says.
    bytes: V,
    /// The last channel the format has.
    last: V,
    integer: V,
    signed: V,
    float: V,
    norm: V,
    snorm: V,
    /// Per channel (red, green, blue, alpha): where its bits start in the
    /// element and how many they are.
    channels: [(V, V); 4],
}

impl Lower<'_> {
    /// The stride bits of a view-stride word: 14 with typed views made raw
    /// (the word's other fields lie above), else all 30.
    pub(super) fn stride_bits() -> u32 {
        if super::super::typed_as_raw() {
            VIEW_RAW_STRIDE_BITS
        } else {
            VIEW_STRIDE_BITS
        }
    }

    /// The raw handle of the typed view descriptor `src` names (`props`:
    /// a raw buffer's). In records mode a typed view is still read through
    /// its canonical slot, which the host made raw as it makes a title
    /// slot, with the view-stride word there ([`Lower::view_handle`]); a
    /// raw buffer asked for any other way is title memory read by address.
    pub(super) fn typed_raw_handle(
        &mut self,
        site: Site,
        src: &Source,
        props: (u32, u32),
    ) -> Result<V, Why> {
        let before = std::mem::replace(&mut self.rec.typed_raw, true);
        let h = self.handle(site, src, false, props);
        self.rec.typed_raw = before;
        h
    }

    /// `a` if `a == b`, else `cond ? a : b`, of two constants.
    fn pick(&mut self, cond: V, a: u32, b: u32) -> V {
        let (x, y) = (self.s.m.i32(a), self.s.m.i32(b));
        if a == b {
            x
        } else {
            self.s.m.select(self.cur, cond, x, y)
        }
    }

    /// The view-stride word of the view behind raw handle `h`, taken apart
    /// ([`RawView`]): once in the entry block for a handle made there (the
    /// console compiler reloads a descriptor before every use, so most
    /// are), else where it is asked.
    fn raw_view_word(&mut self, h: V) -> Result<RawView, Why> {
        let index = *self
            .s
            .view_index
            .get(&h)
            .ok_or("a typed buffer view of no known slot")?;
        let entry = self.entry_handles.values().any(|&e| e == h);
        let key = (h, if entry { usize::MAX } else { self.cur });
        if let Some(&v) = self.typed_raw_views.get(&key) {
            return Ok(v);
        }
        let here = self.cur;
        if entry {
            self.cur = self.s.entry;
        }
        let v = self.raw_view_word_here(h, index);
        if entry {
            self.cur = here;
        }
        self.typed_raw_views.insert(key, v);
        Ok(v)
    }

    fn raw_view_word_here(&mut self, h: V, index: V) -> RawView {
        let word = self.view_word(index);
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let field = |l: &mut Self, shift: u32, mask: u32| {
            let (s, m) = (k(l, shift), k(l, mask));
            let x = l.s.m.bin(c, Bin::LShr, word, s);
            l.s.m.bin(c, Bin::And, x, m)
        };
        let zero = k(self, 0);
        let flag = k(self, VIEW_TYPED_RAW);
        let t = self.s.m.bin(c, Bin::And, word, flag);
        let typed = self.s.m.cmp(c, pred::NE, t, zero);
        let size = field(self, 0, VIEW_RAW_STRIDE_BITS);
        let phase = field(self, VIEW_RAW_PHASE_SHIFT, 15);
        let tail = field(self, VIEW_RAW_TAIL_SHIFT, 3);
        let lay = field(self, VIEW_RAW_LAYOUT_SHIFT, 15);
        let num = field(self, VIEW_RAW_NUMERIC_SHIFT, 7);
        // The raw view's bytes, less the tail: the typed view's end.
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let iu = self.s.m.undef(i32t);
        let d = self
            .s
            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, iu]);
        let bytes = self.s.m.extract(c, d, 0);
        let limit = self.s.m.bin(c, Bin::Sub, bytes, tail);
        let limit = self.s.m.select(c, typed, limit, zero);
        let is = |l: &mut Self, x: V, n: u32| {
            let n = k(l, n);
            l.s.m.cmp(c, pred::EQ, x, n)
        };
        let packed = k(self, layout::R10G10B10A2);
        let regular = self.s.m.cmp(c, pred::IULT, lay, packed);
        let is13 = is(self, lay, layout::R11G11B10);
        let is14 = is(self, lay, layout::B8G8R8A8);
        // Regular layouts: channels of `8 << (layout >> 2)` bits, one more
        // than `layout & 3` of them.
        let (two, three, eight) = (k(self, 2), k(self, 3), k(self, 8));
        let class = self.s.m.bin(c, Bin::LShr, lay, two);
        let width = self.s.m.bin(c, Bin::Shl, eight, class);
        let count = self.s.m.bin(c, Bin::And, lay, three);
        let last = self.pick(is13, 2, 3);
        let last = self.s.m.select(c, regular, count, last);
        let mut channels = [(zero, zero); 4];
        for (ch, slot) in channels.iter_mut().enumerate() {
            let ch = ch as u32;
            let at = k(self, ch);
            let at = self.s.m.bin(c, Bin::Mul, at, width);
            let p = self.pick(is13, 11 * ch, 10 * ch);
            let p14 = k(self, [16, 8, 0, 24][ch as usize]);
            let p = self.s.m.select(c, is14, p14, p);
            let p = self.s.m.select(c, regular, at, p);
            let w = self.pick(
                is13,
                if ch < 2 { 11 } else { 10 },
                if ch < 3 { 10 } else { 2 },
            );
            let w = self.s.m.select(c, is14, eight, w);
            let w = self.s.m.select(c, regular, width, w);
            *slot = (p, w);
        }
        let integer = self.s.m.cmp(c, pred::IULT, num, two);
        let signed = is(self, num, numeric::SINT);
        let float = is(self, num, numeric::FLOAT);
        let snorm = is(self, num, numeric::SNORM);
        let unorm = is(self, num, numeric::UNORM);
        let norm = self.s.m.bin(c, Bin::Or, unorm, snorm);
        RawView {
            typed,
            size,
            phase,
            limit,
            bytes,
            last,
            integer,
            signed,
            float,
            norm,
            snorm,
            channels,
        }
    }

    /// The elements of the typed view behind raw handle `h` (0 for any
    /// other view): what a program reads as the descriptor's record count.
    pub(super) fn typed_raw_count(&mut self, h: V) -> Result<V, Why> {
        let v = self.raw_view_word(h)?;
        let c = self.cur;
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let none = self.s.m.cmp(c, pred::EQ, v.size, zero);
        let size = self.s.m.select(c, none, one, v.size);
        let short = self.s.m.cmp(c, pred::IULT, v.limit, v.phase);
        let bytes = self.s.m.bin(c, Bin::Sub, v.limit, v.phase);
        let bytes = self.s.m.select(c, short, zero, bytes);
        let count = self.s.m.bin(c, Bin::UDiv, bytes, size);
        // (No typed view has more: a length that is not a view's cannot
        // send a loop further.)
        let most = self.s.m.i32(TYPED_RAW_ELEMENTS);
        let over = self.s.m.cmp(c, pred::IUGT, count, most);
        Ok(self.s.m.select(c, over, most, count))
    }

    /// Element `element` of the view `v`: whether it lies in the view, the
    /// byte offset of its first byte in the raw view, of the dword holding
    /// that, and the bits from the dword's start to the element's.
    fn raw_element(&mut self, v: &RawView, element: V) -> (V, V, V, V) {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let at = self.s.m.bin(c, Bin::Mul, element, v.size);
        let byte = self.s.m.bin(c, Bin::Add, v.phase, at);
        let end = self.s.m.bin(c, Bin::Add, byte, v.size);
        // Below 2^27 elements of at most 2^14 bytes nothing wraps.
        let most = k(self, TYPED_RAW_ELEMENTS);
        let few = self.s.m.cmp(c, pred::IULT, element, most);
        let within = self.s.m.cmp(c, pred::IULE, end, v.limit);
        let inside = self.s.m.bin(c, Bin::And, few, within);
        let inside = self.s.m.bin(c, Bin::And, inside, v.typed);
        let (not3, three) = (k(self, !3), k(self, 3));
        let dword = self.s.m.bin(c, Bin::And, byte, not3);
        let sh = self.s.m.bin(c, Bin::And, byte, three);
        let sh = self.s.m.bin(c, Bin::Shl, sh, three);
        (inside, byte, dword, sh)
    }

    /// A mask of the low `w` bits (`w` 1 to 32) and `32 - w`.
    fn low_bits(&mut self, w: V) -> (V, V) {
        let c = self.cur;
        let (all, k32) = (self.s.m.i32(u32::MAX), self.s.m.i32(32));
        let up = self.s.m.bin(c, Bin::Sub, k32, w);
        (self.s.m.bin(c, Bin::LShr, all, up), up)
    }

    /// `x == n` for a constant `n`.
    fn is_const(&mut self, x: V, n: u32) -> V {
        let n = self.s.m.i32(n);
        self.s.m.cmp(self.cur, pred::EQ, x, n)
    }

    /// [`Self::norm_quotient`] for a divisor known at run time: the bits of
    /// the float nearest to `a / d` for `0 <= a < d`, `d = 2^w - 1`, with
    /// `kk = floor(2^32 / d)` and `r = 2^32 mod d` (widths 2, 7, 8, 10, 15
    /// and 16: not 11 or 12, see there).
    ///
    /// `rd` (the f32 nearest to `1 / d`) is given where
    /// `MANGROVE_SHADER_INTOPS` takes the small quotient without an integer
    /// division ([`Self::small_quotient`]).
    fn norm_quotient_by(&mut self, a: V, (kk, r, d, rd): (V, V, V, Option<V>)) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let one = k(self, 1);
        let q = self.s.m.bin(c, Bin::Mul, a, kk);
        let t = self.s.m.bin(c, Bin::Mul, a, r);
        let more = match rd.and_then(|rd| self.small_quotient(t, rd)) {
            Some(more) => more,
            None => self.s.m.bin(c, Bin::UDiv, t, d),
        };
        let q = self.s.m.bin(c, Bin::Add, q, more);
        let k8 = k(self, 8);
        let top = self.s.m.bin(c, Bin::LShr, q, k8);
        let top = self.s.m.cast(c, Cast::UiToFp, top, self.s.t.f32);
        let top = self.as_int(top);
        let k23 = k(self, 23);
        let e = self.s.m.bin(c, Bin::LShr, top, k23);
        let bias = k(self, 127 + 15);
        let shift = self.s.m.bin(c, Bin::Sub, e, bias);
        let (zero, b24) = (k(self, 0), k(self, 1 << 24));
        let fits = self.s.m.cmp(c, pred::IULT, q, b24);
        let shift = self.s.m.select(c, fits, zero, shift);
        let up = self.s.m.bin(c, Bin::Shl, q, one);
        let up = self.s.m.bin(c, Bin::LShr, up, shift);
        let up = self.s.m.bin(c, Bin::And, up, one);
        let m = self.s.m.bin(c, Bin::LShr, q, shift);
        let m = self.s.m.bin(c, Bin::Add, m, up);
        let f = self.s.m.cast(c, Cast::UiToFp, m, self.s.t.f32);
        let b95 = k(self, 127 - 32);
        let scale = self.s.m.bin(c, Bin::Add, shift, b95);
        let scale = self.s.m.bin(c, Bin::Shl, scale, k23);
        let scale = self.as_float(scale);
        let f = self.s.m.bin(c, Bin::Mul, f, scale);
        self.as_int(f)
    }

    /// The constants [`Self::norm_quotient_by`] takes for the divisor
    /// `2^w - 1`, `w` one of `widths` at run time (the last if none).
    fn norm_constants(&mut self, w: V, widths: &[u32]) -> (V, V, V, Option<V>) {
        let parts = |w: u32| {
            let d = (1u64 << w) - 1;
            (
                ((1u64 << 32) / d) as u32,
                ((1u64 << 32) % d) as u32,
                d as u32,
            )
        };
        let reciprocal = |w: u32| (1.0f32 / ((1u32 << w) - 1) as f32).to_bits();
        let no_div = self.norm_no_div();
        let (&last, rest) = widths.split_last().expect("a width");
        let (kk, r, d) = parts(last);
        let rd = no_div.then(|| self.s.m.f32(reciprocal(last)));
        let mut out = (self.s.m.i32(kk), self.s.m.i32(r), self.s.m.i32(d), rd);
        for &width in rest {
            let (kk, r, d) = parts(width);
            let here = self.is_const(w, width);
            let c = self.cur;
            let (kk, r, d) = (self.s.m.i32(kk), self.s.m.i32(r), self.s.m.i32(d));
            let rd = out.3.map(|prev| {
                let x = self.s.m.f32(reciprocal(width));
                self.s.m.select(c, here, x, prev)
            });
            out = (
                self.s.m.select(c, here, kk, out.0),
                self.s.m.select(c, here, r, out.1),
                self.s.m.select(c, here, d, out.2),
                rd,
            );
        }
        out
    }

    /// The float bits of the `w`-bit field `f` of a normalised format
    /// (`s` its sign-extension, `mask` its `w` low bits), exactly: the
    /// nearest float to the code over the largest, the two lowest signed
    /// codes -1.
    fn norm_value(&mut self, v: &RawView, f: V, s: V, w: V, mask: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (zero, one) = (k(self, 0), k(self, 1));
        let one_f = k(self, 1.0f32.to_bits());
        // Unsigned: 8, 16, 10 and 2 bits.
        let constants = self.norm_constants(w, &[16, 10, 2, 8]);
        let q = self.norm_quotient_by(f, constants);
        let top = self.s.m.cmp(c, pred::EQ, f, mask);
        let unsigned = self.s.m.select(c, top, one_f, q);
        // Signed: the magnitude over 2^(w-1) - 1 (7 or 15 bits).
        let high = self.s.m.bin(c, Bin::LShr, mask, one);
        let neg = self.s.m.cmp(c, pred::SLT, s, zero);
        let minus = self.s.m.bin(c, Bin::Sub, zero, s);
        let m = self.s.m.select(c, neg, minus, s);
        let less = self.s.m.bin(c, Bin::Sub, w, one);
        let constants = self.norm_constants(less, &[15, 7]);
        let q = self.norm_quotient_by(m, constants);
        let ends = self.s.m.cmp(c, pred::IUGE, m, high);
        let q = self.s.m.select(c, ends, one_f, q);
        let sign = k(self, 0x8000_0000);
        let sign = self.s.m.select(c, neg, sign, zero);
        let signed = self.s.m.bin(c, Bin::Or, q, sign);
        self.s.m.select(c, v.snorm, signed, unsigned)
    }

    /// The bits a channel missing from the format (or the format's 1 for
    /// an integer one) reads: 0, 0, 0, 1.
    fn channel_default(&mut self, v: &RawView, ch: u32, mode: TypedMode, w: V) -> V {
        if ch != 3 {
            return self.s.m.i32(0);
        }
        let c = self.cur;
        let mut integer = v.integer;
        if mode == TypedMode::Halves {
            // The unsigned twin's 1.
            let half = self.is_const(w, 16);
            integer = self.s.m.bin(c, Bin::Or, integer, half);
        }
        let (i, f) = (self.s.m.i32(1), self.s.m.i32(1.0f32.to_bits()));
        self.s.m.select(c, integer, i, f)
    }

    /// `count` channels of element `element` (none: the first) of the typed
    /// view behind raw handle `h`, as `mode` moves them: whole dwords, or
    /// for [`TypedMode::D16`] sixteen bits each (unpacked). Outside the
    /// view the format's channels read 0; channels the format lacks read
    /// 0, 0, 0, 1. May end in a new block.
    pub(super) fn typed_raw_load(
        &mut self,
        h: V,
        element: Option<V>,
        count: u32,
        mode: TypedMode,
    ) -> Result<Vec<V>, Why> {
        let v = self.raw_view_word(h)?;
        let element = element.unwrap_or(self.s.m.i32(0));
        let (inside, _, dword, sh) = self.raw_element(&v, element);
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        // Channel `n` starts in dword `n` at most (32-bit channels).
        let (iu, align) = (self.s.m.undef(self.s.t.i32), k(self, 4));
        let mask = self.s.m.i8((1u8 << count) - 1);
        // For a program of a bounds-proof pair (`lower::bounds`): the read as
        // the converter's own bounds check would have made it, in bounds or
        // zero.
        let (at, ok) = self.bounds_clamp(dword, v.bytes);
        let r = self.raw_buffer_load(c, &[h, at, iu, mask, align]);
        self.bounds_register(r, ok);
        let words: Vec<V> = (0..count)
            .map(|n| {
                let x = self.s.m.extract(c, r, n);
                self.as_int(x)
            })
            .collect();
        let (zero, k5, k31, k16) = (k(self, 0), k(self, 5), k(self, 31), k(self, 16));
        // (field, sign-extended, width, mask, value unless normalised)
        let mut fields = Vec::new();
        for ch in 0..count {
            let (p, w) = v.channels[ch as usize];
            let p = self.s.m.bin(c, Bin::Add, p, sh);
            let mut word = words[0];
            if count > 1 {
                let n = self.s.m.bin(c, Bin::LShr, p, k5);
                for (j, &x) in words.iter().enumerate().skip(1).take(ch as usize) {
                    let here = self.is_const(n, j as u32);
                    word = self.s.m.select(c, here, x, word);
                }
            }
            let by = self.s.m.bin(c, Bin::And, p, k31);
            let x = self.s.m.bin(c, Bin::LShr, word, by);
            let (m, up) = self.low_bits(w);
            let f = self.s.m.bin(c, Bin::And, x, m);
            let s = self.s.m.bin(c, Bin::Shl, f, up);
            let s = self.s.m.bin(c, Bin::AShr, s, up);
            // A float of 16 bits, or of 11 or 10 without a sign, as a half.
            let k15 = k(self, 15);
            let hs = self.s.m.bin(c, Bin::Sub, k15, w);
            let hs = self.s.m.bin(c, Bin::And, hs, k31);
            let half = self.is_const(w, 16);
            let hs = self.s.m.select(c, half, zero, hs);
            let hf = self.s.m.bin(c, Bin::Shl, f, hs);
            let hf = self.f16_to_f32(c, hf);
            let hf = self.as_int(hf);
            let wide = self.is_const(w, 32);
            let fl = self.s.m.select(c, wide, f, hf);
            let x = self.s.m.select(c, v.float, fl, f);
            let x = self.s.m.select(c, v.signed, s, x);
            fields.push((f, s, w, m, x));
        }
        // Normalised formats apart: no integer or float view runs this.
        let at = self.begin_guarded(Some(v.norm));
        let pairs: Vec<(V, V)> = fields
            .iter()
            .map(|&(f, s, w, m, x)| (self.norm_value(&v, f, s, w, m), x))
            .collect();
        let values = self.end_guarded(at, &pairs);
        let c = self.cur;
        let mut out = Vec::new();
        for (ch, (&(f, _, w, _, _), x)) in fields.iter().zip(values).enumerate() {
            let ch = ch as u32;
            let half = self.is_const(w, 16);
            let x = match mode {
                TypedMode::Halves => self.s.m.select(c, half, f, x),
                _ => x,
            };
            let x = self.s.m.select(c, inside, x, zero);
            let n = k(self, ch);
            let present = self.s.m.cmp(c, pred::IULE, n, v.last);
            let default = self.channel_default(&v, ch, mode, w);
            let x = self.s.m.select(c, present, x, default);
            out.push(if mode == TypedMode::D16 {
                // Integers' low halves; floats as halves, a 16-bit float's
                // own bits where it has them.
                let low = k(self, 0xFFFF);
                let int = self.s.m.bin(c, Bin::And, x, low);
                let xf = self.as_float(x);
                let narrow = self.f32_to_f16(c, xf);
                let h16 = self.s.m.select(c, v.integer, int, narrow);
                let own = self.s.m.bin(c, Bin::And, half, v.float);
                let own = self.s.m.bin(c, Bin::And, own, inside);
                let own = self.s.m.bin(c, Bin::And, own, present);
                self.s.m.select(c, own, f, h16)
            } else {
                x
            });
        }
        let _ = k16;
        Ok(out)
    }

    /// The field a channel of `w` bits (mask `m`) stores for the whole
    /// value `x` (float bits, or an integer for an integer format), unless
    /// the format is normalised: integers clamped to the channel, a float
    /// as it is, as a half, or as the 11- or 10-bit float without a sign.
    fn store_field(&mut self, v: &RawView, x: V, w: V, m: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let one = k(self, 1);
        // Unsigned: at most the mask. Signed: between the two ends.
        let over = self.s.m.cmp(c, pred::IUGT, x, m);
        let unsigned = self.s.m.select(c, over, m, x);
        let high = self.s.m.bin(c, Bin::LShr, m, one);
        let all = k(self, u32::MAX);
        let low = self.s.m.bin(c, Bin::Xor, high, all);
        let above = self.s.m.cmp(c, pred::SGT, x, high);
        let s = self.s.m.select(c, above, high, x);
        let below = self.s.m.cmp(c, pred::SLT, s, low);
        let s = self.s.m.select(c, below, low, s);
        let signed = self.s.m.bin(c, Bin::And, s, m);
        let int = self.s.m.select(c, v.signed, signed, unsigned);
        // Floats.
        // (To nearest even, as D3D12 stores a half: the host's own
        // conversion rounds as it likes.)
        let xf = self.as_float(x);
        let half = self.narrow16_even(xf);
        let small = self.small_float(x, w, m);
        let c = self.cur;
        let is16 = self.is_const(w, 16);
        let low16 = k(self, 0xFFFF);
        let half = self.s.m.bin(c, Bin::And, half, low16);
        let f = self.s.m.select(c, is16, half, small);
        let wide = self.is_const(w, 32);
        let f = self.s.m.select(c, wide, x, f);
        self.s.m.select(c, v.float, f, int)
    }

    /// The float bits `x` as the unsigned float of `w` bits (11 or 10: a
    /// half's exponent and the top 6 or 5 bits of its mantissa; `m` its
    /// mask), to nearest even as D3D12 stores it: negative values 0, those
    /// past the largest that one, infinity and NaNs kept.
    fn small_float(&mut self, x: V, w: V, m: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (zero, one, k31, k23) = (k(self, 0), k(self, 1), k(self, 31), k(self, 23));
        // Mantissa bits dropped: 23 less the field's 6 or 5.
        let k28 = k(self, 28);
        let drop = self.s.m.bin(c, Bin::Sub, k28, w);
        let drop = self.s.m.bin(c, Bin::And, drop, k31);
        // Below the half normals: the mantissa with its leading 1, shifted
        // down to the denormal's place.
        let e = self.s.m.bin(c, Bin::LShr, x, k23);
        let k113 = k(self, 113);
        let shift = self.s.m.bin(c, Bin::Sub, k113, e);
        let far = k(self, 24);
        let none = self.s.m.cmp(c, pred::IUGE, shift, far);
        let shift = self.s.m.bin(c, Bin::And, shift, k31);
        let (lead, frac) = (k(self, 0x80_0000), k(self, 0x7F_FFFF));
        let mant = self.s.m.bin(c, Bin::And, x, frac);
        let mant = self.s.m.bin(c, Bin::Or, mant, lead);
        let mant = self.s.m.bin(c, Bin::LShr, mant, shift);
        let mant = self.s.m.select(c, none, zero, mant);
        // The normals: the exponent rebiased (112 less).
        let rebias = k(self, 0xC800_0000);
        let normal = self.s.m.bin(c, Bin::Add, x, rebias);
        let least = k(self, 0x3880_0000);
        let tiny = self.s.m.cmp(c, pred::IULT, x, least);
        let i = self.s.m.select(c, tiny, mant, normal);
        // To nearest even: half less one, plus the last kept bit.
        let odd = self.s.m.bin(c, Bin::LShr, i, drop);
        let odd = self.s.m.bin(c, Bin::And, odd, one);
        let less = self.s.m.bin(c, Bin::Sub, drop, one);
        let half = self.s.m.bin(c, Bin::Shl, one, less);
        let half = self.s.m.bin(c, Bin::Sub, half, one);
        let i = self.s.m.bin(c, Bin::Add, i, half);
        let i = self.s.m.bin(c, Bin::Add, i, odd);
        let r = self.s.m.bin(c, Bin::LShr, i, drop);
        // The ends: the largest is exponent 30 with every mantissa bit
        // (one below infinity, which is the mask less the mantissa).
        let k5 = k(self, 5);
        let mb = self.s.m.bin(c, Bin::Sub, w, k5);
        let inf = k(self, 31);
        let inf = self.s.m.bin(c, Bin::Shl, inf, mb);
        let most = self.s.m.bin(c, Bin::Sub, inf, one);
        let over = self.s.m.cmp(c, pred::IUGT, r, most);
        let r = self.s.m.select(c, over, most, r);
        let (all, abs) = (k(self, 0x7F80_0000), k(self, 0x7FFF_FFFF));
        let a = self.s.m.bin(c, Bin::And, x, abs);
        let is_inf = self.s.m.cmp(c, pred::EQ, a, all);
        let r = self.s.m.select(c, is_inf, inf, r);
        let negative = self.s.m.cmp(c, pred::SLT, x, zero);
        let r = self.s.m.select(c, negative, zero, r);
        let nan = self.s.m.cmp(c, pred::IUGT, a, all);
        self.s.m.select(c, nan, m, r)
    }

    /// [`Self::store_field`] for a normalised format: the float clamped
    /// (NaN 0), scaled by the largest code and rounded half away from 0.
    fn store_norm(&mut self, v: &RawView, x: V, m: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let fk = |l: &mut Self, x: f32| l.s.m.f32(x.to_bits());
        let (zero, one, minus, half, minus_half) = (
            fk(self, 0.0),
            fk(self, 1.0),
            fk(self, -1.0),
            fk(self, 0.5),
            fk(self, -0.5),
        );
        let xf = self.as_float(x);
        // The low end: 0, or -1 for a signed format (NaN: 0).
        let nan = self.s.m.cmp(c, pred::UNO, xf, xf);
        let bottom = self.s.m.select(c, v.snorm, minus, zero);
        let above = self.s.m.cmp(c, pred::OGT, xf, bottom);
        let t = self.s.m.select(c, above, xf, bottom);
        let t = self.s.m.select(c, nan, zero, t);
        let below = self.s.m.cmp(c, pred::OLT, t, one);
        let t = self.s.m.select(c, below, t, one);
        // The largest code: the mask, or half of it for a signed format.
        let k1 = self.s.m.i32(1);
        let high = self.s.m.bin(c, Bin::LShr, m, k1);
        let scale = self.s.m.select(c, v.snorm, high, m);
        let scale = self.s.m.cast(c, Cast::UiToFp, scale, f32t);
        let y = self.s.m.bin(c, Bin::Mul, t, scale);
        let positive = self.s.m.cmp(c, pred::OGE, y, zero);
        let round = self.s.m.select(c, positive, half, minus_half);
        let y = self.s.m.bin(c, Bin::Add, y, round);
        let n = self.s.m.cast(c, Cast::FpToSi, y, self.s.t.i32);
        self.s.m.bin(c, Bin::And, n, m)
    }

    /// Stores `vals` (four whole dwords, or for [`TypedMode::D16`] four
    /// 16-bit values) to element `element` (none: the first) of the typed
    /// view behind raw handle `h`, in the lanes `guard` lets through; an
    /// element outside the view is not written. The format's channels
    /// only: an element of less than a dword goes by two atomics on its
    /// dword, which leave the neighbours other lanes store alone.
    pub(super) fn typed_raw_store(
        &mut self,
        h: V,
        element: Option<V>,
        vals: &[V],
        mode: TypedMode,
        guard: Option<V>,
    ) -> Result<(), Why> {
        debug_assert_eq!(vals.len(), 4);
        let v = self.raw_view_word(h)?;
        let element = element.unwrap_or(self.s.m.i32(0));
        let (inside, byte, dword, sh) = self.raw_element(&v, element);
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (zero, k5, k31, low16, k16) = (
            k(self, 0),
            k(self, 5),
            k(self, 31),
            k(self, 0xFFFF),
            k(self, 16),
        );
        let active = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, inside),
            None => inside,
        };
        let outer = self.begin_guarded(Some(active));
        let c = self.cur;
        // (whole value, width, mask, field unless normalised, 16 bits as
        // they are)
        let mut fields = Vec::new();
        for (ch, &x) in vals.iter().enumerate() {
            let (_, w) = v.channels[ch];
            let (m, _) = self.low_bits(w);
            let half = self.is_const(w, 16);
            let (x, own) = match mode {
                TypedMode::Whole => (x, None),
                TypedMode::Halves => (x, Some(half)),
                TypedMode::D16 => {
                    // The half as the whole value the format takes: an
                    // integer's 16 bits extended, a float widened.
                    let up = self.s.m.bin(c, Bin::Shl, x, k16);
                    let s = self.s.m.bin(c, Bin::AShr, up, k16);
                    let int = self.s.m.select(c, v.signed, s, x);
                    let f = self.f16_to_f32(c, x);
                    let f = self.as_int(f);
                    let whole = self.s.m.select(c, v.integer, int, f);
                    // A 16-bit float or integer channel takes the bits.
                    let t = self.s.m.bool(true);
                    let plain = self.s.m.bin(c, Bin::Xor, v.norm, t);
                    (whole, Some(self.s.m.bin(c, Bin::And, half, plain)))
                }
            };
            let f = self.store_field(&v, x, w, m);
            let f = match own {
                Some(own) => {
                    let bits = self.s.m.bin(c, Bin::And, vals[ch], low16);
                    self.s.m.select(c, own, bits, f)
                }
                None => f,
            };
            fields.push((x, m, f, own));
        }
        let at = self.begin_guarded(Some(v.norm));
        let pairs: Vec<(V, V)> = fields
            .iter()
            .map(|&(x, m, f, own)| {
                let n = self.store_norm(&v, x, m);
                let n = match (own, mode) {
                    // (A normalised 16-bit channel read as halves keeps
                    // the bits; a d16 store converts.)
                    (Some(own), TypedMode::Halves) => self.s.m.select(self.cur, own, f, n),
                    _ => n,
                };
                (n, f)
            })
            .collect();
        let values = self.end_guarded(at, &pairs);
        let c = self.cur;
        // The element's dwords.
        let mut words = [zero; 4];
        for (ch, f) in values.into_iter().enumerate() {
            let (p, _) = v.channels[ch];
            let n = k(self, ch as u32);
            let present = self.s.m.cmp(c, pred::IULE, n, v.last);
            let f = self.s.m.select(c, present, f, zero);
            let p = self.s.m.bin(c, Bin::Add, p, sh);
            let n = self.s.m.bin(c, Bin::LShr, p, k5);
            let by = self.s.m.bin(c, Bin::And, p, k31);
            let x = self.s.m.bin(c, Bin::Shl, f, by);
            for (j, word) in words.iter_mut().enumerate().take(ch + 1) {
                let here = self.is_const(n, j as u32);
                let part = self.s.m.select(c, here, x, zero);
                *word = self.s.m.bin(c, Bin::Or, *word, part);
            }
        }
        self.mark_view_write(h, byte, v.size, None);
        let c = self.cur;
        let (iu, four) = (self.s.m.undef(self.s.t.i32), k(self, 4));
        let void = self.s.t.void;
        let small = self.s.m.cmp(c, pred::IULT, v.size, four);
        let (narrow, wide, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(c, Term::CondBr(small, narrow, wide));
        // Less than a dword: clear the element's bits, then set them.
        self.cur = narrow;
        let (k3, k32, all) = (k(self, 3), k(self, 32), k(self, u32::MAX));
        let bits = self.s.m.bin(narrow, Bin::Shl, v.size, k3);
        let up = self.s.m.bin(narrow, Bin::Sub, k32, bits);
        let field = self.s.m.bin(narrow, Bin::LShr, all, up);
        let field = self.s.m.bin(narrow, Bin::Shl, field, sh);
        let keep = self.s.m.bin(narrow, Bin::Xor, field, all);
        let set = self.s.m.bin(narrow, Bin::And, words[0], field);
        for (op, x) in [(1, keep), (2, set)] {
            let args = [h, k(self, op), dword, iu, iu, x];
            self.atomic_bin_op(narrow, &args);
        }
        self.s.m.terminate(narrow, Term::Br(join));
        // Whole dwords: as many as the element has.
        self.cur = wide;
        for (j, &x) in words.iter().enumerate() {
            let need = (j > 0).then(|| {
                let n = k(self, 4 * j as u32);
                self.s.m.cmp(self.cur, pred::IUGT, v.size, n)
            });
            let at = self.begin_guarded(need);
            let off = k(self, 4 * j as u32);
            let off = self.s.m.bin(self.cur, Bin::Add, dword, off);
            let args = [h, off, iu, x, iu, iu, iu, self.s.m.i8(1), four];
            self.s.op(
                self.cur,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &args,
            );
            self.end_guarded(at, &[]);
        }
        self.s.m.terminate(self.cur, Term::Br(join));
        self.cur = join;
        self.end_guarded(outer, &[]);
        Ok(())
    }
}
