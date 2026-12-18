//! The depth bounds test for a host without one ([`Options::depth_bounds`]).
//!
//! D3D12 tests the depth already stored in the depth buffer at the pixel,
//! not the fragment's own, against the bounds `OMSetDepthBounds` set, before
//! the pixel program runs; a pixel outside `[min, max]` is discarded. The
//! translation does the same first thing in the entry block: it loads the
//! pixel's stored depth through a shader view of the depth buffer, the
//! host's (heap index in user-data dword 0 of [`USER_DEPTH_BOUNDS`]), and
//! discards when it is outside the bounds in dwords 1 and 2 (or NaN). The
//! discard also keeps the program from being marked early-depth, which
//! would let the hardware write stencil before it.
//!
//! [`Options::depth_bounds`]: super::super::Options::depth_bounds
//! [`USER_DEPTH_BOUNDS`]: super::super::USER_DEPTH_BOUNDS

use super::*;

impl Lower<'_> {
    pub(super) fn depth_bounds_prologue(&mut self) -> Result<(), Stop> {
        if !self.x.depth_bounds || !self.s.pixel {
            return Ok(());
        }
        // The console signature lists the position only when the program
        // reads it.
        if !self.s.inputs.iter().any(|e| e.kind == 3) {
            let row = self
                .s
                .inputs
                .iter()
                .filter_map(|e| e.row)
                .map(|r| r + 1)
                .max()
                .unwrap_or(0);
            self.s.inputs.push(SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            });
        }
        let (Val::I32(x), Val::I32(y)) = (
            self.input(Input::Position(0)),
            self.input(Input::Position(1)),
        ) else {
            return Err(unsupported(0, "the pixel position for the depth bounds"));
        };
        // Three dwords past the console's own user data.
        let first = self
            .x
            .native
            .layout
            .iter()
            .map(|e| u32::from(e.user_data) + e.sgprs)
            .max()
            .unwrap_or(0)
            .max(self.s.user_data);
        let root = RootType::Other(super::super::USER_DEPTH_BOUNDS);
        let [view, min, max] = [0, 1, 2].map(|dword| {
            self.user_at(UserData {
                index: first + dword,
                slot: 0,
                root,
                dword,
            })
        });
        let c = self.s.entry;
        let (xf, yf) = (self.as_float(x), self.as_float(y));
        let [xi, yi] = [xf, yf].map(|f| self.s.m.cast(c, Cast::FpToUi, f, self.s.t.i32));
        let zero = self.s.m.i32(0);
        let u = self.s.m.undef(self.s.t.i32);
        // A `Texture2D<float>` of the depth buffer: its depth in channel 0.
        let h = self.s.heap_handle(c, view, false, false, (2, 0x409));
        let r = self.s.op(
            c,
            "textureLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            66,
            &[h, zero, xi, yi, u, u, u, u],
        );
        let depth = self.s.m.extract(c, r, 0);
        let (min, max) = (self.as_float(min), self.as_float(max));
        let above = self.s.m.cmp(c, pred::OGE, depth, min);
        let below = self.s.m.cmp(c, pred::OLE, depth, max);
        let inside = self.s.m.bin(c, Bin::And, above, below);
        let yes = self.s.m.bool(true);
        let kill = self.s.m.bin(c, Bin::Xor, inside, yes);
        self.s
            .op(c, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
        self.has_discard = true;
        Ok(())
    }
}
