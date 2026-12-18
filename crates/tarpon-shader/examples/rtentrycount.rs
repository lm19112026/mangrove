//! `rtentrycount <container> [...]`: how many instructions the wide
//! ray-tracing record patch changes in each title shader container.
use tarpon_shader::{Container, FourCC, native::native_programs, rt_entry};

fn main() {
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).expect("container");
        let container = Container::parse(&data).expect("DXBC container");
        let part = container.part(FourCC(*b"DXIL")).expect("DXIL part");
        for p in native_programs(part.data).expect("native programs") {
            let mut code = p.code.clone();
            let n = rt_entry::patch(&mut code, p.wave64);
            if n > 0 {
                println!("{path} {n}");
            }
        }
    }
}
