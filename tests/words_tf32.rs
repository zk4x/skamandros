//! Uncommitted probe (do not commit): dump the three Tensix core streams of
//! the tf32 single-tile matmul (`MATMUL_F32`) at HEAD, decoded, to compare the
//! per-trip unpack block against ttnn's own `bmm_metal2` trisc1 asm.

use skamandros::compile;
use skamandros::kernel::Kernel;
use skamandros::kernel::Target;

const BODY: &str = "\
grid 1,1
%pa = param tf32 1024
%pb = param tf32 1024
%out = param f32 1024
%ba = buffer tf32 32,32
%bb = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn dump_tf32_matmul_streams() {
    let kernel = Kernel::parse(BODY).expect("the program parses");
    let module = compile::compile(&kernel, Target::Blackhole).expect("it compiles");
    let ours = &module.blackhole().cores;
    for (role, r) in [("unpack", 0usize), ("math", 1), ("pack", 2)] {
        println!("{role} {} words", ours[r].len());
        for (i, w) in ours[r].iter().enumerate() {
            println!("{role} {i} {w:08x}");
        }
    }
}
