//! Uncommitted probe (do not commit): dump the three Tensix core streams of
//! `programs/bf8_matmul_reuse.ir` at HEAD, decoded, to check whether the
//! unpack prologue writes the replay's TILE_SIZE_A GPR before the REPLAY load.

use skamandros::compile;
use skamandros::kernel::Kernel;
use skamandros::kernel::Target;

const BODY: &str = include_str!("../programs/bf8_matmul_reuse.ir");

#[test]
fn dump_bf8_matmul_streams() {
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
