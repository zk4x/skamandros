The row's tt-metal binaries, as Tensix words.

`bmm_large_block_zm_fused_bias_activation` is the compute kernel ttnn's
`MatmulMultiCoreReuseMultiCastProgramConfig` (12x10 grid, `in0_block_w=4`,
`out_subblock_h=2`, `out_subblock_w=4`, `out_block_h=2`, `out_block_w=4`,
`per_core_M=2`, `per_core_N=4`, LoFi, `fp32_dest_acc_en=false`,
`packer_l1_acc=true`) ran for 640x1536x1536 bf8 on ttsim.

Source ELFs (ttnn's JIT cache):

    /tmp/opencode/ttnn-cache/tt-metal-cache7089160052086351345/kernels/
      bmm_large_block_zm_fused_bias_activation/2149484841414897714/
        trisc0/trisc0.elf   -> unpack.ttwords
        trisc1/trisc1.elf   -> math.ttwords
        trisc2/trisc2.elf   -> pack.ttwords

Each file holds, in program order, the hex of every 32-bit word
`/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-objdump` decodes as a Tensix
instruction (mnemonic beginning `tt`); the surrounding RISC-V words are
dropped, because our program's RISC-V scaffolding (CRT, calling convention,
loop form) is not tt-metal's and is not what is being held equal. The three
mover ELFs contain no Tensix word (tt-metal's movers are pure RISC-V), so there
is no fixture for them.
