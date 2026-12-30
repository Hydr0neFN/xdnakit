# k2dq_u2_merge.py: merge k2dq_u2_x0.s + k2dq_u2_x1.s sharing init, blk header, and tail (~1,700 B total < k2d 1,840 B!)
# Entrypoints:
#   k2dq_u2_x0(p0=S, p1=ds, p2=dq, p3=bias, p4=O, r0=m_odd)
#   k2dq_u2_x1(p0=S, p1=ds, p2=dq, p3=bias, p4=O, p5=R0, r0=m_odd)
import re

def extract_loop(fn):
    ls = open(f"{fn}.s").read().splitlines()
    a = ls.index(f".L{fn}_loop:")
    b = ls.index(f".L{fn}_end:")
    # include the bundle right after _end label!
    return ls[a + 1:b] + [f".L{fn}_end:", ls[b + 1]]

l0 = extract_loop("k2dq_u2_x0")
l1 = extract_loop("k2dq_u2_x1")

# Verify both use exact same k_sw=2, N_IT=6, pre_p0=192, pre_p1=96 (and x1 has pre_pr=96)!
for fn in ("k2dq_u2_x0", "k2dq_u2_x1"):
    txt = open(f"{fn}.s").read()
    assert "mova\tr15, #3" in txt and "mova\tr11, #6" in txt, fn
    assert "movxm\tm1, #-192" in txt and "movxm\tm1, #-96" in txt, fn

# Shared single-file assembly!
# Note: r2 holds mode (0 = x0, 1 = x1); untouched by both loops and tail!
# Wait: save/restore sp, r16, p6 identically for both.
# Stack slots (relative to original sp, before +288):
#   [+0] r16, [+4] p6, [+8] m_odd, [+12] b, [+16] S_b, [+20] ds_base, [+24] R0_b, [+28] R1_b
# After paddb [sp], #288:
#   -288 r16, -284 p6, -280 m_odd, -276 b, -272 S_b, -268 ds_base, -264 R0_b, -260 R1_b
out = [
    '\t.section\t.text.k2dq_u2,"ax",@progbits',
    '\t.globl\tk2dq_u2_x0',
    '\t.p2align\t4',
    '\t.type\tk2dq_u2_x0,@function',
    'k2dq_u2_x0:',
    '\tj\t#.Lk2dq_u2_go',
    '\tmova\tr2, #0',
    '\tst\tr16, [sp, #0]',
    '\tst\tp6, [sp, #4]',
    '\tst\tr0, [sp, #8]',
    '\tmova\tr1, #0',
    '\t.globl\tk2dq_u2_x1',
    '\t.p2align\t4',
    '\t.type\tk2dq_u2_x1,@function',
    'k2dq_u2_x1:',
    '\tmova\tr2, #1',
    '\tst\tr16, [sp, #0]',
    '\tst\tp6, [sp, #4]',
    '\tst\tr0, [sp, #8]',
    '\tmova\tr1, #0',
    '.Lk2dq_u2_go:',
    '\tst\tr1, [sp, #12]',
    '\tpaddb\t[sp], #32',
    '\tmov\tr16, sp\t;\tmova\tr14, #1',
    '\tpaddb\t[sp], #256\t;\tmova\tr15, #3',
    '\tmov\tr12, p4\t;\tmova\tr3, #3',
    '\tmov\ts0, r1\t;\tmova\tr7, #2',
    '\tmov\tdj0, r1\t;\tmova\tr6, #14',
    '\tmova\tr8, #28',
    '\tmova\tr9, #60',
    '\tmova\tr4, #16',
    '\tmova\tr5, #48',
    '\tmovxm\tr11, #21249',
    '\tvbcst.16\tx0, r11',
    '\tmovxm\tr11, #19201',
    '\tvbcst.16\tx2, r11',
    '\tmovxm\tr11, #16256',
    '\tnop',
    '\tvconv.fp32.bf16\tbml0, wl0',
    '\tvconv.fp32.bf16\tbml1, wl2',
    '\tvbcst.16\tx0, r11',
    '\tvbcst.16\tx2, r1',
    '\tvclr\tbmh0',
    '\tnop',
    '\tvmov\twh0, wl2',
    '\tvmov\twh3, wl2',
    '\tvmov\twh4, wl2',
    '\tvmov\twh5, wl2',
    '\tmovxm\tm0, #512\t;\tst\tp0, [sp, #-272]',
    '\tst\tp1, [sp, #-268]',
    '\tjz\tr2, #.Lk2dq_u2_init0',
    '\tmovxm\tm1, #4096',
    '\tmov\tp6, p5',
    '\tpaddb\t[p6], m1',
    '\tmovxm\tls, #.Lk2dq_u2_x0_loop',
    '\tmovxm\tle, #.Lk2dq_u2_x0_end',
    '\tst\tp5, [sp, #-264]',
    '\tst\tp6, [sp, #-260]',
    '\tmovxm\tls, #.Lk2dq_u2_x1_loop',
    '\tmovxm\tle, #.Lk2dq_u2_x1_end',
    '.Lk2dq_u2_init0:',
    '.Lk2dq_u2_blk:',
    '\tlda\tp0, [sp, #-272]',
    '\tlda\tp1, [sp, #-268]',
    '\tvldb.128\twl2, [p2, dj0]',
    '\tpaddb\t[p2], #16',
    '\tvlda\tamhl1, [p3, #0]',
    '\tvlda\tamhh1, [p3], #32',
    '\tmov\tp4, r16',
    '\tmova\tr10, #0',
    '\tmova\tr11, #6',
    '\tadd.nc\tlc, r11, #0',
    '\tmovxm\tm1, #-192',
    '\tpaddb\t[p0], m1',
    '\tmovxm\tm1, #-96',
    '\tpaddb\t[p1], m1',
    '\tvshift\tx1, x0, x2, r4',
    '\tvshift\tx1, x1, x2, r5',
    '\tnop',
    '\tvmov\twh1, wl1',
    '\tjnz\tr2, #.Lk2dq_u2_pre1',
    '\tnop', '\tnop', '\tnop', '\tnop', '\tnop',
    '\t.p2align\t4',
    '.Lk2dq_u2_x0_loop:',
] + l0 + [
    '\tj\t#.Lk2dq_u2_tail',
    '\tlda\tr11, [sp, #-276]',
    '\tlda\tr10, [sp, #-280]',
    '\tlda\tp0, [sp, #-272]',
    '\tmovxm\tr27, #512',
    '\tadd\tr12, r12, r27',
    '.Lk2dq_u2_pre1:',
    '\tlda\tp5, [sp, #-264]',
    '\tlda\tp6, [sp, #-260]',
    '\tnop', '\tnop', '\tnop', '\tnop', '\tnop', '\tnop',
    '\tmovxm\tm1, #-96',
    '\tpaddb\t[p5], m1',
    '\tpaddb\t[p6], m1',
    '\t.p2align\t4',
    '.Lk2dq_u2_x1_loop:',
] + l1 + [
    '\tlda\tr11, [sp, #-276]',
    '\tlda\tr10, [sp, #-280]',
    '\tlda\tp0, [sp, #-272]',
    '\tmovxm\tr27, #512',
    '\tadd\tr12, r12, r27',
    '.Lk2dq_u2_tail:',
    '\tnop', '\tnop', '\tnop', '\tnop',
    '\tadd\tr11, r11, r14',
    '\tst\tr11, [sp, #-276]',
    '\tand\tr27, r11, r14',
    '\tmovxm\tr14, #2048',
    '\tadd\tr10, r10, r14',
    '\tmovxm\tr14, #128',
    '\tsel.nez\tr10, r14, r10, r27',
    '\tmov\tm1, r10',
    '\tpaddb\t[p0], m1',
    '\tst\tp0, [sp, #-272]',
    '\tmova\tr14, #1',
    '\tjz\tr2, #.Lk2dq_u2_chk',
    '\tnop', '\tnop', '\tnop', '\tnop', '\tnop',
    '\tlda\tp5, [sp, #-264]',
    '\tlda\tp6, [sp, #-260]',
    '\tnop', '\tnop', '\tnop', '\tnop', '\tnop', '\tnop',
    '\tpaddb\t[p5], m0',
    '\tpaddb\t[p6], m0',
    '\tst\tp5, [sp, #-264]',
    '\tst\tp6, [sp, #-260]',
    '.Lk2dq_u2_chk:',
    '\tmova\tr27, #8',
    '\tlt\tr27, r11, r27',
    '\tjnz\tr27, #.Lk2dq_u2_blk',
    '\tnop', '\tnop', '\tnop', '\tnop', '\tnop',
    '\tpaddb\t[sp], #-256',
    '\tpaddb\t[sp], #-32',
    '\tlda\tr16, [sp, #0]',
    '\tlda\tp6, [sp, #4]',
    '\tnop', '\tnop', '\tnop', '\tnop', '\tnop', '\tnop',
    '\tret lr',
    '\tnop', '\tnop', '\tnop', '\tnop', '\tnop',
    '.Lfunc_end_k2dq_u2:',
    '\t.size\tk2dq_u2_x0, .Lfunc_end_k2dq_u2-k2dq_u2_x0',
    '\t.size\tk2dq_u2_x1, .Lfunc_end_k2dq_u2-k2dq_u2_x1',
]
open("k2dq_u2.s", "w", newline="\n").write("\n".join(out) + "\n")
print(f"Wrote k2dq_u2.s: {len(out)} lines")
