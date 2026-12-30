	.section	.text.k2dq_x1,"ax",@progbits
	.globl	k2dq_x1
	.p2align	4
	.type	k2dq_x1,@function
k2dq_x1:
	movxm	ls, #.Lk2dq_x1_loop
	movxm	le, #.Lk2dq_x1_end
	mova	r11, #7
	mov	r15, p6
	mov	r13, r0
	movxm	r12, #-1920
	mova	r10, #1
	mova	r14, #1
	mova	r1, #0
	mov	s0, r1
	mov	dj0, r1
	mova	r3, #3
	mova	r7, #2
	mova	r6, #14
	mova	r8, #28
	mova	r9, #60
	mova	r4, #16
	mova	r5, #48
	movxm	r11, #21249
	vbcst.16	x0, r11
	movxm	r11, #19201
	vbcst.16	x2, r11
	nop
	movxm	r11, #16256
	nop
	vconv.fp32.bf16	bml0, wl0
	vconv.fp32.bf16	bml1, wl2
	vbcst.16	x0, r11
	vbcst.16	x2, r1
	vclr	bmh0
	nop
	vmov	wh0, wl2
	vmov	wh3, wl2
	vmov	wh4, wl2
	vldb.128	wl2, [p2, dj0]
	paddb	[p2], #16
	vlda	amhl1, [p3, #0]
	vlda	amhh1, [p3], #32
	mov	p6, p5
	movxm	m1, #4096
	movxm	m2, #288
	paddb	[p6], m1
	nop
	nop
	nop
	nop
	nop
	nop
	vshift	x1, x0, x2, r4
	vshift	x1, x1, x2, r5
	nop
	vmov	wh1, wl1
	add.nc	lc, r11, #0
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	vldb	wl9, [p0], #32
	vldb	wh9, [p0], #32
	nop
	nop
	nop
	nop
	nop
	nop
	vshuffle	x8, x9, x9, r3
	vshuffle	x5, x9, x9, r7
	vups.s32.s16	cm7, x8, s0
	vups.s32.d16	cm4, x5, s0
	vadd	cm3, cm7, cm0, r1
	vldb	wl7, [p0], #32
	vldb	wh7, [p0], #160	;	vadd	cm7, cm4, cm1, r1
	vsub.f	bml8, bml3, bml0, r8
	nop
	vsub.f	bml5, bml7, bml1, r8
	nop
	nop
	vadd.f	bml8, bml8, bml5, r8
	vshuffle	x5, x7, x7, r3
	vshuffle	x6, x7, x7, r7
	vldb	wl9, [p0], #32	;	vups.s32.s16	cm4, x5, s0
	vldb	wh9, [p0], #32
	vups.s32.d16	cm6, x6, s0	;	vadd	cm3, cm4, cm0, r1
	vconv.bf16.fp32	wl3, bml8
	vadd	cm2, cm6, cm1, r1
	vmsc.f	bml4, bml8, x3, x0, r9
	vsub.f	bml8, bml3, bml0, r8
	vmov	wl6, wl3	;	vsub.f	bml7, bml2, bml1, r8
	vshuffle	x8, x9, x9, r3
	vshuffle	x5, x9, x9, r7
	vups.s32.s16	cm2, x8, s0	;	vadd.f	bml5, bml8, bml7, r8
	vconv.bf16.fp32	wh6, bml4	;	vups.s32.d16	cm7, x5, s0
	vadd	cm2, cm2, cm0, r1
	vldb	wl7, [p0], #32	;	vmac.f	bml7, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	vadd	cm8, cm7, cm1, r1
	vsub.f	bml3, bml2, bml0, r8
	vconv.bf16.fp32	wl3, bml5
	vsub.f	bml2, bml8, bml1, r8
	vmsc.f	bml5, bml5, x3, x0, r9
	vconv.bf16.fp32	wl4, bml7
	vadd.f	bml3, bml3, bml2, r8
	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml7, bml7, x4, x0, r9
	vshuffle	x6, x7, x7, r7
	vldb	wl9, [p0], #32	;	vups.s32.s16	cm2, x5, s0
	vldb	wh9, [p0], #32	;	vconv.bf16.fp32	wh5, bml5	;	vmov	wl5, wl3
	vups.s32.d16	cm2, x6, s0	;	vadd	cm7, cm2, cm0, r1
	vconv.bf16.fp32	wl3, bml3	;	vmov	wl7, wl4	;	vmac.f	bml4, bmh0, x5, x1, r9
	vconv.bf16.fp32	wh7, bml7	;	vadd	cm6, cm2, cm1, r1
	vldb	wl8, [p1], #32	;	vmsc.f	bml7, bml3, x3, x0, r9
	vsub.f	bml6, bml7, bml0, r8
	vmov	wl6, wl3	;	vsub.f	bml5, bml6, bml1, r8
	vshuffle	x8, x9, x9, r3
	vconv.bf16.fp32	wl4, bml4	;	vshuffle	x5, x9, x9, r7
	vldb	wl9, [p5], #32	;	vups.s32.s16	cm7, x8, s0	;	vadd.f	bml5, bml6, bml5, r8
	vldb	wl8, [p6], #32	;	vconv.bf16.fp32	wh6, bml7	;	vups.s32.d16	cm4, x5, s0	;	vmsc.f	bml8, bml4, x4, x0, r9
	vshuffle	x10, x8, x8, r6	;	vadd	cm3, cm7, cm0, r1
	vldb	wl7, [p0], #32	;	vmov	wl6, wl10	;	vmac.f	bml6, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	vmov	wh6, wl10	;	vadd	cm7, cm4, cm1, r1
	vmov	wl5, wh10	;	vsub.f	bml8, bml3, bml0, r8
	vconv.bf16.fp32	wl3, bml5	;	vmov	wh5, wh10	;	vmac.f	bml7, bmh1, x7, x6, r9
	vconv.bf16.fp32	wh11, bml8	;	vmov	wl11, wl4	;	vsub.f	bml5, bml7, bml1, r8
	vshuffle	x6, x9, x8, r6	;	vmsc.f	bml4, bml5, x3, x0, r9
	vconv.bf16.fp32	wl4, bml6	;	vconv.fp32.bf16	bml3, wl6	;	vmac.f	bml5, bmh1, x11, x5, r9
	vconv.fp32.bf16	bml2, wh6	;	vadd.f	bml8, bml8, bml5, r8
	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml6, bml6, x4, x0, r9
	vshuffle	x6, x7, x7, r7	;	vadd.f	bml3, bml7, bml3, r8
	vldb	wl9, [p0], #32	;	vups.s32.s16	cm4, x5, s0	;	vadd.f	bml7, bml5, bml2, r8
	vldb	wh9, [p0], #32	;	vconv.bf16.fp32	wh5, bml4	;	vmov	wl5, wl3
	vups.s32.d16	cm6, x6, s0	;	vadd	cm3, cm4, cm0, r1
	vconv.bf16.fp32	wl3, bml8	;	vmov	wl7, wl4	;	vmac.f	bml6, bmh0, x5, x1, r9
	vconv.bf16.fp32	wh7, bml6	;	vadd	cm2, cm6, cm1, r1
	vldb	wl8, [p1], #32	;	vconv.bf16.fp32	wl6, bml3	;	vmsc.f	bml4, bml8, x3, x0, r9
	vconv.bf16.fp32	wl5, bml7	;	vsub.f	bml8, bml3, bml0, r8
	vst	wl6, [p4], #32	;	vmov	wl6, wl3	;	vsub.f	bml7, bml2, bml1, r8
	vst	wl5, [p4], #32	;	vshuffle	x8, x9, x9, r3
	vconv.bf16.fp32	wl4, bml6	;	vshuffle	x5, x9, x9, r7
	vldb	wl8, [p5], #32	;	vups.s32.s16	cm2, x8, s0	;	vadd.f	bml5, bml8, bml7, r8
	vldb	wl6, [p6], #32	;	vconv.bf16.fp32	wh6, bml4	;	vups.s32.d16	cm7, x5, s0	;	vmsc.f	bml3, bml6, x4, x0, r9
	vshuffle	x9, x8, x8, r6	;	vadd	cm2, cm2, cm0, r1
	vldb	wl7, [p0], #32	;	vmov	wl5, wl9	;	vmac.f	bml7, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	vmov	wh5, wl9	;	vadd	cm8, cm7, cm1, r1
	vmov	wl10, wh9	;	vsub.f	bml3, bml2, bml0, r8
	vconv.bf16.fp32	wl3, bml5	;	vmov	wh10, wh9	;	vmac.f	bml8, bmh1, x7, x5, r9
	vconv.bf16.fp32	wh11, bml3	;	vmov	wl11, wl4	;	vsub.f	bml2, bml8, bml1, r8
	vshuffle	x5, x8, x6, r6	;	vmsc.f	bml5, bml5, x3, x0, r9
	vconv.bf16.fp32	wl4, bml7	;	vconv.fp32.bf16	bml4, wl5	;	vmac.f	bml2, bmh1, x11, x10, r9
	vconv.fp32.bf16	bml6, wh5	;	vadd.f	bml3, bml3, bml2, r8
	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml7, bml7, x4, x0, r9
	vshuffle	x6, x7, x7, r7	;	vadd.f	bml6, bml8, bml4, r8
	vldb	wl9, [p0], #32	;	vups.s32.s16	cm2, x5, s0	;	vadd.f	bml4, bml2, bml6, r8
	vldb	wh9, [p0], #32	;	vconv.bf16.fp32	wh5, bml5	;	vmov	wl5, wl3
	vups.s32.d16	cm2, x6, s0	;	vadd	cm7, cm2, cm0, r1
	vconv.bf16.fp32	wl3, bml3	;	vmov	wl7, wl4	;	vmac.f	bml4, bmh0, x5, x1, r9
	vconv.bf16.fp32	wh7, bml7	;	vadd	cm6, cm2, cm1, r1
	vldb	wl8, [p1], #32	;	vconv.bf16.fp32	wl6, bml6	;	vmsc.f	bml7, bml3, x3, x0, r9
	vconv.bf16.fp32	wl5, bml4	;	vsub.f	bml6, bml7, bml0, r8
	vst	wl6, [p4], #32	;	vmov	wl6, wl3	;	vsub.f	bml5, bml6, bml1, r8
	vst	wl5, [p4], #32	;	vshuffle	x8, x9, x9, r3
	vconv.bf16.fp32	wl4, bml4	;	vshuffle	x5, x9, x9, r7
	vldb	wl9, [p5], #32	;	vups.s32.s16	cm7, x8, s0	;	vadd.f	bml5, bml6, bml5, r8
	vldb	wl8, [p6], #32	;	vconv.bf16.fp32	wh6, bml7	;	vups.s32.d16	cm4, x5, s0	;	vmsc.f	bml8, bml4, x4, x0, r9
	vshuffle	x10, x8, x8, r6	;	vadd	cm3, cm7, cm0, r1
	vldb	wl7, [p0], #32	;	vmov	wl6, wl10	;	vmac.f	bml6, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	vmov	wh6, wl10	;	vadd	cm7, cm4, cm1, r1
	vmov	wl5, wh10	;	vsub.f	bml8, bml3, bml0, r8
	vconv.bf16.fp32	wl3, bml5	;	vmov	wh5, wh10	;	vmac.f	bml7, bmh1, x7, x6, r9
	vconv.bf16.fp32	wh11, bml8	;	vmov	wl11, wl4	;	vsub.f	bml5, bml7, bml1, r8
	vshuffle	x6, x9, x8, r6	;	vmsc.f	bml4, bml5, x3, x0, r9
	vconv.bf16.fp32	wl4, bml6	;	vconv.fp32.bf16	bml3, wl6	;	vmac.f	bml5, bmh1, x11, x5, r9
	vconv.fp32.bf16	bml2, wh6	;	vadd.f	bml8, bml8, bml5, r8
	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml6, bml6, x4, x0, r9
	vshuffle	x6, x7, x7, r7	;	vadd.f	bml3, bml7, bml3, r8
	vldb	wl9, [p0], #32	;	vups.s32.s16	cm4, x5, s0	;	vadd.f	bml7, bml5, bml2, r8
	vldb	wh9, [p0], #32	;	vconv.bf16.fp32	wh5, bml4	;	vmov	wl5, wl3
	vups.s32.d16	cm6, x6, s0	;	vadd	cm3, cm4, cm0, r1
	vconv.bf16.fp32	wl3, bml8	;	vmov	wl7, wl4	;	vmac.f	bml6, bmh0, x5, x1, r9
	vconv.bf16.fp32	wh7, bml6	;	vadd	cm2, cm6, cm1, r1
	vldb	wl8, [p1], #32	;	vconv.bf16.fp32	wl6, bml3	;	vmsc.f	bml4, bml8, x3, x0, r9
	vconv.bf16.fp32	wl5, bml7	;	vsub.f	bml8, bml3, bml0, r8
	vst	wl6, [p4], #32	;	vmov	wl6, wl3	;	vsub.f	bml7, bml2, bml1, r8
	vst	wl5, [p4], #32	;	vshuffle	x8, x9, x9, r3
	vconv.bf16.fp32	wl4, bml6	;	vshuffle	x5, x9, x9, r7
	vldb	wl8, [p5], #32	;	vups.s32.s16	cm2, x8, s0	;	vadd.f	bml5, bml8, bml7, r8
	vldb	wl6, [p6], #32	;	vconv.bf16.fp32	wh6, bml4	;	vups.s32.d16	cm7, x5, s0	;	vmsc.f	bml3, bml6, x4, x0, r9
	vshuffle	x9, x8, x8, r6	;	vadd	cm2, cm2, cm0, r1
	vldb	wl7, [p0], #32	;	vmov	wl5, wl9	;	vmac.f	bml7, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	vmov	wh5, wl9	;	vadd	cm8, cm7, cm1, r1
	vmov	wl10, wh9	;	vsub.f	bml3, bml2, bml0, r8
	vconv.bf16.fp32	wl3, bml5	;	vmov	wh10, wh9	;	vmac.f	bml8, bmh1, x7, x5, r9
	vconv.bf16.fp32	wh11, bml3	;	vmov	wl11, wl4	;	vsub.f	bml2, bml8, bml1, r8
	vshuffle	x5, x8, x6, r6	;	vmsc.f	bml5, bml5, x3, x0, r9
	vconv.bf16.fp32	wl4, bml7	;	vconv.fp32.bf16	bml4, wl5	;	vmac.f	bml2, bmh1, x11, x10, r9
	vconv.fp32.bf16	bml6, wh5	;	vadd.f	bml3, bml3, bml2, r8
	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml7, bml7, x4, x0, r9
	vshuffle	x6, x7, x7, r7	;	vadd.f	bml6, bml8, bml4, r8
	vldb	wl9, [p0], #32	;	vups.s32.s16	cm2, x5, s0	;	vadd.f	bml4, bml2, bml6, r8
	vldb	wh9, [p0], #32	;	vconv.bf16.fp32	wh5, bml5	;	vmov	wl5, wl3
	vups.s32.d16	cm2, x6, s0	;	vadd	cm7, cm2, cm0, r1
	vconv.bf16.fp32	wl3, bml3	;	vmov	wl7, wl4	;	vmac.f	bml4, bmh0, x5, x1, r9
	vconv.bf16.fp32	wh7, bml7	;	vadd	cm6, cm2, cm1, r1
	vldb	wl8, [p1], #32	;	vconv.bf16.fp32	wl6, bml6	;	vmsc.f	bml7, bml3, x3, x0, r9
	vconv.bf16.fp32	wl5, bml4	;	vsub.f	bml6, bml7, bml0, r8
	.p2align	4
.Lk2dq_x1_loop:
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	xor	r10, r10, r14	;	vmov	wl6, wl3	;	vsub.f	bml5, bml6, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x8, x9, x9, r3	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml4	;	nopx	;	vshuffle	x5, x9, x9, r7	;	nopv
	vldb	wl9, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm7, x8, s0	;	vadd.f	bml5, bml6, bml5, r8
	vldb	wl8, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml7	;	nopx	;	vups.s32.d16	cm4, x5, s0	;	vmsc.f	bml8, bml4, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x8, x8, r6	;	vadd	cm3, cm7, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wl6, wl10	;	vmac.f	bml6, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wh6, wl10	;	vadd	cm7, cm4, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl5, wh10	;	vsub.f	bml8, bml3, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vmov	wh5, wh10	;	vmac.f	bml7, bmh1, x7, x6, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh11, bml8	;	nopx	;	vmov	wl11, wl4	;	vsub.f	bml5, bml7, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x9, x8, r6	;	vmsc.f	bml4, bml5, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vconv.fp32.bf16	bml3, wl6	;	vmac.f	bml5, bmh1, x11, x5, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml2, wh6	;	vadd.f	bml8, bml8, bml5, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml6, bml6, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml3, bml7, bml3, r8
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm4, x5, s0	;	vadd.f	bml7, bml5, bml2, r8
	vldb	wh9, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml4	;	nopx	;	vmov	wl5, wl3	;	nopv
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm6, x6, s0	;	vadd	cm3, cm4, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml8	;	nopx	;	vmov	wl7, wl4	;	vmac.f	bml6, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml6	;	nopx	;	mov	r27, r10	;	vadd	cm2, cm6, cm1, r1
	vldb	wl8, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl6, bml3	;	sel.eqz	r11, r12, r13, r27	;	nopm	;	vmsc.f	bml4, bml8, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml7	;	nopx	;	mov	m0, r11	;	vsub.f	bml8, bml3, bml0, r8
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml7, bml2, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x8, x9, x9, r3	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vshuffle	x5, x9, x9, r7	;	nopv
	vldb	wl8, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x8, s0	;	vadd.f	bml5, bml8, bml7, r8
	vldb	wl6, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml4	;	nopx	;	vups.s32.d16	cm7, x5, s0	;	vmsc.f	bml3, bml6, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x8, x8, r6	;	vadd	cm2, cm2, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wl5, wl9	;	vmac.f	bml7, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wh5, wl9	;	vadd	cm8, cm7, cm1, r1
	paddb	[p0], m0	;	nopa	;	nops	;	nopx	;	vmov	wl10, wh9	;	vsub.f	bml3, bml2, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vmov	wh10, wh9	;	vmac.f	bml8, bmh1, x7, x5, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh11, bml3	;	nopx	;	vmov	wl11, wl4	;	vsub.f	bml2, bml8, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x8, x6, r6	;	vmsc.f	bml5, bml5, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml7	;	nopx	;	vconv.fp32.bf16	bml4, wl5	;	vmac.f	bml2, bmh1, x11, x10, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml6, wh5	;	vadd.f	bml3, bml3, bml2, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml7, bml7, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml6, bml8, bml4, r8
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x5, s0	;	vadd.f	bml4, bml2, bml6, r8
	vldb	wh9, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl3	;	nopv
	vldb.128	wl2, [p2, dj0]	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm2, x6, s0	;	vadd	cm7, cm2, cm0, r1
	paddb	[p2], #16	;	nopa	;	vconv.bf16.fp32	wl3, bml3	;	nopx	;	vmov	wl7, wl4	;	vmac.f	bml4, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml7	;	nopxm	;	vadd	cm6, cm2, cm1, r1
	vldb	wl8, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl6, bml6	;	nopxm	;	vmsc.f	bml7, bml3, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml4	;	nopxm	;	vsub.f	bml6, bml7, bml0, r8
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml5, bml6, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x8, x9, x9, r3	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml4	;	nopx	;	vshuffle	x5, x9, x9, r7	;	nopv
	vldb	wl9, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm7, x8, s0	;	vadd.f	bml5, bml6, bml5, r8
	vldb	wl8, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml7	;	nopx	;	vups.s32.d16	cm4, x5, s0	;	vmsc.f	bml8, bml4, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x8, x8, r6	;	vadd	cm3, cm7, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wl6, wl10	;	vmac.f	bml6, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wh6, wl10	;	vadd	cm7, cm4, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl5, wh10	;	vsub.f	bml8, bml3, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vmov	wh5, wh10	;	vmac.f	bml7, bmh1, x7, x6, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh11, bml8	;	nopx	;	vmov	wl11, wl4	;	vsub.f	bml5, bml7, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x9, x8, r6	;	vmsc.f	bml4, bml5, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vconv.fp32.bf16	bml3, wl6	;	vmac.f	bml5, bmh1, x11, x5, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml2, wh6	;	vadd.f	bml8, bml8, bml5, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml6, bml6, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml3, bml7, bml3, r8
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm4, x5, s0	;	vadd.f	bml7, bml5, bml2, r8
	vldb	wh9, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml4	;	nopx	;	vmov	wl5, wl3	;	nopv
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm6, x6, s0	;	vadd	cm3, cm4, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml8	;	nopx	;	vmov	wl7, wl4	;	vmac.f	bml6, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml6	;	nopx	;	vshift	x1, x0, x2, r4	;	vadd	cm2, cm6, cm1, r1
	vldb	wl8, [p1], #-224	;	nopa	;	vconv.bf16.fp32	wl6, bml3	;	nopx	;	vshift	x1, x1, x2, r5	;	vmsc.f	bml4, bml8, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml7	;	nopx	;	vmov	wh1, wl1	;	vsub.f	bml8, bml3, bml0, r8
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml7, bml2, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x8, x9, x9, r3	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vshuffle	x5, x9, x9, r7	;	nopv
	vldb	wl8, [p5], m2	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x8, s0	;	vadd.f	bml5, bml8, bml7, r8
	vldb	wl6, [p6], m2	;	nopa	;	vconv.bf16.fp32	wh6, bml4	;	nopx	;	vups.s32.d16	cm7, x5, s0	;	vmsc.f	bml3, bml6, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x8, x8, r6	;	vadd	cm2, cm2, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wl5, wl9	;	vmac.f	bml7, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wh5, wl9	;	vadd	cm8, cm7, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl10, wh9	;	vsub.f	bml3, bml2, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vmov	wh10, wh9	;	vmac.f	bml8, bmh1, x7, x5, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh11, bml3	;	nopx	;	vmov	wl11, wl4	;	vsub.f	bml2, bml8, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x8, x6, r6	;	vmsc.f	bml5, bml5, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml7	;	nopx	;	vconv.fp32.bf16	bml4, wl5	;	vmac.f	bml2, bmh1, x11, x10, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml6, wh5	;	vadd.f	bml3, bml3, bml2, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml7, bml7, x4, x0, r9
	nopb	;	vlda	amhl1, [p3, #0]	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml6, bml8, bml4, r8
	vldb	wl9, [p0], #32	;	vlda	amhh1, [p3], #32	;	nops	;	nopx	;	vups.s32.s16	cm2, x5, s0	;	vadd.f	bml4, bml2, bml6, r8
	vldb	wh9, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl3	;	nopv
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm2, x6, s0	;	vadd	cm7, cm2, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml3	;	nopx	;	vmov	wl7, wl4	;	vmac.f	bml4, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml7	;	nopxm	;	vadd	cm6, cm2, cm1, r1
	vldb	wl8, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl6, bml6	;	nopxm	;	vmsc.f	bml7, bml3, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml4	;	nopxm	;	vsub.f	bml6, bml7, bml0, r8
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml5, bml6, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x8, x9, x9, r3	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml4	;	nopx	;	vshuffle	x5, x9, x9, r7	;	nopv
	vldb	wl9, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm7, x8, s0	;	vadd.f	bml5, bml6, bml5, r8
	vldb	wl8, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml7	;	nopx	;	vups.s32.d16	cm4, x5, s0	;	vmsc.f	bml8, bml4, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x8, x8, r6	;	vadd	cm3, cm7, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wl6, wl10	;	vmac.f	bml6, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wh6, wl10	;	vadd	cm7, cm4, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl5, wh10	;	vsub.f	bml8, bml3, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vmov	wh5, wh10	;	vmac.f	bml7, bmh1, x7, x6, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh11, bml8	;	nopx	;	vmov	wl11, wl4	;	vsub.f	bml5, bml7, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x9, x8, r6	;	vmsc.f	bml4, bml5, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vconv.fp32.bf16	bml3, wl6	;	vmac.f	bml5, bmh1, x11, x5, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml2, wh6	;	vadd.f	bml8, bml8, bml5, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml6, bml6, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml3, bml7, bml3, r8
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm4, x5, s0	;	vadd.f	bml7, bml5, bml2, r8
	vldb	wh9, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml4	;	nopx	;	vmov	wl5, wl3	;	nopv
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm6, x6, s0	;	vadd	cm3, cm4, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml8	;	nopx	;	vmov	wl7, wl4	;	vmac.f	bml6, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml6	;	nopxm	;	vadd	cm2, cm6, cm1, r1
	vldb	wl8, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl6, bml3	;	nopxm	;	vmsc.f	bml4, bml8, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml7	;	nopxm	;	vsub.f	bml8, bml3, bml0, r8
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml7, bml2, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x8, x9, x9, r3	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vshuffle	x5, x9, x9, r7	;	nopv
	vldb	wl8, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x8, s0	;	vadd.f	bml5, bml8, bml7, r8
	vldb	wl6, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml4	;	nopx	;	vups.s32.d16	cm7, x5, s0	;	vmsc.f	bml3, bml6, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x8, x8, r6	;	vadd	cm2, cm2, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wl5, wl9	;	vmac.f	bml7, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wh5, wl9	;	vadd	cm8, cm7, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl10, wh9	;	vsub.f	bml3, bml2, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vmov	wh10, wh9	;	vmac.f	bml8, bmh1, x7, x5, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh11, bml3	;	nopx	;	vmov	wl11, wl4	;	vsub.f	bml2, bml8, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x8, x6, r6	;	vmsc.f	bml5, bml5, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml7	;	nopx	;	vconv.fp32.bf16	bml4, wl5	;	vmac.f	bml2, bmh1, x11, x10, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml6, wh5	;	vadd.f	bml3, bml3, bml2, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml7, bml7, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml6, bml8, bml4, r8
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x5, s0	;	vadd.f	bml4, bml2, bml6, r8
	vldb	wh9, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl3	;	nopv
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm2, x6, s0	;	vadd	cm7, cm2, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml3	;	nopx	;	vmov	wl7, wl4	;	vmac.f	bml4, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml7	;	nopxm	;	vadd	cm6, cm2, cm1, r1
	vldb	wl8, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl6, bml6	;	nopxm	;	vmsc.f	bml7, bml3, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml4	;	nopxm	;	vsub.f	bml6, bml7, bml0, r8
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml5, bml6, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x8, x9, x9, r3	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml4	;	nopx	;	vshuffle	x5, x9, x9, r7	;	nopv
	vldb	wl9, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm7, x8, s0	;	vadd.f	bml5, bml6, bml5, r8
	vldb	wl8, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml7	;	nopx	;	vups.s32.d16	cm4, x5, s0	;	vmsc.f	bml8, bml4, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x8, x8, r6	;	vadd	cm3, cm7, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wl6, wl10	;	vmac.f	bml6, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wh6, wl10	;	vadd	cm7, cm4, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl5, wh10	;	vsub.f	bml8, bml3, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vmov	wh5, wh10	;	vmac.f	bml7, bmh1, x7, x6, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh11, bml8	;	nopx	;	vmov	wl11, wl4	;	vsub.f	bml5, bml7, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x9, x8, r6	;	vmsc.f	bml4, bml5, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vconv.fp32.bf16	bml3, wl6	;	vmac.f	bml5, bmh1, x11, x5, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml2, wh6	;	vadd.f	bml8, bml8, bml5, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml6, bml6, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml3, bml7, bml3, r8
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm4, x5, s0	;	vadd.f	bml7, bml5, bml2, r8
	vldb	wh9, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml4	;	nopx	;	vmov	wl5, wl3	;	nopv
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm6, x6, s0	;	vadd	cm3, cm4, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml8	;	nopx	;	vmov	wl7, wl4	;	vmac.f	bml6, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml6	;	nopxm	;	vadd	cm2, cm6, cm1, r1
	vldb	wl8, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl6, bml3	;	nopxm	;	vmsc.f	bml4, bml8, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml7	;	nopxm	;	vsub.f	bml8, bml3, bml0, r8
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml7, bml2, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x8, x9, x9, r3	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vshuffle	x5, x9, x9, r7	;	nopv
	vldb	wl8, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x8, s0	;	vadd.f	bml5, bml8, bml7, r8
	vldb	wl6, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml4	;	nopx	;	vups.s32.d16	cm7, x5, s0	;	vmsc.f	bml3, bml6, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x8, x8, r6	;	vadd	cm2, cm2, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wl5, wl9	;	vmac.f	bml7, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wh5, wl9	;	vadd	cm8, cm7, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl10, wh9	;	vsub.f	bml3, bml2, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vmov	wh10, wh9	;	vmac.f	bml8, bmh1, x7, x5, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh11, bml3	;	nopx	;	vmov	wl11, wl4	;	vsub.f	bml2, bml8, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x8, x6, r6	;	vmsc.f	bml5, bml5, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml7	;	nopx	;	vconv.fp32.bf16	bml4, wl5	;	vmac.f	bml2, bmh1, x11, x10, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml6, wh5	;	vadd.f	bml3, bml3, bml2, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml7, bml7, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml6, bml8, bml4, r8
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x5, s0	;	vadd.f	bml4, bml2, bml6, r8
	vldb	wh9, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl3	;	nopv
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm2, x6, s0	;	vadd	cm7, cm2, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml3	;	nopx	;	vmov	wl7, wl4	;	vmac.f	bml4, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml7	;	nopxm	;	vadd	cm6, cm2, cm1, r1
	vldb	wl8, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl6, bml6	;	nopxm	;	vmsc.f	bml7, bml3, x3, x0, r9
.Lk2dq_x1_end:
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml4	;	nopxm	;	vsub.f	bml6, bml7, bml0, r8
	vst	wl6, [p4], #32	;	vmov	wl6, wl3	;	vsub.f	bml5, bml6, bml1, r8
	vst	wl5, [p4], #32	;	vshuffle	x8, x9, x9, r3
	vconv.bf16.fp32	wl4, bml4	;	vshuffle	x5, x9, x9, r7
	vldb	wl9, [p5], #32	;	vups.s32.s16	cm7, x8, s0	;	vadd.f	bml5, bml6, bml5, r8
	vldb	wl8, [p6], #32	;	vconv.bf16.fp32	wh6, bml7	;	vups.s32.d16	cm4, x5, s0	;	vmsc.f	bml8, bml4, x4, x0, r9
	vshuffle	x10, x8, x8, r6	;	vadd	cm3, cm7, cm0, r1
	vldb	wl7, [p0], #32	;	vmov	wl6, wl10	;	vmac.f	bml6, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	vmov	wh6, wl10	;	vadd	cm7, cm4, cm1, r1
	vmov	wl5, wh10	;	vsub.f	bml8, bml3, bml0, r8
	vconv.bf16.fp32	wl3, bml5	;	vmov	wh5, wh10	;	vmac.f	bml7, bmh1, x7, x6, r9
	vconv.bf16.fp32	wh11, bml8	;	vmov	wl11, wl4	;	vsub.f	bml5, bml7, bml1, r8
	vshuffle	x6, x9, x8, r6	;	vmsc.f	bml4, bml5, x3, x0, r9
	vconv.bf16.fp32	wl4, bml6	;	vconv.fp32.bf16	bml3, wl6	;	vmac.f	bml5, bmh1, x11, x5, r9
	vconv.fp32.bf16	bml2, wh6	;	vadd.f	bml8, bml8, bml5, r8
	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml6, bml6, x4, x0, r9
	vshuffle	x6, x7, x7, r7	;	vadd.f	bml3, bml7, bml3, r8
	vldb	wl9, [p0], #32	;	vups.s32.s16	cm4, x5, s0	;	vadd.f	bml7, bml5, bml2, r8
	vldb	wh9, [p0], #32	;	vconv.bf16.fp32	wh5, bml4	;	vmov	wl5, wl3
	vups.s32.d16	cm6, x6, s0	;	vadd	cm3, cm4, cm0, r1
	vconv.bf16.fp32	wl3, bml8	;	vmov	wl7, wl4	;	vmac.f	bml6, bmh0, x5, x1, r9
	vconv.bf16.fp32	wh7, bml6	;	vadd	cm2, cm6, cm1, r1
	vldb	wl8, [p1], #32	;	vconv.bf16.fp32	wl6, bml3	;	vmsc.f	bml4, bml8, x3, x0, r9
	vconv.bf16.fp32	wl5, bml7	;	vsub.f	bml8, bml3, bml0, r8
	vst	wl6, [p4], #32	;	vmov	wl6, wl3	;	vsub.f	bml7, bml2, bml1, r8
	vst	wl5, [p4], #32	;	vshuffle	x8, x9, x9, r3
	vconv.bf16.fp32	wl4, bml6	;	vshuffle	x5, x9, x9, r7
	vldb	wl8, [p5], #32	;	vups.s32.s16	cm2, x8, s0	;	vadd.f	bml5, bml8, bml7, r8
	vldb	wl6, [p6], #32	;	vconv.bf16.fp32	wh6, bml4	;	vups.s32.d16	cm7, x5, s0	;	vmsc.f	bml3, bml6, x4, x0, r9
	vshuffle	x9, x8, x8, r6	;	vadd	cm2, cm2, cm0, r1
	vldb	wl7, [p0], #32	;	vmov	wl5, wl9	;	vmac.f	bml7, bmh0, x6, x1, r9
	vldb	wh7, [p0], #160	;	vmov	wh5, wl9	;	vadd	cm8, cm7, cm1, r1
	vmov	wl10, wh9	;	vsub.f	bml3, bml2, bml0, r8
	vconv.bf16.fp32	wl3, bml5	;	vmov	wh10, wh9	;	vmac.f	bml8, bmh1, x7, x5, r9
	vconv.bf16.fp32	wh11, bml3	;	vmov	wl11, wl4	;	vsub.f	bml2, bml8, bml1, r8
	vshuffle	x5, x8, x6, r6	;	vmsc.f	bml5, bml5, x3, x0, r9
	vconv.bf16.fp32	wl4, bml7	;	vconv.fp32.bf16	bml4, wl5	;	vmac.f	bml2, bmh1, x11, x10, r9
	vconv.fp32.bf16	bml6, wh5	;	vadd.f	bml3, bml3, bml2, r8
	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml7, bml7, x4, x0, r9
	vshuffle	x6, x7, x7, r7	;	vadd.f	bml6, bml8, bml4, r8
	vups.s32.s16	cm2, x5, s0	;	vadd.f	bml4, bml2, bml6, r8
	vconv.bf16.fp32	wh5, bml5	;	vmov	wl5, wl3
	vups.s32.d16	cm2, x6, s0	;	vadd	cm7, cm2, cm0, r1
	vconv.bf16.fp32	wl3, bml3	;	vmov	wl7, wl4	;	vmac.f	bml4, bmh0, x5, x1, r9
	vconv.bf16.fp32	wh7, bml7	;	vadd	cm6, cm2, cm1, r1
	vldb	wl8, [p1], #32	;	vconv.bf16.fp32	wl6, bml6	;	vmsc.f	bml7, bml3, x3, x0, r9
	vconv.bf16.fp32	wl5, bml4	;	vsub.f	bml6, bml7, bml0, r8
	vst	wl6, [p4], #32	;	vmov	wl6, wl3	;	vsub.f	bml5, bml6, bml1, r8
	vst	wl5, [p4], #32
	vconv.bf16.fp32	wl4, bml4
	vldb	wl9, [p5], #32	;	vadd.f	bml5, bml6, bml5, r8
	vldb	wl8, [p6], #32	;	vconv.bf16.fp32	wh6, bml7	;	vmsc.f	bml8, bml4, x4, x0, r9
	vshuffle	x10, x8, x8, r6
	vmov	wl6, wl10	;	vmac.f	bml6, bmh0, x6, x1, r9
	vmov	wh6, wl10
	vmov	wl5, wh10
	vconv.bf16.fp32	wl3, bml5	;	vmov	wh5, wh10	;	vmac.f	bml7, bmh1, x7, x6, r9
	vconv.bf16.fp32	wh11, bml8	;	vmov	wl11, wl4
	vshuffle	x6, x9, x8, r6	;	vmsc.f	bml4, bml5, x3, x0, r9
	vconv.bf16.fp32	wl4, bml6	;	vconv.fp32.bf16	bml3, wl6	;	vmac.f	bml5, bmh1, x11, x5, r9
	vconv.fp32.bf16	bml2, wh6
	vmsc.f	bml6, bml6, x4, x0, r9
	vadd.f	bml3, bml7, bml3, r8
	vadd.f	bml7, bml5, bml2, r8
	vconv.bf16.fp32	wh5, bml4	;	vmov	wl5, wl3
	nop
	vmov	wl7, wl4	;	vmac.f	bml6, bmh0, x5, x1, r9
	vconv.bf16.fp32	wh7, bml6
	vldb	wl8, [p1], #-224	;	vconv.bf16.fp32	wl6, bml3
	vconv.bf16.fp32	wl5, bml7
	vst	wl6, [p4], #32
	vst	wl5, [p4], #32
	vconv.bf16.fp32	wl4, bml6
	vldb	wl8, [p5], m2
	vldb	wl6, [p6], m2	;	vmsc.f	bml3, bml6, x4, x0, r9
	vshuffle	x9, x8, x8, r6
	vmov	wl5, wl9
	vmov	wh5, wl9
	vmov	wl10, wh9
	vmov	wh10, wh9	;	vmac.f	bml8, bmh1, x7, x5, r9
	vconv.bf16.fp32	wh11, bml3	;	vmov	wl11, wl4
	vshuffle	x5, x8, x6, r6
	vconv.fp32.bf16	bml4, wl5	;	vmac.f	bml2, bmh1, x11, x10, r9
	vconv.fp32.bf16	bml6, wh5
	nop
	vadd.f	bml6, bml8, bml4, r8
	vadd.f	bml4, bml2, bml6, r8
	nop
	nop
	nop
	nop
	vconv.bf16.fp32	wl6, bml6
	vconv.bf16.fp32	wl5, bml4
	vst	wl6, [p4], #32
	vst	wl5, [p4], #32
	nop
	nop
	nop
	nop
	nop
	nop
	mov	p6, r15
	ret lr
	nop
	nop
	nop
	nop
	nop
.Lfunc_end_k2dq_x1:
	.size	k2dq_x1, .Lfunc_end_k2dq_x1-k2dq_x1
