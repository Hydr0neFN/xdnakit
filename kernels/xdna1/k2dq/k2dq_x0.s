	.section	.text.k2dq_x0,"ax",@progbits
	.globl	k2dq_x0
	.p2align	4
	.type	k2dq_x0,@function
k2dq_x0:
	movxm	ls, #.Lk2dq_x0_loop
	movxm	le, #.Lk2dq_x0_end
	mova	r11, #7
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
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	vldb	wl10, [p0], #32
	vldb	wh10, [p0], #32
	nop
	nop
	nop
	nop
	nop
	nop
	vshuffle	x5, x10, x10, r3
	vshuffle	x9, x10, x10, r7
	nop
	vups.s32.d16	cm8, x9, s0
	vups.s32.s16	cm6, x5, s0
	nop
	nop
	vldb	wl9, [p0], #32	;	vadd	cm4, cm6, cm0, r1
	vldb	wh9, [p0], #160
	nop
	vsub.f	bml7, bml4, bml0, r8
	vadd	cm5, cm8, cm1, r1
	vldb	wl7, [p0], #32
	vldb	wh7, [p0], #32
	nop
	vshuffle	x5, x9, x9, r7	;	vsub.f	bml6, bml5, bml1, r8
	vshuffle	x10, x9, x9, r3
	vups.s32.d16	cm3, x5, s0
	vadd.f	bml6, bml7, bml6, r8
	vups.s32.s16	cm4, x10, s0	;	vadd	cm3, cm3, cm1, r1
	vshuffle	x8, x7, x7, r3
	vshuffle	x6, x7, x7, r7	;	vadd	cm4, cm4, cm0, r1
	nop
	vups.s32.d16	cm7, x6, s0	;	vsub.f	bml3, bml3, bml1, r8
	vconv.bf16.fp32	wl4, bml6	;	vups.s32.s16	cm8, x8, s0
	vsub.f	bml4, bml4, bml0, r8
	vmsc.f	bml5, bml6, x4, x0, r9
	vldb	wl10, [p0], #32	;	vadd	cm4, cm8, cm0, r1
	vldb	wh10, [p0], #160	;	vadd.f	bml3, bml4, bml3, r8
	nop
	vsub.f	bml7, bml4, bml0, r8
	vadd	cm5, cm7, cm1, r1
	vldb	wl10, [p0], #32	;	vconv.bf16.fp32	wh6, bml5	;	vmov	wl6, wl4
	vldb	wh10, [p0], #32
	vconv.bf16.fp32	wl4, bml3	;	vmac.f	bml6, bmh0, x6, x1, r9
	vshuffle	x7, x10, x10, r7	;	vsub.f	bml5, bml5, bml1, r8
	vshuffle	x9, x10, x10, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	vups.s32.d16	cm3, x7, s0
	vadd.f	bml7, bml7, bml5, r8
	vups.s32.s16	cm4, x9, s0	;	vadd	cm3, cm3, cm1, r1
	vconv.bf16.fp32	wl3, bml6	;	vshuffle	x5, x10, x10, r3
	vshuffle	x9, x10, x10, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	vconv.bf16.fp32	wh11, bml2	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml6, x3, x0, r9
	vups.s32.d16	cm8, x9, s0	;	vsub.f	bml3, bml3, bml1, r8
	vconv.bf16.fp32	wl4, bml7	;	vups.s32.s16	cm6, x5, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	vsub.f	bml4, bml4, bml0, r8
	vmsc.f	bml5, bml7, x4, x0, r9
	vldb	wl9, [p0], #32	;	vadd	cm4, cm6, cm0, r1
	vldb	wh9, [p0], #160	;	vconv.bf16.fp32	wh11, bml5	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	vshuffle	x10, x5, x5, r6
	vconv.bf16.fp32	wl3, bml2	;	vmov	wh7, wl10	;	vsub.f	bml7, bml4, bml0, r8
	vmov	wl7, wl10	;	vadd	cm5, cm8, cm1, r1
	vldb	wl7, [p0], #32	;	vconv.bf16.fp32	wh5, bml5	;	vmov	wl5, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh7, [p0], #32	;	vmov	wh11, wh10	;	vmac.f	bml4, bmh1, x11, x7, r9
	vconv.bf16.fp32	wl4, bml3	;	vmov	wl11, wh10	;	vmac.f	bml5, bmh0, x5, x1, r9
	vshuffle	x5, x9, x9, r7	;	vsub.f	bml6, bml5, bml1, r8
	vshuffle	x10, x9, x9, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	vups.s32.d16	cm3, x5, s0
	vconv.bf16.fp32	wh8, bml2	;	vmov	wl8, wl3	;	vadd.f	bml6, bml7, bml6, r8
	vconv.bf16.fp32	wl5, bml4	;	vups.s32.s16	cm4, x10, s0	;	vadd	cm3, cm3, cm1, r1
	vconv.bf16.fp32	wl3, bml5	;	vshuffle	x8, x7, x7, r3	;	vmac.f	bml2, bmh1, x8, x11, r9
	vst	wl5, [p4], #32	;	vshuffle	x6, x7, x7, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	vconv.bf16.fp32	wh11, bml2	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml5, x3, x0, r9
	vups.s32.d16	cm7, x6, s0	;	vsub.f	bml3, bml3, bml1, r8
	vconv.bf16.fp32	wl4, bml6	;	vups.s32.s16	cm8, x8, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	vsub.f	bml4, bml4, bml0, r8
	vconv.bf16.fp32	wl9, bml2	;	vmsc.f	bml5, bml6, x4, x0, r9
	vldb	wl10, [p0], #32	;	vadd	cm4, cm8, cm0, r1
	vldb	wh10, [p0], #160	;	vconv.bf16.fp32	wh11, bml5	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	vst	wl9, [p4], #32	;	vshuffle	x9, x5, x5, r6
	vconv.bf16.fp32	wl3, bml2	;	vmov	wh5, wl9	;	vsub.f	bml7, bml4, bml0, r8
	vmov	wl5, wl9	;	vadd	cm5, cm7, cm1, r1
	vldb	wl10, [p0], #32	;	vconv.bf16.fp32	wh6, bml5	;	vmov	wl6, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh10, [p0], #32	;	vmov	wh11, wh9	;	vmac.f	bml4, bmh1, x11, x5, r9
	vconv.bf16.fp32	wl4, bml3	;	vmov	wl11, wh9	;	vmac.f	bml6, bmh0, x6, x1, r9
	vshuffle	x7, x10, x10, r7	;	vsub.f	bml5, bml5, bml1, r8
	vshuffle	x9, x10, x10, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	vups.s32.d16	cm3, x7, s0
	vconv.bf16.fp32	wh5, bml2	;	vmov	wl5, wl3	;	vadd.f	bml7, bml7, bml5, r8
	vconv.bf16.fp32	wl6, bml4	;	vups.s32.s16	cm4, x9, s0	;	vadd	cm3, cm3, cm1, r1
	vconv.bf16.fp32	wl3, bml6	;	vshuffle	x5, x10, x10, r3	;	vmac.f	bml2, bmh1, x5, x11, r9
	vst	wl6, [p4], #32	;	vshuffle	x9, x10, x10, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	vconv.bf16.fp32	wh11, bml2	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml6, x3, x0, r9
	vups.s32.d16	cm8, x9, s0	;	vsub.f	bml3, bml3, bml1, r8
	vconv.bf16.fp32	wl4, bml7	;	vups.s32.s16	cm6, x5, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	vsub.f	bml4, bml4, bml0, r8
	vconv.bf16.fp32	wl10, bml2	;	vmsc.f	bml5, bml7, x4, x0, r9
	vldb	wl9, [p0], #32	;	vadd	cm4, cm6, cm0, r1
	vldb	wh9, [p0], #160	;	vconv.bf16.fp32	wh11, bml5	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	vst	wl10, [p4], #32	;	vshuffle	x10, x5, x5, r6
	vconv.bf16.fp32	wl3, bml2	;	vmov	wh7, wl10	;	vsub.f	bml7, bml4, bml0, r8
	vmov	wl7, wl10	;	vadd	cm5, cm8, cm1, r1
	vldb	wl7, [p0], #32	;	vconv.bf16.fp32	wh5, bml5	;	vmov	wl5, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh7, [p0], #32	;	vmov	wh11, wh10	;	vmac.f	bml4, bmh1, x11, x7, r9
	vconv.bf16.fp32	wl4, bml3	;	vmov	wl11, wh10	;	vmac.f	bml5, bmh0, x5, x1, r9
	vshuffle	x5, x9, x9, r7	;	vsub.f	bml6, bml5, bml1, r8
	vshuffle	x10, x9, x9, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	vups.s32.d16	cm3, x5, s0
	vconv.bf16.fp32	wh8, bml2	;	vmov	wl8, wl3	;	vadd.f	bml6, bml7, bml6, r8
	vconv.bf16.fp32	wl5, bml4	;	vups.s32.s16	cm4, x10, s0	;	vadd	cm3, cm3, cm1, r1
	vconv.bf16.fp32	wl3, bml5	;	vshuffle	x8, x7, x7, r3	;	vmac.f	bml2, bmh1, x8, x11, r9
	vst	wl5, [p4], #32	;	vshuffle	x6, x7, x7, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	vconv.bf16.fp32	wh11, bml2	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml5, x3, x0, r9
	vups.s32.d16	cm7, x6, s0	;	vsub.f	bml3, bml3, bml1, r8
	vconv.bf16.fp32	wl4, bml6	;	vups.s32.s16	cm8, x8, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	vsub.f	bml4, bml4, bml0, r8
	vconv.bf16.fp32	wl9, bml2	;	vmsc.f	bml5, bml6, x4, x0, r9
	vldb	wl10, [p0], #32	;	vadd	cm4, cm8, cm0, r1
	vldb	wh10, [p0], #160	;	vconv.bf16.fp32	wh11, bml5	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	vst	wl9, [p4], #32	;	vshuffle	x9, x5, x5, r6
	vconv.bf16.fp32	wl3, bml2	;	vmov	wh5, wl9	;	vsub.f	bml7, bml4, bml0, r8
	vmov	wl5, wl9	;	vadd	cm5, cm7, cm1, r1
	vldb	wl10, [p0], #32	;	vconv.bf16.fp32	wh6, bml5	;	vmov	wl6, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh10, [p0], #32	;	vmov	wh11, wh9	;	vmac.f	bml4, bmh1, x11, x5, r9
	vconv.bf16.fp32	wl4, bml3	;	vmov	wl11, wh9	;	vmac.f	bml6, bmh0, x6, x1, r9
	vshuffle	x7, x10, x10, r7	;	vsub.f	bml5, bml5, bml1, r8
	vshuffle	x9, x10, x10, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	vups.s32.d16	cm3, x7, s0
	.p2align	4
.Lk2dq_x0_loop:
	nopb	;	nopa	;	vconv.bf16.fp32	wh5, bml2	;	xor	r10, r10, r14	;	vmov	wl5, wl3	;	vadd.f	bml7, bml7, bml5, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl6, bml4	;	nopx	;	vups.s32.s16	cm4, x9, s0	;	vadd	cm3, cm3, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml6	;	nopx	;	vshuffle	x5, x10, x10, r3	;	vmac.f	bml2, bmh1, x5, x11, r9
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vshuffle	x9, x10, x10, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml6, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm8, x9, s0	;	vsub.f	bml3, bml3, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml7	;	nopx	;	vups.s32.s16	cm6, x5, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	mov	r27, r10	;	vsub.f	bml4, bml4, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl10, bml2	;	sel.eqz	r11, r12, r13, r27	;	nopm	;	vmsc.f	bml5, bml7, x4, x0, r9
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	mov	m0, r11	;	vadd	cm4, cm6, cm0, r1
	vldb	wh9, [p0], #160	;	nopa	;	vconv.bf16.fp32	wh11, bml5	;	nopx	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	nopb	;	nopa	;	vst	wl10, [p4], #32	;	nopx	;	vshuffle	x10, x5, x5, r6	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh7, wl10	;	vsub.f	bml7, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl7, wl10	;	vadd	cm5, cm8, cm1, r1
	vldb	wl7, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh11, wh10	;	vmac.f	bml4, bmh1, x11, x7, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml3	;	nopx	;	vmov	wl11, wh10	;	vmac.f	bml5, bmh0, x5, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x9, x9, r7	;	vsub.f	bml6, bml5, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x9, x9, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x5, s0	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh8, bml2	;	nopx	;	vmov	wl8, wl3	;	vadd.f	bml6, bml7, bml6, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml4	;	nopx	;	vups.s32.s16	cm4, x10, s0	;	vadd	cm3, cm3, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vshuffle	x8, x7, x7, r3	;	vmac.f	bml2, bmh1, x8, x11, r9
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml5, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm7, x6, s0	;	vsub.f	bml3, bml3, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vups.s32.s16	cm8, x8, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	nopb	;	nopa	;	nops	;	nopxm	;	vsub.f	bml4, bml4, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl9, bml2	;	nopxm	;	vmsc.f	bml5, bml6, x4, x0, r9
	vldb	wl10, [p0], #32	;	nopa	;	nops	;	nopxm	;	vadd	cm4, cm8, cm0, r1
	vldb	wh10, [p0], #160	;	nopa	;	vconv.bf16.fp32	wh11, bml5	;	nopx	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	paddb	[p0], m0	;	nopa	;	vst	wl9, [p4], #32	;	nopx	;	vshuffle	x9, x5, x5, r6	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh5, wl9	;	vsub.f	bml7, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl5, wl9	;	vadd	cm5, cm7, cm1, r1
	vldb	wl10, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml5	;	nopx	;	vmov	wl6, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh10, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh11, wh9	;	vmac.f	bml4, bmh1, x11, x5, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml3	;	nopx	;	vmov	wl11, wh9	;	vmac.f	bml6, bmh0, x6, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x7, x10, x10, r7	;	vsub.f	bml5, bml5, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x10, x10, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x7, s0	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh5, bml2	;	nopx	;	vmov	wl5, wl3	;	vadd.f	bml7, bml7, bml5, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl6, bml4	;	nopx	;	vups.s32.s16	cm4, x9, s0	;	vadd	cm3, cm3, cm1, r1
	vldb.128	wl2, [p2, dj0]	;	nopa	;	vconv.bf16.fp32	wl3, bml6	;	nopx	;	vshuffle	x5, x10, x10, r3	;	vmac.f	bml2, bmh1, x5, x11, r9
	paddb	[p2], #16	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vshuffle	x9, x10, x10, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml6, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm8, x9, s0	;	vsub.f	bml3, bml3, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml7	;	nopx	;	vups.s32.s16	cm6, x5, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	nopb	;	nopa	;	nops	;	nopxm	;	vsub.f	bml4, bml4, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl10, bml2	;	nopxm	;	vmsc.f	bml5, bml7, x4, x0, r9
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopxm	;	vadd	cm4, cm6, cm0, r1
	vldb	wh9, [p0], #160	;	nopa	;	vconv.bf16.fp32	wh11, bml5	;	nopx	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	nopb	;	nopa	;	vst	wl10, [p4], #32	;	nopx	;	vshuffle	x10, x5, x5, r6	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh7, wl10	;	vsub.f	bml7, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl7, wl10	;	vadd	cm5, cm8, cm1, r1
	vldb	wl7, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh11, wh10	;	vmac.f	bml4, bmh1, x11, x7, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml3	;	nopx	;	vmov	wl11, wh10	;	vmac.f	bml5, bmh0, x5, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x9, x9, r7	;	vsub.f	bml6, bml5, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x9, x9, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x5, s0	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh8, bml2	;	nopx	;	vmov	wl8, wl3	;	vadd.f	bml6, bml7, bml6, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml4	;	nopx	;	vups.s32.s16	cm4, x10, s0	;	vadd	cm3, cm3, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vshuffle	x8, x7, x7, r3	;	vmac.f	bml2, bmh1, x8, x11, r9
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #-224	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml5, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm7, x6, s0	;	vsub.f	bml3, bml3, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vups.s32.s16	cm8, x8, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshift	x1, x0, x2, r4	;	vsub.f	bml4, bml4, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl9, bml2	;	nopx	;	vshift	x1, x1, x2, r5	;	vmsc.f	bml5, bml6, x4, x0, r9
	vldb	wl10, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh1, wl1	;	vadd	cm4, cm8, cm0, r1
	vldb	wh10, [p0], #160	;	nopa	;	vconv.bf16.fp32	wh11, bml5	;	nopx	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	nopb	;	nopa	;	vst	wl9, [p4], #32	;	nopx	;	vshuffle	x9, x5, x5, r6	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh5, wl9	;	vsub.f	bml7, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl5, wl9	;	vadd	cm5, cm7, cm1, r1
	vldb	wl10, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml5	;	nopx	;	vmov	wl6, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh10, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh11, wh9	;	vmac.f	bml4, bmh1, x11, x5, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml3	;	nopx	;	vmov	wl11, wh9	;	vmac.f	bml6, bmh0, x6, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x7, x10, x10, r7	;	vsub.f	bml5, bml5, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x10, x10, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x7, s0	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh5, bml2	;	nopx	;	vmov	wl5, wl3	;	vadd.f	bml7, bml7, bml5, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl6, bml4	;	nopx	;	vups.s32.s16	cm4, x9, s0	;	vadd	cm3, cm3, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml6	;	nopx	;	vshuffle	x5, x10, x10, r3	;	vmac.f	bml2, bmh1, x5, x11, r9
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vshuffle	x9, x10, x10, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml6, x3, x0, r9
	nopb	;	vlda	amhl1, [p3, #0]	;	nops	;	nopx	;	vups.s32.d16	cm8, x9, s0	;	vsub.f	bml3, bml3, bml1, r8
	nopb	;	vlda	amhh1, [p3], #32	;	vconv.bf16.fp32	wl4, bml7	;	nopx	;	vups.s32.s16	cm6, x5, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	nopb	;	nopa	;	nops	;	nopxm	;	vsub.f	bml4, bml4, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl10, bml2	;	nopxm	;	vmsc.f	bml5, bml7, x4, x0, r9
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopxm	;	vadd	cm4, cm6, cm0, r1
	vldb	wh9, [p0], #160	;	nopa	;	vconv.bf16.fp32	wh11, bml5	;	nopx	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	nopb	;	nopa	;	vst	wl10, [p4], #32	;	nopx	;	vshuffle	x10, x5, x5, r6	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh7, wl10	;	vsub.f	bml7, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl7, wl10	;	vadd	cm5, cm8, cm1, r1
	vldb	wl7, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh11, wh10	;	vmac.f	bml4, bmh1, x11, x7, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml3	;	nopx	;	vmov	wl11, wh10	;	vmac.f	bml5, bmh0, x5, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x9, x9, r7	;	vsub.f	bml6, bml5, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x9, x9, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x5, s0	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh8, bml2	;	nopx	;	vmov	wl8, wl3	;	vadd.f	bml6, bml7, bml6, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml4	;	nopx	;	vups.s32.s16	cm4, x10, s0	;	vadd	cm3, cm3, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vshuffle	x8, x7, x7, r3	;	vmac.f	bml2, bmh1, x8, x11, r9
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml5, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm7, x6, s0	;	vsub.f	bml3, bml3, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vups.s32.s16	cm8, x8, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	nopb	;	nopa	;	nops	;	nopxm	;	vsub.f	bml4, bml4, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl9, bml2	;	nopxm	;	vmsc.f	bml5, bml6, x4, x0, r9
	vldb	wl10, [p0], #32	;	nopa	;	nops	;	nopxm	;	vadd	cm4, cm8, cm0, r1
	vldb	wh10, [p0], #160	;	nopa	;	vconv.bf16.fp32	wh11, bml5	;	nopx	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	nopb	;	nopa	;	vst	wl9, [p4], #32	;	nopx	;	vshuffle	x9, x5, x5, r6	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh5, wl9	;	vsub.f	bml7, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl5, wl9	;	vadd	cm5, cm7, cm1, r1
	vldb	wl10, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml5	;	nopx	;	vmov	wl6, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh10, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh11, wh9	;	vmac.f	bml4, bmh1, x11, x5, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml3	;	nopx	;	vmov	wl11, wh9	;	vmac.f	bml6, bmh0, x6, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x7, x10, x10, r7	;	vsub.f	bml5, bml5, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x10, x10, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x7, s0	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh5, bml2	;	nopx	;	vmov	wl5, wl3	;	vadd.f	bml7, bml7, bml5, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl6, bml4	;	nopx	;	vups.s32.s16	cm4, x9, s0	;	vadd	cm3, cm3, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml6	;	nopx	;	vshuffle	x5, x10, x10, r3	;	vmac.f	bml2, bmh1, x5, x11, r9
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vshuffle	x9, x10, x10, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml6, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm8, x9, s0	;	vsub.f	bml3, bml3, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml7	;	nopx	;	vups.s32.s16	cm6, x5, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	nopb	;	nopa	;	nops	;	nopxm	;	vsub.f	bml4, bml4, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl10, bml2	;	nopxm	;	vmsc.f	bml5, bml7, x4, x0, r9
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopxm	;	vadd	cm4, cm6, cm0, r1
	vldb	wh9, [p0], #160	;	nopa	;	vconv.bf16.fp32	wh11, bml5	;	nopx	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	nopb	;	nopa	;	vst	wl10, [p4], #32	;	nopx	;	vshuffle	x10, x5, x5, r6	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh7, wl10	;	vsub.f	bml7, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl7, wl10	;	vadd	cm5, cm8, cm1, r1
	vldb	wl7, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh11, wh10	;	vmac.f	bml4, bmh1, x11, x7, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml3	;	nopx	;	vmov	wl11, wh10	;	vmac.f	bml5, bmh0, x5, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x9, x9, r7	;	vsub.f	bml6, bml5, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x9, x9, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x5, s0	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh8, bml2	;	nopx	;	vmov	wl8, wl3	;	vadd.f	bml6, bml7, bml6, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml4	;	nopx	;	vups.s32.s16	cm4, x10, s0	;	vadd	cm3, cm3, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml5	;	nopx	;	vshuffle	x8, x7, x7, r3	;	vmac.f	bml2, bmh1, x8, x11, r9
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml5, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm7, x6, s0	;	vsub.f	bml3, bml3, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vups.s32.s16	cm8, x8, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	nopb	;	nopa	;	nops	;	nopxm	;	vsub.f	bml4, bml4, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl9, bml2	;	nopxm	;	vmsc.f	bml5, bml6, x4, x0, r9
	vldb	wl10, [p0], #32	;	nopa	;	nops	;	nopxm	;	vadd	cm4, cm8, cm0, r1
	vldb	wh10, [p0], #160	;	nopa	;	vconv.bf16.fp32	wh11, bml5	;	nopx	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	nopb	;	nopa	;	vst	wl9, [p4], #32	;	nopx	;	vshuffle	x9, x5, x5, r6	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh5, wl9	;	vsub.f	bml7, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wl5, wl9	;	vadd	cm5, cm7, cm1, r1
	vldb	wl10, [p0], #32	;	nopa	;	vconv.bf16.fp32	wh6, bml5	;	nopx	;	vmov	wl6, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh10, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh11, wh9	;	vmac.f	bml4, bmh1, x11, x5, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml3	;	nopx	;	vmov	wl11, wh9	;	vmac.f	bml6, bmh0, x6, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x7, x10, x10, r7	;	vsub.f	bml5, bml5, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x10, x10, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
.Lk2dq_x0_end:
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x7, s0	;	nopv
	vconv.bf16.fp32	wh5, bml2	;	vmov	wl5, wl3	;	vadd.f	bml7, bml7, bml5, r8
	vconv.bf16.fp32	wl6, bml4	;	vups.s32.s16	cm4, x9, s0	;	vadd	cm3, cm3, cm1, r1
	vconv.bf16.fp32	wl3, bml6	;	vshuffle	x5, x10, x10, r3	;	vmac.f	bml2, bmh1, x5, x11, r9
	vst	wl6, [p4], #32	;	vshuffle	x9, x10, x10, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	vconv.bf16.fp32	wh11, bml2	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml6, x3, x0, r9
	vups.s32.d16	cm8, x9, s0	;	vsub.f	bml3, bml3, bml1, r8
	vconv.bf16.fp32	wl4, bml7	;	vups.s32.s16	cm6, x5, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	vsub.f	bml4, bml4, bml0, r8
	vconv.bf16.fp32	wl10, bml2	;	vmsc.f	bml5, bml7, x4, x0, r9
	vldb	wl9, [p0], #32	;	vadd	cm4, cm6, cm0, r1
	vldb	wh9, [p0], #160	;	vconv.bf16.fp32	wh11, bml5	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	vst	wl10, [p4], #32	;	vshuffle	x10, x5, x5, r6
	vconv.bf16.fp32	wl3, bml2	;	vmov	wh7, wl10	;	vsub.f	bml7, bml4, bml0, r8
	vmov	wl7, wl10	;	vadd	cm5, cm8, cm1, r1
	vldb	wl7, [p0], #32	;	vconv.bf16.fp32	wh5, bml5	;	vmov	wl5, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vldb	wh7, [p0], #32	;	vmov	wh11, wh10	;	vmac.f	bml4, bmh1, x11, x7, r9
	vconv.bf16.fp32	wl4, bml3	;	vmov	wl11, wh10	;	vmac.f	bml5, bmh0, x5, x1, r9
	vshuffle	x5, x9, x9, r7	;	vsub.f	bml6, bml5, bml1, r8
	vshuffle	x10, x9, x9, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	vups.s32.d16	cm3, x5, s0
	vconv.bf16.fp32	wh8, bml2	;	vmov	wl8, wl3	;	vadd.f	bml6, bml7, bml6, r8
	vconv.bf16.fp32	wl5, bml4	;	vups.s32.s16	cm4, x10, s0	;	vadd	cm3, cm3, cm1, r1
	vconv.bf16.fp32	wl3, bml5	;	vshuffle	x8, x7, x7, r3	;	vmac.f	bml2, bmh1, x8, x11, r9
	vst	wl5, [p4], #32	;	vshuffle	x6, x7, x7, r7	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	vconv.bf16.fp32	wh11, bml2	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml5, x3, x0, r9
	vups.s32.d16	cm7, x6, s0	;	vsub.f	bml3, bml3, bml1, r8
	vconv.bf16.fp32	wl4, bml6	;	vups.s32.s16	cm8, x8, s0	;	vmac.f	bml2, bmh0, x11, x1, r9
	vsub.f	bml4, bml4, bml0, r8
	vconv.bf16.fp32	wl9, bml2	;	vmsc.f	bml5, bml6, x4, x0, r9
	vldb	wl10, [p0], #32	;	vadd	cm4, cm8, cm0, r1
	vldb	wh10, [p0], #160	;	vconv.bf16.fp32	wh11, bml5	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	vst	wl9, [p4], #32	;	vshuffle	x9, x5, x5, r6
	vconv.bf16.fp32	wl3, bml2	;	vmov	wh5, wl9	;	vsub.f	bml7, bml4, bml0, r8
	vmov	wl5, wl9	;	vadd	cm5, cm7, cm1, r1
	vconv.bf16.fp32	wh6, bml5	;	vmov	wl6, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vmov	wh11, wh9	;	vmac.f	bml4, bmh1, x11, x5, r9
	vconv.bf16.fp32	wl4, bml3	;	vmov	wl11, wh9	;	vmac.f	bml6, bmh0, x6, x1, r9
	vshuffle	x7, x10, x10, r7	;	vsub.f	bml5, bml5, bml1, r8
	vshuffle	x9, x10, x10, r3	;	vmsc.f	bml2, bml3, x4, x0, r9
	vups.s32.d16	cm3, x7, s0
	vconv.bf16.fp32	wh5, bml2	;	vmov	wl5, wl3	;	vadd.f	bml7, bml7, bml5, r8
	vconv.bf16.fp32	wl6, bml4	;	vups.s32.s16	cm4, x9, s0	;	vadd	cm3, cm3, cm1, r1
	vconv.bf16.fp32	wl3, bml6	;	vmac.f	bml2, bmh1, x5, x11, r9
	vst	wl6, [p4], #32	;	vadd	cm4, cm4, cm0, r1
	vldb	wl5, [p1], #32	;	vconv.bf16.fp32	wh11, bml2	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml6, x3, x0, r9
	vsub.f	bml3, bml3, bml1, r8
	vconv.bf16.fp32	wl4, bml7	;	vmac.f	bml2, bmh0, x11, x1, r9
	vsub.f	bml4, bml4, bml0, r8
	vconv.bf16.fp32	wl10, bml2	;	vmsc.f	bml5, bml7, x4, x0, r9
	nop
	vconv.bf16.fp32	wh11, bml5	;	vmov	wl11, wl3	;	vadd.f	bml3, bml4, bml3, r8
	vst	wl10, [p4], #32	;	vshuffle	x10, x5, x5, r6
	vconv.bf16.fp32	wl3, bml2	;	vmov	wh7, wl10
	vmov	wl7, wl10
	vconv.bf16.fp32	wh5, bml5	;	vmov	wl5, wl4	;	vmsc.f	bml2, bml2, x3, x0, r9
	vmov	wh11, wh10	;	vmac.f	bml4, bmh1, x11, x7, r9
	vconv.bf16.fp32	wl4, bml3	;	vmov	wl11, wh10	;	vmac.f	bml5, bmh0, x5, x1, r9
	nop
	vmsc.f	bml2, bml3, x4, x0, r9
	nop
	vconv.bf16.fp32	wh8, bml2	;	vmov	wl8, wl3
	vconv.bf16.fp32	wl5, bml4
	vconv.bf16.fp32	wl3, bml5	;	vmac.f	bml2, bmh1, x8, x11, r9
	vst	wl5, [p4], #32
	vldb	wl5, [p1], #-224	;	vconv.bf16.fp32	wh11, bml2	;	vmov	wl11, wl4	;	vmsc.f	bml5, bml5, x3, x0, r9
	nop
	vmac.f	bml2, bmh0, x11, x1, r9
	nop
	vconv.bf16.fp32	wl9, bml2
	nop
	vconv.bf16.fp32	wh11, bml5	;	vmov	wl11, wl3
	vst	wl9, [p4], #32	;	vshuffle	x9, x5, x5, r6
	vconv.bf16.fp32	wl3, bml2	;	vmov	wh5, wl9
	vmov	wl5, wl9
	vmsc.f	bml2, bml2, x3, x0, r9
	vmov	wh11, wh9	;	vmac.f	bml4, bmh1, x11, x5, r9
	vmov	wl11, wh9
	nop
	nop
	nop
	vconv.bf16.fp32	wh5, bml2	;	vmov	wl5, wl3
	vconv.bf16.fp32	wl6, bml4
	vmac.f	bml2, bmh1, x5, x11, r9
	vst	wl6, [p4], #32
	nop
	nop
	nop
	nop
	vconv.bf16.fp32	wl10, bml2
	nop
	nop
	vst	wl10, [p4], #32
	nop
	nop
	nop
	nop
	nop
	nop
	ret lr
	nop
	nop
	nop
	nop
	nop
.Lfunc_end_k2dq_x0:
	.size	k2dq_x0, .Lfunc_end_k2dq_x0-k2dq_x0
