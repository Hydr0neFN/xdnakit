	.section	.text.k2dq_u2,"ax",@progbits
	.globl	k2dq_u2_x0
	.p2align	4
	.type	k2dq_u2_x0,@function
k2dq_u2_x0:
	j	#.Lk2dq_u2_go
	mova	r2, #0
	st	r16, [sp, #0]
	st	p6, [sp, #4]
	st	r0, [sp, #8]
	mova	r1, #0
	.globl	k2dq_u2_x1
	.p2align	4
	.type	k2dq_u2_x1,@function
k2dq_u2_x1:
	mova	r2, #1
	st	r16, [sp, #0]
	st	p6, [sp, #4]
	st	r0, [sp, #8]
	mova	r1, #0
.Lk2dq_u2_go:
	st	r1, [sp, #12]
	paddb	[sp], #32
	mov	r16, sp	;	mova	r14, #1
	paddb	[sp], #256	;	mova	r15, #3
	mov	r12, p4	;	mova	r3, #3
	mov	s0, r1	;	mova	r7, #2
	mov	dj0, r1	;	mova	r6, #14
	mova	r8, #28
	mova	r9, #60
	mova	r4, #16
	mova	r5, #48
	movxm	r11, #21249
	vbcst.16	x0, r11
	movxm	r11, #19201
	vbcst.16	x2, r11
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
	vmov	wh5, wl2
	movxm	m0, #512	;	st	p0, [sp, #-272]
	st	p1, [sp, #-268]
	jz	r2, #.Lk2dq_u2_init0
	movxm	m1, #4096
	mov	p6, p5
	paddb	[p6], m1
	movxm	ls, #.Lk2dq_u2_x0_loop
	movxm	le, #.Lk2dq_u2_x0_end
	st	p5, [sp, #-264]
	st	p6, [sp, #-260]
	movxm	ls, #.Lk2dq_u2_x1_loop
	movxm	le, #.Lk2dq_u2_x1_end
.Lk2dq_u2_init0:
.Lk2dq_u2_blk:
	lda	p0, [sp, #-272]
	lda	p1, [sp, #-268]
	vldb.128	wl2, [p2, dj0]
	paddb	[p2], #16
	vlda	amhl1, [p3, #0]
	vlda	amhh1, [p3], #32
	mov	p4, r16
	mova	r10, #0
	mova	r11, #6
	add.nc	lc, r11, #0
	movxm	m1, #-192
	paddb	[p0], m1
	movxm	m1, #-96
	paddb	[p1], m1
	vshift	x1, x0, x2, r4
	vshift	x1, x1, x2, r5
	nop
	vmov	wh1, wl1
	jnz	r2, #.Lk2dq_u2_pre1
	nop
	nop
	nop
	nop
	nop
	.p2align	4
.Lk2dq_u2_x0_loop:
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml2	;	add	r10, r10, r14	;	vmov	wl7, wl3	;	vadd.f	bml5, bml8, bml7, r8
	vldb	wl7, [p1], #32	;	nopa	;	nops	;	eq	r27, r10, r15	;	mov	r11, p4	;	vadd	cm3, cm4, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wh6, bml3	;	sel.nez	r11, r12, r11, r27	;	vmov	wl6, wl5	;	vmac.f	bml2, bmh1, x7, x6, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl7, bml5	;	nopx	;	mov	p4, r11	;	vsub.f	bml3, bml2, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml6	;	nopx	;	vshuffle	x8, x9, x9, r3	;	vsub.f	bml7, bml3, bml1, r8
	nopb	;	nopa	;	vst	wl7, [p4], #32	;	nopx	;	vshuffle	x6, x9, x9, r7	;	vmac.f	bml2, bmh0, x6, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml5	;	nopx	;	vups.s32.s16	cm8, x8, s0	;	vmsc.f	bml4, bml6, x5, x0, r9
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm6, x6, s0	;	vadd.f	bml3, bml3, bml7, r8
	vldb	wh7, [p0], #160	;	nopa	;	vconv.bf16.fp32	wl6, bml2	;	nopx	;	vshuffle	x10, x7, x7, r6	;	vmsc.f	bml5, bml5, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wh8, wl10	;	vadd	cm4, cm6, cm1, r1
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl8, wl10	;	vadd	cm6, cm8, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vmov	wh6, wh10	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh9, bml4	;	nopx	;	vmov	wl9, wl5	;	vsub.f	bml7, bml4, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml3	;	nopx	;	vmov	wl6, wh10	;	vmsc.f	bml2, bml2, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh8, bml5	;	nopx	;	vmov	wl8, wl4	;	vmac.f	bml5, bmh1, x9, x8, r9
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vshuffle	x9, x7, x7, r3	;	vmsc.f	bml3, bml3, x5, x0, r9
	vldb	wh9, [p0], #32	;	nopa	;	nops	;	nopx	;	vshuffle	x11, x7, x7, r7	;	vsub.f	bml8, bml6, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x9, s0	;	vmac.f	bml6, bmh0, x8, x1, r9
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm4, x11, s0	;	vadd	cm2, cm2, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml2	;	nopx	;	vmov	wl7, wl3	;	vadd.f	bml4, bml8, bml7, r8
	vldb	wl7, [p1], #32	;	nopa	;	nops	;	nopxm	;	vadd	cm3, cm4, cm1, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wh6, bml3	;	nopx	;	vmov	wl6, wl5	;	vmac.f	bml2, bmh1, x7, x6, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl7, bml5	;	nopxm	;	vsub.f	bml3, bml2, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml6	;	nopx	;	vshuffle	x8, x9, x9, r3	;	vsub.f	bml8, bml3, bml1, r8
	nopb	;	nopa	;	vst	wl7, [p4], #32	;	nopx	;	vshuffle	x6, x9, x9, r7	;	vmac.f	bml7, bmh0, x6, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml4	;	nopx	;	vups.s32.s16	cm6, x8, s0	;	vmsc.f	bml2, bml6, x5, x0, r9
	vldb	wl8, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x6, s0	;	vadd.f	bml5, bml3, bml8, r8
	vldb	wh8, [p0], #160	;	nopa	;	vconv.bf16.fp32	wl6, bml2	;	nopx	;	vshuffle	x10, x7, x7, r6	;	vmsc.f	bml3, bml4, x4, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wh7, wl10	;	vadd	cm2, cm3, cm1, r1
	nopb	;	nopa	;	vst	wl6, [p4], #32	;	nopx	;	vmov	wl7, wl10	;	vadd	cm4, cm6, cm0, r1
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml7	;	nopx	;	vmov	wh6, wh10	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wh9, bml2	;	nopx	;	vmov	wl9, wl5	;	vsub.f	bml7, bml2, bml1, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml5	;	nopx	;	vmov	wl6, wh10	;	vmsc.f	bml2, bml7, x3, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh9, bml3	;	nopx	;	vmov	wl9, wl4	;	vmac.f	bml5, bmh1, x9, x7, r9
	vldb	wl9, [p0], #32	;	nopa	;	nops	;	nopx	;	vshuffle	x7, x8, x8, r3	;	vmsc.f	bml3, bml5, x5, x0, r9
	vldb	wh9, [p0], #32	;	nopa	;	nops	;	nopx	;	vshuffle	x10, x8, x8, r7	;	vsub.f	bml8, bml4, bml0, r8
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm2, x7, s0	;	vmac.f	bml6, bmh0, x9, x1, r9
.Lk2dq_u2_x0_end:
	nopb	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm4, x10, s0	;	vadd	cm2, cm2, cm0, r1
	j	#.Lk2dq_u2_tail
	lda	r11, [sp, #-276]
	lda	r10, [sp, #-280]
	lda	p0, [sp, #-272]
	movxm	r27, #512
	add	r12, r12, r27
.Lk2dq_u2_pre1:
	lda	p5, [sp, #-264]
	lda	p6, [sp, #-260]
	nop
	nop
	nop
	nop
	nop
	nop
	movxm	m1, #-96
	paddb	[p5], m1
	paddb	[p6], m1
	.p2align	4
.Lk2dq_u2_x1_loop:
	nopb	;	nopa	;	nops	;	add	r10, r10, r14	;	mov	r11, p4	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml2	;	eq	r27, r10, r15	;	vups.s32.d16	cm7, x6, s0	;	vmac.f	bml4, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml3	;	sel.nez	r11, r12, r11, r27	;	vmov	wl7, wl3	;	vadd	cm5, cm7, cm1, r1
	vldb	wl5, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl11, bml8	;	nopx	;	mov	p4, r11	;	vmsc.f	bml2, bml2, x4, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml5	;	nopxm	;	vsub.f	bml5, bml6, bml0, r8
	nopb	;	nopa	;	vst	wl11, [p4], #32	;	nopx	;	vshuffle	x6, x8, x8, r3	;	vsub.f	bml6, bml5, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x11, x8, x8, r7	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml4	;	nopx	;	vups.s32.s16	cm7, x6, s0	;	nopv
	vldb	wl10, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x11, s0	;	vadd.f	bml2, bml5, bml6, r8
	vldb	wl9, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml2	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml4, bml4, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x8, x5, x5, r6	;	vadd	cm5, cm7, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh6, wl8	;	vmac.f	bml6, bmh0, x11, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wl6, wl8	;	vadd	cm8, cm3, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wh5, wh8	;	vsub.f	bml3, bml5, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml2	;	nopx	;	vmov	wl5, wh8	;	vmac.f	bml8, bmh1, x7, x6, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh6, bml4	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml4, bml8, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x8, x10, x9, r6	;	vmsc.f	bml5, bml2, x4, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml6	;	nopx	;	vconv.fp32.bf16	bml7, wl8	;	vmac.f	bml3, bmh1, x6, x5, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml2, wh8	;	vadd.f	bml6, bml3, bml4, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml4, bml6, x3, x0, r9
	vldb	wl8, [p0], #32	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml2, bml8, bml7, r8
	vldb	wh8, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm7, x5, s0	;	vadd.f	bml3, bml3, bml2, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl4	;	vadd	cm5, cm7, cm0, r1
	nopb	;	nopa	;	nops	;	nopxm	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml6	;	nopx	;	vups.s32.d16	cm2, x6, s0	;	vmac.f	bml7, bmh0, x5, x1, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh7, bml4	;	nopx	;	vmov	wl7, wl3	;	vadd	cm2, cm2, cm1, r1
	vldb	wl6, [p1], #32	;	nopa	;	vconv.bf16.fp32	wl10, bml2	;	nopxm	;	vmsc.f	bml4, bml6, x4, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl5, bml3	;	nopxm	;	vsub.f	bml3, bml5, bml0, r8
	nopb	;	nopa	;	vst	wl10, [p4], #32	;	nopx	;	vshuffle	x6, x8, x8, r3	;	vsub.f	bml2, bml2, bml1, r8
	nopb	;	nopa	;	vst	wl5, [p4], #32	;	nopx	;	vshuffle	x11, x8, x8, r7	;	nopv
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml7	;	nopx	;	vups.s32.s16	cm8, x6, s0	;	nopv
	vldb	wl10, [p5], #32	;	nopa	;	nops	;	nopx	;	vups.s32.d16	cm3, x11, s0	;	vadd.f	bml4, bml3, bml2, r8
	vldb	wl9, [p6], #32	;	nopa	;	vconv.bf16.fp32	wh11, bml4	;	nopx	;	vmov	wl11, wl4	;	vmsc.f	bml6, bml7, x3, x0, r9
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x8, x6, x6, r6	;	vadd	cm8, cm8, cm0, r1
	vldb	wl7, [p0], #32	;	nopa	;	nops	;	nopx	;	vmov	wh6, wl8	;	vmac.f	bml2, bmh0, x11, x1, r9
	vldb	wh7, [p0], #160	;	nopa	;	nops	;	nopx	;	vmov	wl6, wl8	;	vadd	cm7, cm3, cm1, r1
	nopb	;	nopa	;	nops	;	nopx	;	vmov	wh5, wh8	;	vsub.f	bml3, bml8, bml0, r8
	nopb	;	nopa	;	vconv.bf16.fp32	wl4, bml4	;	nopx	;	vmov	wl5, wh8	;	vmac.f	bml7, bmh1, x7, x6, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wh6, bml6	;	nopx	;	vmov	wl6, wl3	;	vsub.f	bml8, bml7, bml1, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x8, x10, x9, r6	;	vmsc.f	bml5, bml4, x4, x0, r9
	nopb	;	nopa	;	vconv.bf16.fp32	wl3, bml2	;	nopx	;	vconv.fp32.bf16	bml6, wl8	;	vmac.f	bml8, bmh1, x6, x5, r9
	nopb	;	nopa	;	nops	;	nopx	;	vconv.fp32.bf16	bml4, wh8	;	vadd.f	bml2, bml3, bml8, r8
	nopb	;	nopa	;	nops	;	nopx	;	vshuffle	x5, x7, x7, r3	;	vmsc.f	bml3, bml2, x3, x0, r9
	vldb	wl8, [p0], #32	;	nopa	;	nops	;	nopx	;	vshuffle	x6, x7, x7, r7	;	vadd.f	bml8, bml7, bml6, r8
	vldb	wh8, [p0], #32	;	nopa	;	nops	;	nopx	;	vups.s32.s16	cm4, x5, s0	;	vadd.f	bml5, bml8, bml4, r8
.Lk2dq_u2_x1_end:
	nopb	;	nopa	;	vconv.bf16.fp32	wh5, bml5	;	nopx	;	vmov	wl5, wl4	;	vadd	cm6, cm4, cm0, r1
	lda	r11, [sp, #-276]
	lda	r10, [sp, #-280]
	lda	p0, [sp, #-272]
	movxm	r27, #512
	add	r12, r12, r27
.Lk2dq_u2_tail:
	nop
	nop
	nop
	nop
	add	r11, r11, r14
	st	r11, [sp, #-276]
	and	r27, r11, r14
	movxm	r14, #2048
	add	r10, r10, r14
	movxm	r14, #128
	sel.nez	r10, r14, r10, r27
	mov	m1, r10
	paddb	[p0], m1
	st	p0, [sp, #-272]
	mova	r14, #1
	jz	r2, #.Lk2dq_u2_chk
	nop
	nop
	nop
	nop
	nop
	lda	p5, [sp, #-264]
	lda	p6, [sp, #-260]
	nop
	nop
	nop
	nop
	nop
	nop
	paddb	[p5], m0
	paddb	[p6], m0
	st	p5, [sp, #-264]
	st	p6, [sp, #-260]
.Lk2dq_u2_chk:
	mova	r27, #8
	lt	r27, r11, r27
	jnz	r27, #.Lk2dq_u2_blk
	nop
	nop
	nop
	nop
	nop
	paddb	[sp], #-256
	paddb	[sp], #-32
	lda	r16, [sp, #0]
	lda	p6, [sp, #4]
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
.Lfunc_end_k2dq_u2:
	.size	k2dq_u2_x0, .Lfunc_end_k2dq_u2-k2dq_u2_x0
	.size	k2dq_u2_x1, .Lfunc_end_k2dq_u2-k2dq_u2_x1
