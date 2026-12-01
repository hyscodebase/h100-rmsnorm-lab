"""Unqualified two-physical-warp composition preserving eight logical groups.

Each physical warp emits four logical partials at shared offsets0/8/16/24.
Arithmetic order follows the qualified four-physical/final-rounding candidate.
Source mapping is not proof of actual dispatch, exactness or performance.
"""
import triton
import triton.language as tl
from grouped_kernel import _updated

@triton.jit
def _sum_squares(z):
    left, right = tl.split(tl.reshape(z, (64, 4, 2)))
    pairs = left * left + right * right
    even, odd = tl.split(tl.reshape(pairs, (64, 2, 2)))
    pair0, pair2 = tl.split(even)
    pair1, pair3 = tl.split(odd)
    return ((pair0 + pair1) + pair2) + pair3


@triton.jit
def _ordered_sum(a,b,c,d,physical_thread):
    return tl.inline_asm_elementwise(
        """{
        .shared .align 16 .b8 warp_sum[32];
        .reg .f32 a,b,c,d,pa,pb,pc,pd,total,w0,w1,w2,w3,w4,w5,w6,w7;
        .reg .u32 lane,thread,warp;
        .reg .u64 base,offset,slot;
        .reg .pred leader,mismatch;
        mov.f32 a,$1;
        mov.f32 b,$2;
        mov.f32 c,$3;
        mov.f32 d,$4;
        shfl.sync.bfly.b32 pa,a,1,31,-1;
        shfl.sync.bfly.b32 pb,b,1,31,-1;
        shfl.sync.bfly.b32 pc,c,1,31,-1;
        shfl.sync.bfly.b32 pd,d,1,31,-1;
        add.rn.f32 a,a,pa;
        add.rn.f32 b,b,pb;
        add.rn.f32 c,c,pc;
        add.rn.f32 d,d,pd;
        shfl.sync.bfly.b32 pa,a,2,31,-1;
        shfl.sync.bfly.b32 pb,b,2,31,-1;
        shfl.sync.bfly.b32 pc,c,2,31,-1;
        shfl.sync.bfly.b32 pd,d,2,31,-1;
        add.rn.f32 a,a,pa;
        add.rn.f32 b,b,pb;
        add.rn.f32 c,c,pc;
        add.rn.f32 d,d,pd;
        shfl.sync.bfly.b32 pa,a,4,31,-1;
        shfl.sync.bfly.b32 pb,b,4,31,-1;
        shfl.sync.bfly.b32 pc,c,4,31,-1;
        shfl.sync.bfly.b32 pd,d,4,31,-1;
        add.rn.f32 a,a,pa;
        add.rn.f32 b,b,pb;
        add.rn.f32 c,c,pc;
        add.rn.f32 d,d,pd;
        shfl.sync.bfly.b32 pa,a,8,31,-1;
        shfl.sync.bfly.b32 pb,b,8,31,-1;
        shfl.sync.bfly.b32 pc,c,8,31,-1;
        shfl.sync.bfly.b32 pd,d,8,31,-1;
        add.rn.f32 a,a,pa;
        add.rn.f32 b,b,pb;
        add.rn.f32 c,c,pc;
        add.rn.f32 d,d,pd;
        shfl.sync.bfly.b32 pa,a,16,31,-1;
        shfl.sync.bfly.b32 pb,b,16,31,-1;
        shfl.sync.bfly.b32 pc,c,16,31,-1;
        shfl.sync.bfly.b32 pd,d,16,31,-1;
        add.rn.f32 a,a,pa;
        add.rn.f32 b,b,pb;
        add.rn.f32 c,c,pc;
        add.rn.f32 d,d,pd;
        mov.u32 lane,%laneid;
        mov.u32 thread,%tid.x;
        shr.u32 warp,thread,5;
        mov.u64 base,warp_sum;
        mul.wide.u32 offset,warp,4;
        add.u64 slot,base,offset;
        setp.eq.u32 leader,lane,0;
        @leader st.shared.f32 [slot+0],a;
        @leader st.shared.f32 [slot+8],b;
        @leader st.shared.f32 [slot+16],c;
        @leader st.shared.f32 [slot+24],d;
        bar.sync 0;
        ld.shared.v4.f32 {w0,w1,w2,w3},[base];
        ld.shared.v4.f32 {w4,w5,w6,w7},[base+16];
        add.rn.f32 total,w0,w1;
        add.rn.f32 total,total,w2;
        add.rn.f32 total,total,w3;
        add.rn.f32 total,total,w4;
        add.rn.f32 total,total,w5;
        add.rn.f32 total,total,w6;
        add.rn.f32 total,total,w7;
        setp.ne.u32 mismatch,thread,$5;
        @mismatch mov.b32 total,0x7fc00000;
        mov.f32 $0,total;
        }""",
        constraints="=f,f,f,f,f,r",args=[a,b,c,d,physical_thread],
        dtype=tl.float32,is_pure=False,pack=1)

@triton.jit
def _late_normalize(X, W, addresses, columns, z, scale):
    weight = tl.load(W + columns).to(tl.float32)
    result = z * scale
    result = result * weight
    tl.store(X + addresses, result.to(tl.bfloat16, fp_downcast_rounding="rtne"))


@triton.jit
def two_physical_late_round(X,R,W):
    row_offset=tl.program_id(0)*4096
    physical_thread=tl.arange(0,64)
    columns=physical_thread[:,None]*8+tl.arange(0,8)[None,:]
    a0=_updated(X,R,row_offset+0+columns)
    a1=_updated(X,R,row_offset+2048+columns)
    a=_sum_squares(a0)+_sum_squares(a1)
    b0=_updated(X,R,row_offset+512+columns)
    b1=_updated(X,R,row_offset+2560+columns)
    b=_sum_squares(b0)+_sum_squares(b1)
    c0=_updated(X,R,row_offset+1024+columns)
    c1=_updated(X,R,row_offset+3072+columns)
    c=_sum_squares(c0)+_sum_squares(c1)
    d0=_updated(X,R,row_offset+1536+columns)
    d1=_updated(X,R,row_offset+3584+columns)
    d=_sum_squares(d0)+_sum_squares(d1)
    variance=_ordered_sum(a,b,c,d,physical_thread)
    scale=tl.rsqrt(variance/4096.0+1e-6)[:,None]
    _late_normalize(X,W,row_offset+0+columns,0+columns,a0,scale)
    _late_normalize(X,W,row_offset+2048+columns,2048+columns,a1,scale)
    _late_normalize(X,W,row_offset+512+columns,512+columns,b0,scale)
    _late_normalize(X,W,row_offset+2560+columns,2560+columns,b1,scale)
    _late_normalize(X,W,row_offset+1024+columns,1024+columns,c0,scale)
    _late_normalize(X,W,row_offset+3072+columns,3072+columns,c1,scale)
    _late_normalize(X,W,row_offset+1536+columns,1536+columns,d0,scale)
    _late_normalize(X,W,row_offset+3584+columns,3584+columns,d1,scale)

def fused_two_physical_late_round(x,residual,weight):
    return two_physical_late_round[(x.shape[0],)](x,residual,weight,num_warps=2,enable_fp_fusion=False)
