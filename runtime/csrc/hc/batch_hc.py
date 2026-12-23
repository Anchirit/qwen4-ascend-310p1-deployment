"""128-row eager prefill kernels. The graph path still uses two-row P20."""
import torch,torch_npu
import runtime_hc as hc

ROWS=128
NAMES=('gate','square','affine')


def init():
    if 'hc_batch_gate' in hc.handles:
        return
    for suffix in NAMES:
        # Use a distinct host key, preserving all the P20 graph handles.
        hc.load('batch_'+suffix+'.o','hc_'+suffix,key='hc_batch_'+suffix)


def eligible(x,*args):
    return (x.ndim==2 and x.shape[1]==8192 and 128<=x.shape[0]<=4096 and x.shape[0]%ROWS==0
            and x.device.type=='npu' and all(t.device==x.device and t.dtype==torch.float16
            and t.is_contiguous() and t.data_ptr()%32==0 and torch_npu.get_npu_format(t) in (0,2) for t in (x,*args)))


def launch(which,rows,*tensors):
    stream=hc.P(torch.npu.current_stream().npu_stream)
    handle=hc.handles['hc_batch_'+which][1]
    addresses=[t.data_ptr() for t in tensors]
    strides=[0 if t.ndim==1 else t.stride(0)*t.element_size()*ROWS for t in tensors]
    for _ in range(rows//ROWS):
        hc.check(hc.launch_host(hc.acl,handle,stream,addresses),which)
        addresses=[a+s for a,s in zip(addresses,strides)]


def gate(x,g):
    if not eligible(x,g) or g.shape!=x.shape:
        raise ValueError('invalid batch gate')
    n=x.shape[0]
    out=x.new_empty((n,2048))
    from vllm_ascend._310p.models.qwen4_exp import prefill
    if prefill.row_hc(n):
        prefill.launch_row(x, g, None, 0, out, out)
    else:
        launch('gate',n,x,g,out)
    return out


def norm(x,b,g,w):
    n=x.shape[0]
    if (not eligible(x,b,w) or b.shape!=(n,2048) or w.numel()!=8192 or
            g.shape!=(n,4) or g.device!=x.device or g.dtype not in (torch.float16,torch.float32)):
        raise ValueError('invalid batch norm')
    scales=(2.0*torch.sigmoid(g.float()/4)).contiguous()
    y=torch.empty_like(x)
    q=x.new_empty((n,4,2048),dtype=torch.float32)
    from vllm_ascend._310p.models.qwen4_exp import prefill
    fast = prefill.row_hc(n)
    if fast:
        prefill.launch_row(x, b, scales, 1, y, q)
    else:
        launch('square',n,x,b,scales,y,q)
    inverse=(torch.rsqrt(q.mean(-1,keepdim=True)+1e-6)).contiguous()
    out=torch.empty_like(x)
    if fast:
        prefill.launch_row(y, w.view(-1), inverse, 2, out, q)
    else:
        launch('affine',n,y,w.view(-1),inverse,out)
    return y,out
