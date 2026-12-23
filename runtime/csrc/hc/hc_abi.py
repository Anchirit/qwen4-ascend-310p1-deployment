"""Use host-side argument packing in both CAModel and torch_npu."""
import ctypes as C


def launch_host(acl, function, stream, addresses):
    args=(C.c_void_p*len(addresses))(*addresses)
    return acl.aclrtLaunchKernelWithHostArgs(
        function, 8, stream, None, args, C.c_size_t(C.sizeof(args)), None, C.c_size_t(0))
