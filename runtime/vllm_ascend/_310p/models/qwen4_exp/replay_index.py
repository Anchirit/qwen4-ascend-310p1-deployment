# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""Specialize only the two QSA index tables in the fixed K=1 target replay."""
from types import SimpleNamespace


class ReplayIndex:
    def __init__(self,group):
        self.group=group
        self.checked=0

    def __getattr__(self,key):
        return getattr(self.group,key)

    def build_metadata(self, *, common_attn_metadata, **kwargs):
        cm=self.group._with_kernel_block_table(common_attn_metadata)
        import torch
        builder=self.group.get_metadata_builder(0)
        pos=cm.positions[:2]
        result=SimpleNamespace(block_table=cm.block_table_tensor,logical_positions=pos,
                               num_actual_tokens=2,query_start_loc=cm.query_start_loc)
        fields=['block_table','logical_positions','query_start_loc']
        # K=1 MTP prefill reuses target metadata. It reads the raw ring
        # mapping for both live rows, and only the table for compressed keys.
        if builder.is_circular_buffer:
            width=builder.kv_cache_spec.block_size
            if width<2:
                return self.group.build_metadata(common_attn_metadata=common_attn_metadata,**kwargs)
            page=result.block_table[0,:1].long()
            slots=page*width+pos.remainder(width)
            result.slot_mapping=torch.where(page>0,slots,-1)
            result.token_to_req=torch.zeros_like(pos,dtype=torch.int32)
            fields.extend(['slot_mapping','token_to_req'])
        if self.checked<2:
            ref=self.group.build_metadata(common_attn_metadata=common_attn_metadata,**kwargs)
            if ref.num_actual_tokens!=2:
                raise ValueError("P26 token count mismatch")
            for field in fields:
                expected=getattr(ref,field)
                if field not in ('block_table','query_start_loc'):
                    expected=expected[:2]
                if not torch.equal(expected.cpu(),getattr(result,field).cpu()):
                    raise ValueError("P26 index replay mismatch: "+field)
            self.checked+=1
            if self.checked==2:
                print("P26_VERIFIED",self.layer_names[0],flush=True)
        return result


def replay_groups(state,groups):
    cache=getattr(state,'_p26_groups',None)
    if cache is not None and cache[0] is groups:
        return cache[1]
    names={cache.prefix for layer in state._graph_qsa_layers
           for cache in (layer.indexer.raw_key_cache,layer.indexer.compressed_key_cache)}
    def transform(group):
        # vLLM can keep mtp.* siblings in a target cache group. MTP
        # consumes this metadata during its first forward in each cycle.
        if (type(group.get_metadata_builder(0)).__name__=="QSAIndexerMetadataBuilder"
                and names.intersection(group.layer_names)
                and all(n in names or n.startswith("mtp.") for n in group.layer_names)):
            print("P26_INDEX",group.layer_names,flush=True)
            return ReplayIndex(group)
        return group
    value=[[transform(g) for g in gs] for gs in groups]
    found={name for gs in value for g in gs if isinstance(g,ReplayIndex) for name in g.layer_names}
    if not names.issubset(found):
        raise ValueError(f'unrecognized QSA groups: {names-found}')
    state._p26_groups=(groups,value)
    return value
