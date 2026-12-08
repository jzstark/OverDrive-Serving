"""Complete uncached stop-token suffix before the trajectory-start forward.

Used with valid_traj_forward; this is a new, task-quality-unqualified backend.
The upstream period-stop branch can append a stop token beyond current_seq_len.
"""


def install_complete_prefix(model):
    original=model._dflash_decode_loop
    def decode(**kwargs):
        ids,current,cached=original(**kwargs)
        if not cached and current < ids.shape[1]:
            import torch
            for position in range(current,ids.shape[1]):
                model._dflash_traj_forward(ids[:,position:position+1],kwargs['position_ids'],
                    torch.tensor([position],device=ids.device,dtype=torch.long))
            current=ids.shape[1]
        return ids,current,cached
    model._dflash_decode_loop=decode

