"""FlashDrive adapter for the private single-writer phase executor."""
from flashdrive_phase_probe import Ingested


class FlashDrivePhases:
    def __init__(self, model, sample):
        self.model, self.sample = model, sample
        self.original_generate = model._dflash_generate
        self.original_prefill = model._dflash_prefill
        self.capture = self.resume = False
        self.pending = None
        model._dflash_generate = self.capture_generate
        model._dflash_prefill = self.prefill

    def prefill(self, **kwargs):
        return self.pending['prefill'] if self.resume else self.original_prefill(**kwargs)

    def capture_generate(self, **kwargs):
        if not self.capture:
            return self.original_generate(**kwargs)
        fields = ('inputs_embeds','position_ids','cache_position','visual_pos_masks',
                  'deepstack_image_embeds','streaming_attention_mask')
        result = self.original_prefill(**{k:kwargs[k] for k in fields})
        self.pending.update(arguments=kwargs,prefill=result)
        raise Ingested()

    def ingest(self, data):
        assert self.pending is None
        self.pending = dict(data=data)
        self.capture = True
        try:
            self.sample(data=data)
        except Ingested:
            pass
        finally:
            self.capture = False
        assert 'prefill' in self.pending

    def generate(self):
        from flashdrive._base import replace_padding_after_eos
        self.resume = True
        try:
            ids = self.original_generate(**self.pending['arguments'])
        finally:
            self.resume = False
        model = self.model
        ids = replace_padding_after_eos(token_ids=ids,eos_token_id=model.traj_start_token_id,
                                       pad_token_id=model.tokenizer.pad_token_id)
        start = model._find_traj_start_positions(ids)
        length = self.pending['arguments']['input_ids'].shape[1]
        data = self.pending['data']
        result = model._sample_actions_and_format(
            action_start_pos=model.prefill_seq_length+(start-length)+1,
            num_traj_samples=1,num_traj_sets=1,ego_history_xyz=data['ego_history_xyz'],
            ego_history_rot=data['ego_history_rot'],output_ids=ids,return_extra=True,
            diffusion_kwargs=dict(inference_step=8,cache_steps=[3,4,5,6],int_method='euler_with_cache'))
        self.discard()
        return result

    def discard(self):
        self.model._shift_streaming_kv_cache()
        self.pending = None
