from concurrent.futures import ThreadPoolExecutor
from image_execution import ImagePreparationRewrite
from token_execution import freeze_token_registration

OPTIONS = {'token': 1, 'camera': 6, 'half': 1, 'compile': 1}

def setup(context):
    import torch
    transforms = context['pipeline'].transforms
    if OPTIONS['token']:
        freeze_token_registration(transforms)
    if OPTIONS['camera']:
        index = next(i for i,t in enumerate(transforms) if type(t).__name__ == 'ResizeCropFlipRotImage')
        original = transforms[index]
        assert not original.training and original.data_aug_conf['rot_lim'] == (0., 0.)
        wrapper = object.__new__(ImagePreparationRewrite)
        wrapper.original = original
        wrapper.pool = ThreadPoolExecutor(max_workers=OPTIONS['camera'])
        transforms[index] = wrapper
    if OPTIONS['half'] or OPTIONS['compile']:
        backbone = context['model'].img_backbone
        if OPTIONS['half']: backbone.half()
        forward = backbone.forward
        if OPTIONS['compile']: forward = torch.compile(forward, mode='reduce-overhead')
        def wrapped(x):
            with torch.autocast('cuda', dtype=torch.float16):
                value = forward(x.half() if OPTIONS['half'] else x)
            return type(value)(v.float() for v in value) if isinstance(value,(list,tuple)) else value.float()
        backbone.forward = wrapped

def run(context, request):
    return context['agent'].run_step(request['input_data'], request['timestamp'])
