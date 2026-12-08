"""A bounded execution rewrite for the released 0.5B planning input pipeline."""


def freeze_token_registration(transforms):
    targets = [t for t in transforms if type(t).__name__ == 'LoadAnnoatationMixCriticalVQATest']
    assert len(targets) == 1
    transform = targets[0]
    assert transform.use_meta_action and transform.use_gen_token and transform.is_decoupling
    groups = [
        ('<maintain_moderate_speed>', '<stop>', '<maintain_slow_speed>', '<speed_up>',
         '<slow_down>', '<maintain_fast_speed>', '<slow_down_rapidly>'),
        ('<lanefollow>', '<straight>', '<turn_left>', '<change_lane_left>', '<turn_right>', '<change_lane_right>'),
        ('<waypoint_ego>',), ('<path_waypoint_ego>',)]
    tokenizer = transform.tokenizer
    original = tokenizer.add_tokens
    added = [original(list(group), special_tokens=True) for group in groups]
    size = len(tokenizer)
    record = dict(groups=[list(g) for g in groups], added_at_initialization=added,
                  vocabulary_size=size, skipped_calls=0)

    def registered(tokens, special_tokens=False):
        if not special_tokens or tuple(tokens) not in groups or len(tokenizer) != size:
            raise ValueError('token registration differs from frozen MindDrive planning configuration')
        record['skipped_calls'] += 1
        return 0

    tokenizer.add_tokens = registered
    return record
