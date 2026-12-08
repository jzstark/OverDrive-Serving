"""Add numeric diagnostics after timing; preserve the existing hash evaluator."""
HELPER = '''def plain_output(value):
    if isinstance(value, torch.Tensor):return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):return value.tolist()
    if isinstance(value, dict):return {str(k):plain_output(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):return [plain_output(v) for v in value]
    if isinstance(value, np.generic):return value.item()
    return value


'''


def build(source,destination):
    text=source.read_text()
    point='                    control=[float(control.steer),float(control.throttle),float(control.brake)],'
    assert text.count(point)==1 and text.count('def memory(model):')==1
    text=text.replace('def memory(model):',HELPER+'def memory(model):')
    text=text.replace(point,"                    numeric_outputs=plain_output({k:value[k] for k in ('ego_fut_preds','pw_ego_fut_pred','speed_value','path_value') if k in value}),\n"+point)
    destination.write_text(text)
