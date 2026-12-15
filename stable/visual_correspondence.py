import torch
EPS = 1e-12

def normalize(x):
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
    return x / (x.sum() + EPS)

def mc_score(matrix):
    z = (matrix - matrix.mean()) / (matrix.std(unbiased=False) + EPS)
    return 0.5 * (torch.log_softmax(z, dim=1) + torch.log_softmax(z, dim=0))

def select_objects(maps, attrs, objs, window):
    """CommonCorr -> BC -> mcBC independently per layer; then score mean."""
    scores = []
    bc = None
    for layer in window:
        am = [normalize(x) for x in maps[layer]["a"]]
        om = [normalize(x) for x in maps[layer]["o"]]
        common = normalize(torch.stack(am + om).mean(dim=0))
        am = [normalize(torch.relu(x - common)) for x in am]
        om = [normalize(torch.relu(x - common)) for x in om]
        bc = torch.stack([torch.stack([torch.sqrt(a * o).sum() for o in om]) for a in am])
        scores.append(mc_score(bc))
    score = torch.stack(scores).mean(dim=0)
    selected = {a: int(score[a].argmax()) for a in range(len(attrs))}
    return selected, bc, score

def binding_sign(attrs, objs, syntax, selected):
    if not attrs or not objs or not syntax:
        return 0
    if any(a not in selected or not 0 <= o < len(objs) for a, o in syntax):
        return 0
    return 1 if all(selected[a] == o for a, o in syntax) else -1
