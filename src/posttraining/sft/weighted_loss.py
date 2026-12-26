"""Training loss: mean answer-token cross-entropy per example, times fixed normalized sample weights."""


def weighted_loss(logits, targets, weights):
    import torch
    import torch.nn.functional as F
    valid = targets.ne(-100)
    counts = valid.sum(dim=1)
    if (counts == 0).any() or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Missing supervised answer or invalid sample weight')
    token_losses = F.cross_entropy(logits[valid].float(), targets[valid], reduction='none')
    row_ids = valid.nonzero(as_tuple=True)[0]
    totals = token_losses.new_zeros(targets.shape[0]).scatter_add(0, row_ids, token_losses)
    return ((totals / counts) * weights.to(totals)).mean()


def supervised_forward(model, batch):
    # Qwen3.5's logits_to_keep indexes hidden states before the language-model head, which
    # avoids allocating logits over the vocabulary for every position of a 16K-token input.
    batch = dict(batch)
    labels = batch.pop('labels')
    weights = batch.pop('sample_weight')
    targets = labels[:, 1:]
    positions = targets.ne(-100).any(dim=0).nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        raise ValueError('No answer tokens in batch')
    outputs = model(**batch, logits_to_keep=positions, use_cache=False)
    selected_targets = targets[:, positions]
    if outputs.logits.shape[:2] != selected_targets.shape:
        raise ValueError('Installed model does not support indexed logits_to_keep')
    return weighted_loss(outputs.logits, selected_targets, weights), outputs


def self_test():
    """Gradient checks, including batch size 1 and accumulated micro-batches."""
    import torch
    torch.manual_seed(29)
    x = torch.randn(2, 3, 5, requires_grad=True)
    y = torch.tensor([[1, 2, -100], [3, 4, 0]])
    w = torch.tensor([2 / 3, 4 / 3])
    loss = weighted_loss(x, y, w)
    g = torch.autograd.grad(loss, x, retain_graph=True)[0]
    separate = sum(weighted_loss(x[i:i+1], y[i:i+1], w[i:i+1]) / 2 for i in range(2))
    gs = torch.autograd.grad(separate, x, retain_graph=True)[0]
    torch.testing.assert_close(g, gs)
    one = weighted_loss(x[:1], y[:1], torch.ones(1))
    two = weighted_loss(x[:1], y[:1], torch.tensor([2.0]))
    torch.testing.assert_close(two, 2 * one)
    torch.testing.assert_close(torch.autograd.grad(two, x, retain_graph=True)[0],
                               2 * torch.autograd.grad(one, x, retain_graph=True)[0])
    assert g[0, 2].abs().sum() == 0  # padding is not supervised
    try:
        weighted_loss(x, torch.full_like(y, -100), w)
    except ValueError:
        pass
    else:
        raise AssertionError('Missing answer was silently accepted')
    print('Weighted-loss gradient checks passed.', flush=True)


if __name__ == '__main__':
    self_test()
