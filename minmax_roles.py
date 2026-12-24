"""Explicit parameter ownership for the shared-encoder min-max model."""


def adversary_parameters(adversary, strict=False):
    prefix = 'encoder.' if strict else 'encoder.feedback.'
    return [p for name, p in adversary.named_parameters() if not name.startswith(prefix)]


class MinMaxRoles:
    """Freeze parameters, not computations: edge weights still need gradients.

    The model and adversary share encoder modules. Set the shared encoder mode
    LAST, since calling train/eval on either parent changes that same object.
    """
    def __init__(self, model, adversary, identifier, generator=None):
        self.model, self.adversary = model, adversary
        self.identifier, self.generator = identifier, generator
        self.main = list(model.parameters()) + list(identifier.parameters())
        if generator is not None:
            self.main += list(generator.parameters())
        self.attack = adversary_parameters(adversary, strict=True)
        if {id(p) for p in self.main} & {id(p) for p in self.attack}:
            raise ValueError('Strict min-max optimizer parameters overlap')
        self.original = {id(p): (p, p.requires_grad) for p in self.main+self.attack}

    def activate(self, attack):
        for p, enabled in self.original.values():
            p.grad = None
            p.requires_grad_(False)
        for p in (self.attack if attack else self.main):
            p.requires_grad_(self.original[id(p)][1])
        if attack:
            self.adversary.train()
            self.model.eval()
            self.identifier.eval()
            if self.generator is not None:
                self.generator.eval()
        else:
            self.adversary.eval()
            self.model.train()
            self.identifier.train()
            if self.generator is not None:
                self.generator.train()

    def restore(self):
        for p, enabled in self.original.values():
            p.requires_grad_(enabled)
