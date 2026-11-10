#import pymoo # multiobjective optimization = moooo

#mport numpy as np


def ESM3Score(sequence, structure):
    protein = ESMProtein(sequence=sequence, )
    protein_tensor = client.encode(protein)
    if isinstance(protein_tensor, ESMProteinError):
        raise protein_tensor
    return client.logits(protein_tensor, LogitsConfig(sequence=True))


