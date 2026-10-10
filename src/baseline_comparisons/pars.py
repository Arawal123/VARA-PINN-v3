"""PaRS intentionally unavailable until authoritative equations can be verified."""
SOURCE = 'https://doi.org/10.1021/acs.iecr.6c00048'
BLOCKER = (
    'PaRS cannot be reproduced from the abstract: Pareto weighting equation, '
    'progress reference, regional allocation, update cadence, normalization, '
    'and resampling law are unrecovered. Publisher full text and possible '
    'OpenReview preprint j1J253hU2k were inaccessible. No official code located.'
)


class PaRSUnavailable:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(BLOCKER)
