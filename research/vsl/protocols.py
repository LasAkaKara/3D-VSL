"""Signer-disjoint protocols. The four test signers are never read by any protocol."""
from dataclasses import dataclass

DEV_DATABASE = ('001', '003', '004', '007', '008', '009', '010', '018', '021', '025')
DEV_TUNE = ('002', '011', '022', '026')
DEV_REPORT = ('006', '014', '024', '027', '028')
VALIDATION = ('013', '015', '016')
TEST = ('012', '019', '020', '023')
REFERENCE = tuple(sorted(DEV_DATABASE + DEV_TUNE + DEV_REPORT))  # the 19 reference signers


@dataclass(frozen=True)
class Protocol:
    name: str
    signers: tuple    # signers whose takes are loaded (rows)
    database: tuple   # template and metric-training signers
    tune: tuple       # queries used to compare variants
    report: tuple     # queries read once per variant

    def __post_init__(self):
        assert not set(self.signers) & set(TEST), 'test signers are held out'
        assert set(self.database) | set(self.tune) | set(self.report) <= set(self.signers)


PROTOCOLS = {
    # Ablations: 10-signer database, separate tune and report signers.
    'dev': Protocol('dev', REFERENCE, DEV_DATABASE, DEV_TUNE, DEV_REPORT),
    # Role swap: the other 9 reference signers form the database (same rows as dev).
    'swap': Protocol('swap', REFERENCE, tuple(s for s in REFERENCE if s not in DEV_DATABASE),
                     DEV_DATABASE[:5], DEV_DATABASE[5:]),
    # Main results: 19 reference signers as database, 3 validation signers as queries.
    'ref19': Protocol('ref19', tuple(sorted(REFERENCE + VALIDATION)), REFERENCE, VALIDATION, VALIDATION),
}
