"""Dataset-specific metadata for the cross-enzyme benchmark.

This module holds everything that differs between targets.  The evaluation
code in `crosseval.py` holds everything that does not, so adding a target is a
data change here rather than a code change there.

The two facts that make a shared registry necessary, both from the
collaborator's README and both easy to get wrong:

1. **Head order is not consistent.**  The joint predictor emits its heads in
   the order of the `DMS_score_*` columns, and the *activity* assay is head B
   for CP2C9, PTEN and VKOR1 but head A for HXK4.  Code that assumes "activity
   is head 0" silently optimises abundance on four of six targets.
2. **Assays are not comparable across targets or across columns.**  Scores are
   log-ratios with no physical unit, meaningful only by rank within one column
   of one protein.  Nothing here may be averaged across targets.

`activity` names the catalytic-activity assay, which is the primary property
for Experiment A.  `secondary` names the property paired with it for the
two-objective Experiment B.  For SRC there are three assays and no abundance
measurement at all; it is handled separately and excluded from the paired
Experiment B table.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Target:
    name: str
    enzyme: str
    csv: str                      # file name within the data directory
    assays: tuple[str, ...]       # DMS_score_* columns, IN HEAD ORDER
    labels: tuple[str, ...]       # short human names, same order
    activity_index: int           # which head is catalytic activity
    secondary_index: int | None   # the property paired with it, if any
    residues: int
    n_variants: int               # as documented; verified by the audit
    source: str
    notes: str = ""
    development: bool = False     # OXDA is the development target

    @property
    def activity(self) -> str:
        return self.assays[self.activity_index]

    @property
    def secondary(self) -> str | None:
        return None if self.secondary_index is None else self.assays[self.secondary_index]

    @property
    def n_assays(self) -> int:
        return len(self.assays)


TARGETS: dict[str, Target] = {
    "OXDA_RHOTO": Target(
        name="OXDA_RHOTO", enzyme="D-amino acid oxidase (Rhodotorula)",
        csv="OXDA_RHOTO.csv",
        assays=("DMS_score_OXDA_RHOTO_Vanella_2023_activity.csv",
                "DMS_score_OXDA_RHOTO_Vanella_2023_expression.csv"),
        labels=("activity", "expression"),
        activity_index=0, secondary_index=1,
        residues=364, n_variants=6387,
        source="Vanella et al. 2023",
        notes="Development dataset; all Phase 1-3 results are on this target. "
              "NOTE 6,387 MEASURED variants, not 6,916 -- the latter is the "
              "size of the single-mutant SPACE (364 residues x 19 "
              "substitutions = 6,916), which is the generator's support and "
              "the row count of the reward table. The two numbers are "
              "different things and were conflated in an earlier draft.",
        development=True),
    "CP2C9_HUMAN": Target(
        name="CP2C9_HUMAN", enzyme="cytochrome P450 2C9",
        csv="CP2C9_HUMAN.csv",
        assays=("DMS_score_CP2C9_HUMAN_Amorosi_2021_abundance.csv",
                "DMS_score_CP2C9_HUMAN_Amorosi_2021_activity.csv"),
        labels=("abundance", "activity"),
        activity_index=1, secondary_index=0,
        residues=490, n_variants=4421,
        source="Amorosi et al. 2021"),
    "HXK4_HUMAN": Target(
        name="HXK4_HUMAN", enzyme="glucokinase",
        csv="HXK4_HUMAN.csv",
        assays=("DMS_score_HXK4_HUMAN_Gersing_2022_activity.csv",
                "DMS_score_HXK4_HUMAN_Gersing_2023_abundance.csv"),
        labels=("activity", "abundance"),
        activity_index=0, secondary_index=1,
        residues=465, n_variants=8255,
        source="Gersing et al. 2022 (activity), 2023 (abundance)",
        notes="Activity is head A here, unlike CP2C9/PTEN/VKOR1."),
    "PTEN_HUMAN": Target(
        name="PTEN_HUMAN", enzyme="PTEN lipid phosphatase",
        csv="PTEN_HUMAN.csv",
        assays=("DMS_score_PTEN_HUMAN_Matreyek_2021.csv",
                "DMS_score_PTEN_HUMAN_Mighell_2018.csv"),
        labels=("abundance", "activity"),
        activity_index=1, secondary_index=0,
        residues=403, n_variants=4839,
        source="Matreyek et al. 2021 (abundance), Mighell et al. 2018 (activity)",
        notes="Column names carry no assay word; the mapping is from the "
              "collaborator's README, not inferable from the file."),
    "VKOR1_HUMAN": Target(
        name="VKOR1_HUMAN", enzyme="VKORC1 reductase",
        csv="VKOR1_HUMAN.csv",
        assays=("DMS_score_VKOR1_HUMAN_Chiasson_2020_abundance.csv",
                "DMS_score_VKOR1_HUMAN_Chiasson_2020_activity.csv"),
        labels=("abundance", "activity"),
        activity_index=1, secondary_index=0,
        residues=163, n_variants=692,
        source="Chiasson et al. 2020",
        notes="Smallest dataset by a wide margin, and its ACTIVITY head is "
              "weak: 0.41 held-out Spearman against 0.74 for abundance. "
              "Flagged by the collaborator; treat its activity with caution."),
    "SRC_HUMAN": Target(
        name="SRC_HUMAN", enzyme="Src tyrosine kinase",
        csv="SRC_HUMAN.csv",
        assays=("DMS_score_SRC_HUMAN_Ahler_2019.csv",
                "DMS_score_SRC_HUMAN_Chakraborty_2023_binding-DAS_25uM.csv",
                "DMS_score_SRC_HUMAN_Nguyen_2022.csv"),
        labels=("activity", "dasatinib_binding", "growth"),
        activity_index=0, secondary_index=1,
        residues=536, n_variants=3356,
        source="Ahler et al. 2019, Chakraborty et al. 2023, Nguyen et al. 2022",
        notes="THREE assays, and they are not three independent objectives: "
              "Ahler 2019 and Nguyen 2022 are both growth-based and correlate "
              "strongly; head B (dasatinib binding) carries the distinct "
              "information. No abundance assay, so SRC is reported separately "
              "and is NOT a drop-in row of the two-objective table."),
}

#: Targets usable for the paired two-objective comparison (Experiment B).
PAIRED = [t for t in TARGETS if t != "SRC_HUMAN"]

#: Every target carries a catalytic-activity assay, so all are usable for A.
ALL = list(TARGETS)
