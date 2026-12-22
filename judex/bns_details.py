"""Plain-language procedural details for BNS sections (punishment, bailability, court)."""

from __future__ import annotations

from dataclasses import dataclass

from judex.catalogue import BNSSection


@dataclass(frozen=True, slots=True)
class BNSProceduralInfo:
    punishment: str
    cognizable: str
    bailable: str
    compoundable: str
    triable_by: str


_SECTION_OVERRIDES: dict[int, BNSProceduralInfo] = {
    64: BNSProceduralInfo("Rigorous imprisonment 10 years to life + fine", "Cognizable", "Non-bailable", "Non-compoundable", "Court of Session"),
    103: BNSProceduralInfo("Death or imprisonment for life + fine", "Cognizable", "Non-bailable", "Non-compoundable", "Court of Session"),
    115: BNSProceduralInfo("Imprisonment up to 1 year, or fine up to Rs 10,000, or both", "Non-cognizable", "Bailable", "Compoundable", "Any Magistrate"),
    126: BNSProceduralInfo("Simple imprisonment up to 1 month, or fine up to Rs 5,000, or both", "Cognizable", "Bailable", "Compoundable", "Any Magistrate"),
    127: BNSProceduralInfo("Imprisonment up to 1 year, or fine up to Rs 5,000, or both", "Cognizable", "Bailable", "Compoundable", "Any Magistrate"),
    137: BNSProceduralInfo("Imprisonment up to 7 years + fine", "Cognizable", "Non-bailable", "Non-compoundable", "Magistrate of the First Class"),
    303: BNSProceduralInfo("Imprisonment up to 3 years, or fine, or both (first offence)", "Cognizable", "Non-bailable", "Compoundable (by owner)", "Any Magistrate"),
    304: BNSProceduralInfo("Imprisonment up to 3 years + fine", "Cognizable", "Non-bailable", "Non-compoundable", "Any Magistrate"),
    308: BNSProceduralInfo("Imprisonment up to 3 years, or fine, or both", "Cognizable", "Non-bailable", "Non-compoundable", "Magistrate of the First Class"),
    309: BNSProceduralInfo("Rigorous imprisonment up to 10 years + fine", "Cognizable", "Non-bailable", "Non-compoundable", "Magistrate of the First Class"),
    316: BNSProceduralInfo("Imprisonment up to 5 years, or fine, or both", "Cognizable", "Non-bailable", "Compoundable (by owner)", "Magistrate of the First Class"),
    318: BNSProceduralInfo("Imprisonment up to 3 years, or fine, or both (up to 7 years if property delivery)", "Cognizable", "Bailable / Non-bailable (by sub-section)", "Compoundable (with Court permission)", "Any Magistrate / First Class"),
    319: BNSProceduralInfo("Imprisonment up to 5 years, or fine, or both", "Cognizable", "Bailable", "Compoundable (by person cheated)", "Any Magistrate"),
    324: BNSProceduralInfo("Imprisonment up to 6 months, or fine, or both", "Non-cognizable", "Bailable", "Compoundable", "Any Magistrate"),
    329: BNSProceduralInfo("Imprisonment up to 3 months / 1 year + fine", "Cognizable", "Bailable", "Compoundable", "Any Magistrate"),
    351: BNSProceduralInfo("Imprisonment up to 2 years, or fine, or both (up to 7 years if threat of death/grievous hurt)", "Non-cognizable", "Bailable", "Compoundable", "Any Magistrate"),
    356: BNSProceduralInfo("Simple imprisonment up to 2 years, or fine, or both, or community service", "Non-cognizable", "Bailable", "Compoundable", "Magistrate of the First Class"),
}

_DEFAULT_INFO = BNSProceduralInfo(
    punishment="Refer to official BNS text for exact term/fine",
    cognizable="Depends on sub-section (check BNSS First Schedule)",
    bailable="Depends on sub-section (check BNSS First Schedule)",
    compoundable="Check BNSS Section 359",
    triable_by="Magistrate / Court of Session (per BNSS Schedule)",
)


def get_bns_procedural_info(section: BNSSection) -> BNSProceduralInfo:
    """Return plain-language procedural details for a BNS section."""
    return _SECTION_OVERRIDES.get(section.number, _DEFAULT_INFO)
