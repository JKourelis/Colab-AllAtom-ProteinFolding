"""Unified CSV parser and native input converters for all folding notebooks.

Self-contained (standard library + pandas only) so it can be embedded verbatim
into standalone Colab notebook cells.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from typing import Any

import pandas as pd


# Standard amino-acid and nucleic-acid alphabets
VALID_PROTEIN_AA = set("ACDEFGHIKLMNPQRSTVWYBXZOU")
VALID_DNA_BASES = set("ACGNT")
VALID_RNA_BASES = set("ACGNU")


def _chain_id_for_index(idx: int) -> str:
    """Return Excel-style chain IDs: A..Z, AA..AZ, BA..BZ, ..."""
    letters = []
    n = idx
    while True:
        letters.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(letters))


def sanitize_jobname(name: str) -> str:
    """Create a filesystem-safe job identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._")
    return cleaned or "job"


def sequence_sha256(seq: str) -> str:
    """Canonical SHA-256 hash for an uppercase protein sequence."""
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def is_likely_smiles(value: str, known_ccd_codes: set[str]) -> bool:
    """Classify a ligand string as SMILES vs CCD code accurately.

    - Known CCD codes (case-insensitive) are always CCD.
    - Explicit SMILES punctuation or lowercase aromatic ring atoms (e.g. 'c1ccccc1')
      or simple aliphatic chains ('CCO', 'CCCC') are SMILES.
    - Short 1-5 char uppercase alphanumeric codes (e.g. 'ATP', 'MG', 'SAH', 'LIG1')
      without SMILES punctuation are treated as CCD codes.
    """
    val = value.strip()
    if not val:
        return False
    if val.upper() in known_ccd_codes:
        return False
    # Definite SMILES syntax characters
    if any(ch in val for ch in "()=#[]@/\\+.-"):
        return True
    # Aromatic ring lowercase notation (e.g. c1ccccc1, n1cccc1)
    if any(ch.islower() for ch in val) and re.fullmatch(r"[A-Za-z0-9]+", val):
        return True
    # Pure uppercase aliphatic strings like CCO, CCCC, CCCO (no digits, length >= 3, all organic subset)
    if len(val) >= 3 and re.fullmatch(r"[CNOSPFIBrCl]+", val):
        # Short 3-char uppercase alphanumeric could still be a CCD code if it looks like one;
        # require repeated C/O/N pattern like CCO / CCCC when length <= 3
        if len(val) > 5 or ("CC" in val):
            return True
    return False


class UnifiedCSVProcessor:
    """Parse the unified batch CSV and validate all chains, ligands, ions, PTMs, and constraints."""

    def __init__(self, reference_csv: str):
        self.reference_df = pd.read_csv(
            io.StringIO(reference_csv.strip()),
            dtype=str,
            keep_default_na=False,
        )
        self.ptm_lookup: dict[str, dict[str, Any]] = {}
        self.ligand_lookup: dict[str, dict[str, Any]] = {}
        self.ion_lookup: dict[str, dict[str, Any]] = {}
        self.glycan_lookup: dict[str, dict[str, Any]] = {}
        self.dna_mod_lookup: dict[str, dict[str, Any]] = {}
        self.rna_mod_lookup: dict[str, dict[str, Any]] = {}
        self.all_ccd_codes: set[str] = set()

        for _, row in self.reference_df.iterrows():
            cat = row["Category"].strip()
            ccd = row["CCD_Code"].strip().upper()
            if not ccd:
                continue
            entry = {
                "ccd": ccd,
                "name": row["Name"].strip(),
                "short": row["Short_Code"].strip(),
                "smiles": row["SMILES"].strip(),
                "atom_count": int(row["Atom_Count"]) if row["Atom_Count"].strip().isdigit() else 10,
                "category": cat,
            }
            self.all_ccd_codes.add(ccd)
            if cat == "PTM":
                self.ptm_lookup[ccd] = entry
            elif cat == "Ligand":
                self.ligand_lookup[ccd] = entry
            elif cat == "Ion":
                self.ion_lookup[ccd] = entry
            elif cat == "Glycan":
                self.glycan_lookup[ccd] = entry
            elif cat == "DNA_Mod":
                self.dna_mod_lookup[ccd] = entry
            elif cat == "RNA_Mod":
                self.rna_mod_lookup[ccd] = entry

        self.small_mol_lookup: dict[str, dict[str, Any]] = {
            **self.ligand_lookup,
            **self.ion_lookup,
            **self.glycan_lookup,
        }

    def _parse_modifications(
        self, raw_mods: str, seq_len: int, seq_type: str
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Parse modifications in CCD:POS, CCD_XXX:POS, POS:CCD, or CHAIN:POS:CCD formats."""
        mods: list[dict[str, Any]] = []
        errors: list[str] = []
        raw = str(raw_mods).strip()
        if not raw:
            return mods, errors

        for token in re.split(r"[;,]", raw):
            token = token.strip()
            if not token:
                continue
            parts = [p.strip() for p in token.split(":")]
            ccd: str | None = None
            pos_str: str | None = None
            if len(parts) == 2:
                a, b = parts
                if a.isdigit() and not b.isdigit():
                    pos_str, ccd = a, b
                elif b.isdigit() and not a.isdigit():
                    ccd, pos_str = a, b
                else:
                    errors.append(f"Cannot parse modification '{token}' (expected CCD:POS)")
                    continue
            elif len(parts) == 3:
                # CHAIN:POS:CCD or CHAIN:CCD:POS
                _, b, c = parts
                if b.isdigit():
                    pos_str, ccd = b, c
                elif c.isdigit():
                    ccd, pos_str = b, c
                else:
                    errors.append(f"Cannot parse modification '{token}'")
                    continue
            else:
                errors.append(f"Invalid modification format '{token}'")
                continue

            assert ccd is not None and pos_str is not None
            ccd = re.sub(r"^CCD_", "", ccd.upper())
            pos = int(pos_str)
            if pos < 1 or pos > seq_len:
                errors.append(f"Modification {ccd}:{pos} out of range (1..{seq_len})")
                continue
            mods.append({"ccd": ccd, "position": pos})
        return mods, errors

    def _remap_chain_token(self, token: str, name_to_chains: dict[str, list[str]]) -> str:
        """Exact lookup of a user chain name to its first canonical chain ID."""
        t = token.strip()
        if t in name_to_chains:
            return name_to_chains[t][0]
        return t

    def _parse_pocket(
        self,
        binder_raw: str,
        contacts_raw: str,
        name_to_chains: dict[str, list[str]],
    ) -> tuple[dict[str, Any] | None, list[str]]:
        binder_raw = str(binder_raw).strip()
        contacts_raw = str(contacts_raw).strip()
        if not binder_raw and not contacts_raw:
            return None, []
        errors: list[str] = []
        if not binder_raw or not contacts_raw:
            return None, ["Both pocket_binder and pocket_contacts must be set together"]
        binder = self._remap_chain_token(binder_raw, name_to_chains)
        contacts: list[tuple[str, int]] = []
        for tok in re.split(r"[;,]", contacts_raw):
            tok = tok.strip()
            if not tok:
                continue
            parts = tok.split(":")
            if len(parts) != 2 or not parts[1].strip().isdigit():
                errors.append(f"Invalid pocket contact '{tok}' (expected CHAIN:RES)")
                continue
            ch = self._remap_chain_token(parts[0], name_to_chains)
            contacts.append((ch, int(parts[1].strip())))
        return {"binder": binder, "contacts": contacts}, errors

    def _parse_covalent_bonds(
        self,
        bonds_raw: str,
        name_to_chains: dict[str, list[str]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        bonds_raw = str(bonds_raw).strip()
        if not bonds_raw:
            return [], []
        bonds: list[dict[str, Any]] = []
        errors: list[str] = []
        for tok in re.split(r"[;,]", bonds_raw):
            tok = tok.strip()
            if not tok:
                continue
            parts = [p.strip() for p in tok.split(":")]
            if len(parts) != 6 or not parts[1].isdigit() or not parts[4].isdigit():
                errors.append(
                    f"Invalid covalent bond '{tok}' (expected CHAIN1:RES1:ATOM1:CHAIN2:RES2:ATOM2)"
                )
                continue
            bonds.append(
                {
                    "chain1": self._remap_chain_token(parts[0], name_to_chains),
                    "res1": int(parts[1]),
                    "atom1": parts[2].upper(),
                    "chain2": self._remap_chain_token(parts[3], name_to_chains),
                    "res2": int(parts[4]),
                    "atom2": parts[5].upper(),
                }
            )
        return bonds, errors

    def parse_csv(self, csv_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Parse CSV into (valid_jobs, invalid_jobs)."""
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        df.columns = [c.strip() for c in df.columns]

        valid_jobs: list[dict[str, Any]] = []
        invalid_jobs: list[dict[str, Any]] = []
        seen_names: dict[str, int] = {}

        # Discover max seq slot dynamically (supports seq1..seq20+)
        seq_indices = sorted(
            {
                int(m.group(1))
                for c in df.columns
                for m in [re.fullmatch(r"seq(\d+)", c)]
                if m
            }
        )
        if not seq_indices:
            raise ValueError("CSV must contain at least a 'seq1' column.")

        for row_idx, row in df.iterrows():
            raw_jobname = str(row.get("jobname", "")).strip() or f"job_{row_idx + 1}"
            job_name = sanitize_jobname(raw_jobname)
            if job_name in seen_names:
                seen_names[job_name] += 1
                job_name = f"{job_name}_{seen_names[job_name]}"
            else:
                seen_names[job_name] = 1

            errors: list[str] = []
            warnings: list[str] = []
            entities: list[dict[str, Any]] = []
            name_to_chains: dict[str, list[str]] = {}
            chain_map: dict[str, str] = {}
            next_chain_idx = 0

            for slot in seq_indices:
                seq_val = str(row.get(f"seq{slot}", "")).strip()
                if not seq_val:
                    continue
                raw_type = str(row.get(f"seq{slot}_type", "protein")).strip().lower() or "protein"
                raw_name = str(row.get(f"seq{slot}_name", "")).strip() or f"chain{slot}"
                copies_str = str(row.get(f"seq{slot}_copies", "1")).strip() or "1"
                mods_str = str(row.get(f"seq{slot}_mods", "")).strip()

                if not copies_str.isdigit() or int(copies_str) < 1:
                    errors.append(f"seq{slot}: invalid copies '{copies_str}'")
                    continue
                copies = int(copies_str)

                chain_ids = [_chain_id_for_index(next_chain_idx + i) for i in range(copies)]
                next_chain_idx += copies
                name_to_chains.setdefault(raw_name, []).extend(chain_ids)
                for cid in chain_ids:
                    chain_map[cid] = raw_name

                if raw_type == "protein":
                    clean_seq = re.sub(r"\s+", "", seq_val).upper()
                    bad_chars = set(clean_seq) - VALID_PROTEIN_AA
                    if bad_chars:
                        errors.append(f"seq{slot} ({raw_name}): invalid amino acids {sorted(bad_chars)}")
                        continue
                    mods, mod_errs = self._parse_modifications(mods_str, len(clean_seq), "protein")
                    errors.extend(mod_errs)
                    entities.append(
                        {
                            "type": "protein",
                            "user_name": raw_name,
                            "chain_ids": chain_ids,
                            "copies": copies,
                            "sequence": clean_seq,
                            "seq_sha256": sequence_sha256(clean_seq),
                            "modifications": mods,
                        }
                    )
                elif raw_type in ("dna", "rna"):
                    clean_seq = re.sub(r"\s+", "", seq_val).upper()
                    allowed = VALID_DNA_BASES if raw_type == "dna" else VALID_RNA_BASES
                    bad_chars = set(clean_seq) - allowed
                    if bad_chars:
                        errors.append(f"seq{slot} ({raw_name}): invalid {raw_type.upper()} bases {sorted(bad_chars)}")
                        continue
                    mods, mod_errs = self._parse_modifications(mods_str, len(clean_seq), raw_type)
                    errors.extend(mod_errs)
                    entities.append(
                        {
                            "type": raw_type,
                            "user_name": raw_name,
                            "chain_ids": chain_ids,
                            "copies": copies,
                            "sequence": clean_seq,
                            "modifications": mods,
                        }
                    )
                elif raw_type in ("ligand", "ccd", "smiles", "ion", "glycan"):
                    val = seq_val.strip()
                    upper_val = re.sub(r"^CCD_", "", val.upper())
                    if raw_type == "smiles":
                        lig_mode = "smiles"
                        ccd_code = ""
                        smiles_val = val
                        atom_count = max(1, len(re.findall(r"[A-Za-z]", val)))
                    elif raw_type == "ccd":
                        lig_mode = "ccd"
                        ccd_code = upper_val
                        ref = self.small_mol_lookup.get(ccd_code)
                        smiles_val = ref["smiles"] if ref else ""
                        atom_count = ref["atom_count"] if ref else 20
                    else:
                        if upper_val in self.small_mol_lookup:
                            ref = self.small_mol_lookup[upper_val]
                            lig_mode = "ccd"
                            ccd_code = upper_val
                            smiles_val = ref["smiles"]
                            atom_count = ref["atom_count"]
                        elif is_likely_smiles(val, self.all_ccd_codes):
                            lig_mode = "smiles"
                            ccd_code = ""
                            smiles_val = val
                            atom_count = max(1, len(re.findall(r"[A-Za-z]", val)))
                        else:
                            lig_mode = "ccd"
                            ccd_code = upper_val
                            smiles_val = ""
                            atom_count = 20
                            warnings.append(
                                f"seq{slot} ({raw_name}): '{upper_val}' treated as CCD code (not in embedded table)"
                            )
                    entities.append(
                        {
                            "type": "ligand",
                            "user_name": raw_name,
                            "chain_ids": chain_ids,
                            "copies": copies,
                            "ligand_mode": lig_mode,
                            "ccd": ccd_code,
                            "smiles": smiles_val,
                            "atom_count": atom_count,
                        }
                    )
                else:
                    errors.append(f"seq{slot} ({raw_name}): unsupported seq_type '{raw_type}'")

            if not entities and not errors:
                errors.append("Row contains no sequences")

            pocket, pocket_errs = self._parse_pocket(
                row.get("pocket_binder", ""),
                row.get("pocket_contacts", ""),
                name_to_chains,
            )
            errors.extend(pocket_errs)

            covalent_bonds, bond_errs = self._parse_covalent_bonds(
                row.get("covalent_bonds", ""),
                name_to_chains,
            )
            errors.extend(bond_errs)

            job = {
                "row_index": int(row_idx) + 1,
                "name": job_name,
                "raw_name": raw_jobname,
                "entities": entities,
                "chain_map": chain_map,
                "name_to_chains": name_to_chains,
                "pocket": pocket,
                "covalent_bonds": covalent_bonds,
                "warnings": warnings,
                "errors": errors,
                "tokens": self.count_tokens(entities),
            }
            if errors:
                invalid_jobs.append(job)
            else:
                valid_jobs.append(job)

        return valid_jobs, invalid_jobs

    def count_tokens(self, entities: list[dict[str, Any]]) -> int:
        """Estimate total model tokens (residues + ligand heavy atoms + mod extra atoms)."""
        total = 0
        for ent in entities:
            copies = ent.get("copies", 1)
            if ent["type"] in ("protein", "dna", "rna"):
                base = len(ent["sequence"])
                mod_extra = sum(
                    self.ptm_lookup.get(m["ccd"], {}).get("atom_count", 10)
                    for m in ent.get("modifications", [])
                )
                total += (base + mod_extra) * copies
            elif ent["type"] == "ligand":
                total += ent.get("atom_count", 20) * copies
        return max(total, 1)


# =====================================================================
# Per-tool native format converters (verified against upstream schemas)
# =====================================================================

def to_boltz2_yaml(
    job: dict[str, Any],
    msa_paths: dict[str, str] | None = None,
    single_sequence: bool = False,
    predict_affinity: bool = False,
    affinity_binder: str = "",
) -> dict[str, Any]:
    """Build a Boltz-2 2.2.1 schema-compliant YAML dictionary."""
    msa_paths = msa_paths or {}
    sequences: list[dict[str, Any]] = []
    single_copy_ligands: list[str] = []

    for ent in job["entities"]:
        cids = ent["chain_ids"]
        id_field: Any = cids[0] if len(cids) == 1 else list(cids)
        if ent["type"] in ("protein", "dna", "rna"):
            entry: dict[str, Any] = {"id": id_field, "sequence": ent["sequence"]}
            if ent["modifications"]:
                entry["modifications"] = [
                    {"position": int(m["position"]), "ccd": m["ccd"]}
                    for m in ent["modifications"]
                ]
            if ent["type"] == "protein":
                if single_sequence:
                    entry["msa"] = "empty"
                elif ent["seq_sha256"] in msa_paths:
                    entry["msa"] = msa_paths[ent["seq_sha256"]]
                elif ent["user_name"] in msa_paths:
                    entry["msa"] = msa_paths[ent["user_name"]]
            sequences.append({ent["type"]: entry})
        elif ent["type"] == "ligand":
            entry = {"id": id_field}
            if ent["ligand_mode"] == "ccd" and ent["ccd"]:
                entry["ccd"] = ent["ccd"]
            else:
                entry["smiles"] = ent["smiles"]
            sequences.append({"ligand": entry})
            if len(cids) == 1:
                single_copy_ligands.append(cids[0])

    doc: dict[str, Any] = {"version": 1, "sequences": sequences}

    constraints: list[dict[str, Any]] = []
    for b in job.get("covalent_bonds", []):
        constraints.append(
            {
                "bond": {
                    "atom1": [b["chain1"], int(b["res1"]), b["atom1"]],
                    "atom2": [b["chain2"], int(b["res2"]), b["atom2"]],
                }
            }
        )
    if job.get("pocket"):
        constraints.append(
            {
                "pocket": {
                    "binder": job["pocket"]["binder"],
                    "contacts": [[c, int(r)] for c, r in job["pocket"]["contacts"]],
                }
            }
        )
    if constraints:
        doc["constraints"] = constraints

    if predict_affinity:
        binder_chain = ""
        if affinity_binder:
            binder_chain = job["name_to_chains"].get(affinity_binder, [affinity_binder])[0]
        elif single_copy_ligands:
            binder_chain = single_copy_ligands[0]
        if binder_chain and binder_chain in single_copy_ligands:
            doc["properties"] = [{"affinity": {"binder": binder_chain}}]

    return doc


def to_protenix_json_entry(
    job: dict[str, Any],
    msa_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build one Protenix-v2 (2.0.0) JSON job entry.

    Uses exact Protenix schema:
      - proteinChain / dnaSequence / rnaSequence / ligand
      - covalent_bonds with 1-indexed entity1/copy1/position1/atom1/entity2/copy2/position2/atom2
      - unpairedMsaPath + pairedMsaPath when pre-computed MSAs are supplied
    """
    msa_map = msa_map or {}
    sequences: list[dict[str, Any]] = []
    chain_to_entity_copy: dict[str, tuple[int, int]] = {}

    for entity_idx, ent in enumerate(job["entities"], start=1):
        for copy_idx, cid in enumerate(ent["chain_ids"], start=1):
            chain_to_entity_copy[cid] = (entity_idx, copy_idx)

        if ent["type"] == "protein":
            pc: dict[str, Any] = {
                "sequence": ent["sequence"],
                "count": ent["copies"],
            }
            if ent["modifications"]:
                pc["modifications"] = [
                    {"ptmType": f"CCD_{m['ccd']}", "ptmPosition": int(m["position"])}
                    for m in ent["modifications"]
                ]
            msa_info = msa_map.get(ent["seq_sha256"]) or msa_map.get(ent["user_name"])
            if msa_info:
                if msa_info.get("unpaired"):
                    pc["unpairedMsaPath"] = msa_info["unpaired"]
                if msa_info.get("paired"):
                    pc["pairedMsaPath"] = msa_info["paired"]
            sequences.append({"proteinChain": pc})
        elif ent["type"] == "dna":
            dc: dict[str, Any] = {"sequence": ent["sequence"], "count": ent["copies"]}
            if ent["modifications"]:
                dc["modifications"] = [
                    {"modificationType": f"CCD_{m['ccd']}", "basePosition": int(m["position"])}
                    for m in ent["modifications"]
                ]
            sequences.append({"dnaSequence": dc})
        elif ent["type"] == "rna":
            rc: dict[str, Any] = {"sequence": ent["sequence"], "count": ent["copies"]}
            if ent["modifications"]:
                rc["modifications"] = [
                    {"modificationType": f"CCD_{m['ccd']}", "basePosition": int(m["position"])}
                    for m in ent["modifications"]
                ]
            sequences.append({"rnaSequence": rc})
        elif ent["type"] == "ligand":
            lig_str = (
                f"CCD_{ent['ccd']}"
                if ent["ligand_mode"] == "ccd" and ent["ccd"]
                else ent["smiles"]
            )
            sequences.append({"ligand": {"ligand": lig_str, "count": ent["copies"]}})

    entry: dict[str, Any] = {"name": job["name"], "sequences": sequences}

    if job.get("covalent_bonds"):
        bonds_out = []
        for b in job["covalent_bonds"]:
            if b["chain1"] in chain_to_entity_copy and b["chain2"] in chain_to_entity_copy:
                e1, c1 = chain_to_entity_copy[b["chain1"]]
                e2, c2 = chain_to_entity_copy[b["chain2"]]
                bonds_out.append(
                    {
                        "entity1": e1,
                        "copy1": c1,
                        "position1": int(b["res1"]),
                        "atom1": b["atom1"],
                        "entity2": e2,
                        "copy2": c2,
                        "position2": int(b["res2"]),
                        "atom2": b["atom2"],
                    }
                )
        if bonds_out:
            entry["covalent_bonds"] = bonds_out

    return entry


def to_openfold3_query(
    job: dict[str, Any],
    msa_map: dict[str, dict[str, str]] | None = None,
    use_msas: bool = True,
) -> dict[str, Any]:
    """Build one OpenFold3 0.5.1 Query dictionary (multi-query InferenceQuerySet)."""
    msa_map = msa_map or {}
    chains: list[dict[str, Any]] = []
    for ent in job["entities"]:
        if ent["type"] in ("protein", "dna", "rna"):
            ch: dict[str, Any] = {
                "molecule_type": ent["type"],
                "chain_ids": list(ent["chain_ids"]),
                "sequence": ent["sequence"],
            }
            if ent["modifications"]:
                ch["non_canonical_residues"] = {
                    str(int(m["position"])): m["ccd"] for m in ent["modifications"]
                }
            if ent["type"] == "protein" and use_msas:
                msa_info = msa_map.get(ent["seq_sha256"]) or msa_map.get(ent["user_name"])
                if msa_info:
                    if msa_info.get("unpaired"):
                        ch["main_msa_file_paths"] = [msa_info["unpaired"]]
                    if msa_info.get("paired"):
                        ch["paired_msa_file_paths"] = [msa_info["paired"]]
            chains.append(ch)
        elif ent["type"] == "ligand":
            ch = {
                "molecule_type": "ligand",
                "chain_ids": list(ent["chain_ids"]),
            }
            if ent["ligand_mode"] == "ccd" and ent["ccd"]:
                ch["ccd_codes"] = [ent["ccd"]]
            else:
                ch["smiles"] = ent["smiles"]
            chains.append(ch)

    return {
        "chains": chains,
        "use_msas": bool(use_msas),
    }


def to_intellifold_af3_json(
    job: dict[str, Any],
    msa_text_map: dict[str, dict[str, str]] | None = None,
    model_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Build an AlphaFold 3 JSON input for IntelliFold 2.0.4 (JAX AF3 engine)."""
    msa_text_map = msa_text_map or {}
    seeds = list(model_seeds) if model_seeds else [42]
    sequences: list[dict[str, Any]] = []

    for ent in job["entities"]:
        cids = list(ent["chain_ids"])
        if ent["type"] == "protein":
            msa_info = msa_text_map.get(ent["seq_sha256"]) or msa_text_map.get(ent["user_name"]) or {}
            default_a3m = f">query\n{ent['sequence']}\n"
            entry: dict[str, Any] = {
                "id": cids,
                "sequence": ent["sequence"],
                "unpairedMsa": msa_info.get("unpaired_text", default_a3m),
                "pairedMsa": msa_info.get("paired_text", ""),
                "templates": [],
            }
            if ent["modifications"]:
                entry["modifications"] = [
                    {"ptmType": m["ccd"], "ptmPosition": int(m["position"])}
                    for m in ent["modifications"]
                ]
            sequences.append({"protein": entry})
        elif ent["type"] == "dna":
            entry = {"id": cids, "sequence": ent["sequence"]}
            if ent["modifications"]:
                entry["modifications"] = [
                    {"modificationType": m["ccd"], "basePosition": int(m["position"])}
                    for m in ent["modifications"]
                ]
            sequences.append({"dna": entry})
        elif ent["type"] == "rna":
            entry = {"id": cids, "sequence": ent["sequence"], "unpairedMsa": ""}
            if ent["modifications"]:
                entry["modifications"] = [
                    {"modificationType": m["ccd"], "basePosition": int(m["position"])}
                    for m in ent["modifications"]
                ]
            sequences.append({"rna": entry})
        elif ent["type"] == "ligand":
            entry = {"id": cids}
            if ent["ligand_mode"] == "ccd" and ent["ccd"]:
                entry["ccdCodes"] = [ent["ccd"]]
            else:
                entry["smiles"] = ent["smiles"]
            sequences.append({"ligand": entry})

    doc: dict[str, Any] = {
        "name": job["name"],
        "dialect": "alphafold3",
        "version": 2,
        "modelSeeds": seeds,
        "sequences": sequences,
    }
    if job.get("covalent_bonds"):
        doc["bondedAtomPairs"] = [
            [[b["chain1"], int(b["res1"]), b["atom1"]], [b["chain2"], int(b["res2"]), b["atom2"]]]
            for b in job["covalent_bonds"]
        ]
    return doc


def to_chai1_fasta(job: dict[str, Any]) -> tuple[str, list[str]]:
    """Build a Chai-1 FASTA string (plus optional warnings for missing ligand SMILES)."""
    lines: list[str] = []
    warnings: list[str] = []
    for ent in job["entities"]:
        for cid in ent["chain_ids"]:
            if ent["type"] in ("protein", "dna", "rna"):
                seq = ent["sequence"]
                if ent["modifications"]:
                    # Chai-1 inline PTM notation: replace residue at pos with (CCD)
                    chars = list(seq)
                    for m in sorted(ent["modifications"], key=lambda x: x["position"], reverse=True):
                        idx = int(m["position"]) - 1
                        if 0 <= idx < len(chars):
                            chars[idx] = f"({m['ccd']})"
                    seq = "".join(chars)
                lines.append(f">{ent['type']}|name={cid}")
                lines.append(seq)
            elif ent["type"] == "ligand":
                smi = ent.get("smiles", "")
                if not smi:
                    warnings.append(
                        f"Ligand '{ent['user_name']}' ({ent['ccd']}) has no SMILES for Chai-1; provide SMILES directly."
                    )
                    smi = ent["ccd"]
                lines.append(f">ligand|name={cid}")
                lines.append(smi)
    return "\n".join(lines) + "\n", warnings


def to_esmfold2_spec(
    job: dict[str, Any],
    msa_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable input spec for Biohub ESMFold2 (esm 3.5.0)."""
    msa_map = msa_map or {}
    items: list[dict[str, Any]] = []
    for ent in job["entities"]:
        item: dict[str, Any] = {
            "type": ent["type"],
            "ids": list(ent["chain_ids"]),
            "user_name": ent["user_name"],
        }
        if ent["type"] in ("protein", "dna", "rna"):
            item["sequence"] = ent["sequence"]
            item["modifications"] = [
                {"position": int(m["position"]), "ccd": m["ccd"]}
                for m in ent.get("modifications", [])
            ]
            if ent["type"] == "protein":
                msa_info = msa_map.get(ent["seq_sha256"]) or msa_map.get(ent["user_name"])
                if msa_info and msa_info.get("unpaired"):
                    item["msa_path"] = msa_info["unpaired"]
        elif ent["type"] == "ligand":
            if ent["ligand_mode"] == "ccd" and ent["ccd"]:
                item["ccd"] = [ent["ccd"]]
            else:
                item["smiles"] = ent["smiles"]
        items.append(item)
    return {
        "name": job["name"],
        "sequences": items,
        "pocket": job.get("pocket"),
        "covalent_bonds": job.get("covalent_bonds", []),
        "chain_map": job.get("chain_map", {}),
    }
