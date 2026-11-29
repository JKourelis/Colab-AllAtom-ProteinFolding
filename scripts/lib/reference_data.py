"""Single source of truth for embedded chemical reference data (PTMs, ligands, ions, glycans, nucleic acid mods).

All SMILES strings are RDKit-validated and sanitized. Loaded with keep_default_na=False
so Sodium ('NA') is never parsed as NaN.
"""

from __future__ import annotations

EMBEDDED_REFERENCE_CSV = """Category,CCD_Code,Name,Short_Code,SMILES,Atom_Count
PTM,SEP,Phosphoserine,pS,,10
PTM,TPO,Phosphothreonine,pT,,11
PTM,PTR,Phosphotyrosine,pY,,16
PTM,MLY,N-Dimethyl-lysine,Kme2,,11
PTM,ALY,N(6)-Acetyllysine,Kac,,12
PTM,HYP,4-Hydroxyproline,Hyp,,8
PTM,M3L,N-Trimethyllysine,Kme3,,12
PTM,MLZ,N-Methyl-lysine,Kme1,,10
PTM,CSD,3-Sulfinoalanine,Csd,,8
PTM,CSO,S-Hydroxycysteine,Cso,,7
PTM,CGU,Gamma-carboxyglutamic acid,Gla,,12
PTM,FME,N-Formylmethionine,fMet,,10
PTM,NEP,N1-Phosphonohistidine,pH1,,14
PTM,HIC,4-Methylhistidine,Hic,,11
PTM,CAS,S-(Dimethylarsenic)cysteine,Cas,,9
Ligand,ATP,Adenosine-5'-triphosphate,ATP,Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O,31
Ligand,ADP,Adenosine-5'-diphosphate,ADP,Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O,27
Ligand,AMP,Adenosine monophosphate,AMP,Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O,23
Ligand,GTP,Guanosine-5'-triphosphate,GTP,Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1,32
Ligand,GDP,Guanosine-5'-diphosphate,GDP,Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1,28
Ligand,GMP,Guanosine monophosphate,GMP,Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1,24
Ligand,CTP,Cytidine-5'-triphosphate,CTP,Nc1ccn([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)n1,29
Ligand,CDP,Cytidine-5'-diphosphate,CDP,Nc1ccn([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)n1,25
Ligand,UTP,Uridine-5'-triphosphate,UTP,O=c1ccn([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1,29
Ligand,UDP,Uridine-5'-diphosphate,UDP,O=c1ccn([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1,25
Ligand,NAD,Nicotinamide-adenine-dinucleotide,NAD,NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1,44
Ligand,NAP,NADP nicotinamide-adenine-dinucleotide phosphate,NAP,NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](OP(=O)(O)O)[C@@H]3O)[C@@H](O)[C@H]2O)c1,48
Ligand,FAD,Flavin-adenine dinucleotide,FAD,Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)c2cc1C,53
Ligand,FMN,Flavin mononucleotide,FMN,Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)O)c2cc1C,31
Ligand,HEM,Protoporphyrin IX containing Fe,Heme,C=Cc1c(C)c2cc3nc(cc4[n-]c(cc5nc(cc1[n-]2)c(C)c5C=C)c(C)c4CCC(=O)O)c(CCC(=O)O)c3C.[Fe+2],43
Ligand,SAH,S-Adenosyl-L-homocysteine,SAH,Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCC[C@H](N)C(=O)O)[C@@H](O)[C@H]1O,26
Ligand,SAM,S-Adenosylmethionine,SAM,C[S+](CC[C@H](N)C(=O)[O-])C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O,27
Ligand,COA,Coenzyme A,CoA,CC(C)(COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O)[C@@H](O)C(=O)NCCC(=O)NCCS,48
Ligand,ACO,Acetyl Coenzyme A,AcCoA,CC(=O)SCCNC(=O)CCNC(=O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O,51
Ligand,PLP,Pyridoxal-5'-phosphate,PLP,Cc1ncc(COP(=O)(O)O)c(C=O)c1O,16
Ligand,TPP,Thiamine diphosphate,TPP,Cc1ncc(C[n+]2csc(CCOP(=O)(O)OP(=O)([O-])O)c2C)c(N)n1,26
Ligand,BTN,Biotin,Biotin,O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12,16
Ligand,MTA,5'-Deoxy-5'-methylthioadenosine,MTA,CSC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O,20
Ligand,THM,Thiamine,Vitamin B1,Cc1ncc(C[n+]2csc(CCO)c2C)c(N)n1,18
Ion,MG,Magnesium ion,Mg2+,[Mg+2],1
Ion,ZN,Zinc ion,Zn2+,[Zn+2],1
Ion,CA,Calcium ion,Ca2+,[Ca+2],1
Ion,FE,Fe (III) ion,Fe3+,[Fe+3],1
Ion,FE2,Fe (II) ion,Fe2+,[Fe+2],1
Ion,MN,Manganese (II) ion,Mn2+,[Mn+2],1
Ion,CU,Copper (II) ion,Cu2+,[Cu+2],1
Ion,NI,Nickel (II) ion,Ni2+,[Ni+2],1
Ion,CO,Cobalt (II) ion,Co2+,[Co+2],1
Ion,K,Potassium ion,K+,[K+],1
Ion,NA,Sodium ion,Na+,[Na+],1
Ion,CL,Chloride ion,Cl-,[Cl-],1
Glycan,NAG,N-Acetyl-D-glucosamine,GlcNAc,CC(=O)N[C@H]1[C@@H](O)O[C@H](CO)[C@@H](O)[C@@H]1O,15
Glycan,BMA,Beta-D-mannose,Man,OC[C@H]1O[C@@H](O)[C@@H](O)[C@@H](O)[C@@H]1O,12
Glycan,MAN,Alpha-D-mannose,Man,OC[C@H]1O[C@H](O)[C@@H](O)[C@@H](O)[C@@H]1O,12
Glycan,FUC,Alpha-L-fucose,Fuc,C[C@@H]1O[C@@H](O)[C@@H](O)[C@H](O)[C@@H]1O,11
Glycan,GAL,Beta-D-galactose,Gal,OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O,12
Glycan,GLC,Alpha-D-glucose,Glc,OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O,12
Glycan,SIA,O-Sialic acid,Neu5Ac,CC(=O)N[C@@H]1[C@@H](O)C[C@](O)(C(=O)O)O[C@H]1[C@H](O)[C@H](O)CO,21
Glycan,FUL,Beta-L-fucose,Fuc,C[C@@H]1O[C@H](O)[C@@H](O)[C@H](O)[C@@H]1O,11
Glycan,XYS,Alpha-D-xylose,Xyl,O[C@@H]1CO[C@H](O)[C@H](O)[C@H]1O,10
Glycan,ARA,Alpha-L-arabinose,Ara,O[C@@H]1CO[C@@H](O)[C@@H](O)[C@@H]1O,10
DNA_Mod,5CM,5-Methyl-2'-deoxycytidine,5mC,,17
DNA_Mod,6OG,O6-Methyl-2'-deoxyguanosine,O6mG,,20
DNA_Mod,8OG,8-Oxo-2'-deoxyguanosine,8oxoG,,20
DNA_Mod,5HC,5-Hydroxymethyl-2'-deoxycytidine,5hmC,,18
DNA_Mod,5FC,5-Formyl-2'-deoxycytidine,5fC,,18
DNA_Mod,5CA,5-Carboxy-2'-deoxycytidine,5caC,,19
DNA_Mod,6MA,N6-Methyl-2'-deoxyadenosine,6mA,,19
DNA_Mod,4MC,N4-Methyl-2'-deoxycytidine,4mC,,17
RNA_Mod,PSU,Pseudouridine,Psi,,17
RNA_Mod,5MC,5-Methylcytidine,m5C,,18
RNA_Mod,M2G,N2-Dimethylguanosine,m22G,,22
RNA_Mod,M7G,7-Methylguanosine,m7G,,21
RNA_Mod,1MA,1-Methyladenosine,m1A,,20
RNA_Mod,5MU,5-Methyluridine,m5U,,18
RNA_Mod,OMC,2'-O-Methylcytidine,Cm,,18
RNA_Mod,OMG,2'-O-Methylguanosine,Gm,,21
RNA_Mod,2MA,2-Methyladenosine,m2A,,20
RNA_Mod,I,Inosine,I,,19
"""
