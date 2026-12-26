# Data sources and licenses

The Git repository holds no case text. It ships only identifiers, institutional-outcome
labels, numeric features, and the models' coded decisions.

The source data from which the four samples are built is provided separately, for
replication, in the **data folder**:

https://drive.google.com/drive/folders/1EbMhQMsUnQfzkpFTjTLiWiLOxJ9V2_n-

The data folder is a copy of the files used for the paper. It is provided so that the
samples and prompts can be rebuilt and checked. Every source remains subject to the terms of
its original provider, listed below. For any other use, obtain the data from the original
provider and cite it. The divorce-property and retail marketplace files contain personal
information of the parties: do not pass them on, and do not attempt to identify any person.

| Setting | Source | Terms | In the data folder | In this repository |
|---|---|---|---|---|
| Retail marketplace | VerdictBench (https://huggingface.co/datasets/piggi/VerdictBench; code at https://github.com/YanhuiS/CyberJurors) | CC BY-NC 4.0: non-commercial use only, with attribution to the VerdictBench authors; the original release requires accepting the dataset's conditions; not for re-identification of disputants | `VerdictBench/`: the release's archive parts, unmodified | Dispute identifiers, juror vote counts, institutional outcomes, coded model decisions |
| Housing | Housing Ombudsman Service published decisions (https://www.housing-ombudsman.org.uk/decisions/) | Public decisions of the Housing Ombudsman Service, subject to the publisher's terms of use | `HousingOmbudsman/`: the report pages as published on 8 September 2026 | Report and complaint-head identifiers, recorded findings, numeric record features, coded model decisions |
| Labor | CPEE (https://github.com/LiliizZ/CPEE) | No license stated by the authors; cite Zhao et al. (2022) | `CPEE_dataset/`: the three files of the authors' `CPEE_dataset.zip`, unmodified | Plea and case identifiers, institutional outcomes, numeric record features, coded model decisions |
| Divorce property | China Judgments Online decisions distributed through the third-party `cncases/cases` archive (https://github.com/cncases/cases) | Published court judgments containing personal information | `ChineseDivorcePropertyCJO/`: the divorce-related rows of the eleven annual archives, unmodified | Claim and case identifiers, institutional outcomes, numeric record features, coded model decisions |

The contents of each folder, the original location of each source and the placement the code
expects are described in `data/download/`.

The code in this repository is released under the MIT License (`LICENSE`).
Derived files in `data/derived/`, `decisions/`, and `posttraining/` are provided for
verifying the paper's results and remain subject to the terms of the underlying sources.
