# Third-party notices and scientific references

## Scope of the software license

Sandor Levente Dudas makes the original GalaxyClass software available under
the [MIT License](LICENSE) starting with the commit that introduces that file.
Keep its copyright and permission notice in copies or substantial portions of
the software. This notice makes no claim about the license under which earlier
commits were originally published.

The MIT grant does not change third-party terms. A review of the tracked
source, tests, documentation and notebooks found no separately identifiable
vendored code, copied third-party documentation, external image files or
embedded notebook images. This review cannot establish the origin of every
snippet. References to external work do not transfer rights to that work.

## Galaxy10 DECaLS and upstream data

**W. Henry Leung and Jo Bovy, Galaxy10 DECaLS, v1, Zenodo, 4 July 2024.**
[Dataset record](https://zenodo.org/records/10845026) ·
[DOI 10.5281/zenodo.10845026](https://doi.org/10.5281/zenodo.10845026) ·
[astroNN dataset documentation](https://astronn.readthedocs.io/en/latest/galaxy10.html)

Obtain `Galaxy10_DECals.h5` separately from Zenodo. The repository does not
distribute the dataset. The SHA-256 in the GalaxyClass production reference
matches the file documented by astroNN. The record also lists a distinct
file named `Galaxy10_DECals_NoDuplicated.h5`.

Zenodo identifies the release as [Creative Commons Attribution 4.0
International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
When sharing covered material, credit the creators and source, retain supplied
notices, link to the license and indicate changes, including previous changes
where supplied. Do not imply endorsement or impose additional legal or
technical restrictions on the licensed rights.

GalaxyClass generates splits, transformed metadata, graph caches and other
outputs. Review what each artifact contains before sharing it. Preserve
applicable source credits and describe transformations when sharing adapted
material. The software license does not automatically cover data-derived
content.

- **Images.** The images come from the DESI Legacy Imaging Surveys.
  For Legacy Surveys layers including DECaLS, display the following credit
  unchanged, clearly and legibly with the image, with active links online. Use the wording
  [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/).
  The survey specifies CC BY 4.0 for these layers. Other viewer layers may
  have different terms. For scientific papers using the data, include the
  full current **Scientific Publication Acknowledgment** on the linked page,
  including survey, facility and funding credits.
- **Classifications.** Credit the Galaxy Zoo volunteers. The dataset combines
  Galaxy Zoo 2 and Galaxy Zoo DECaLS results. The [Galaxy Zoo data
  releases](https://data.galaxyzoo.org/index.html) request the corresponding
  papers listed below. Check the release-specific guidance if using upstream
  catalogs directly.

## Python dependencies

[Direct requirements](requirements.txt) and the [Windows CPU environment
snapshot](requirements-win-amd64-py313-cpu.freeze.txt) specify packages for
separate installation. This repository ships neither their sources nor their
wheels. The following summary compares installed distribution metadata with
license files in that environment. Package-level terms may differ from those
of individual components.

| Direct distribution | Metadata | Installed license evidence |
| --- | --- | --- |
| numpy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | BSD-3-Clause core and component notices |
| scipy | Full license text | BSD-3-Clause core and component notices |
| opencv-python | Apache 2.0 | MIT packaging code, Apache-2.0 OpenCV and separate third-party terms including FFmpeg |
| h5py | BSD-3-Clause | BSD-3-Clause and separate HDF5 notices |
| matplotlib | Matplotlib license text | Matplotlib license agreement and separate DejaVu and STIX font notices |
| ipython | BSD-3-Clause | Modified BSD in COPYING and LICENSE |
| torch | Composite expression | BSD-style three-clause core and separate component licenses |
| torch-geometric | MIT | MIT in the distribution LICENSE |
| scikit-learn | BSD-3-Clause | BSD-3-Clause and additional component notices |
| joblib | BSD-3-Clause | BSD-3-Clause |
| ipykernel | BSD-3-Clause | BSD-3-Clause |
| pytest | MIT | MIT |
| tensorboard | Apache 2.0 | Apache-2.0 with vendored Apache, MIT and BSD-3 notices |
| psutil | BSD-3-Clause | BSD-3-Clause |

The torch expression includes Apache-2.0, Apache-2.0 with LLVM exception,
BSD-2-Clause, BSD-3-Clause, BSL-1.0, ISC, MIT and Zlib. The separate empty
GraphGym utility license file in torch-geometric supplies no additional
terms. The distribution's own MIT text is present.

The other 66 installed distributions include transitive dependencies and
environment tools.

- The installed tensorboard-data-server metadata says Apache 2.0. No local
  license text was found for that distribution. Confirm it before bundling.
- Six distributions lack both License and License-Expression values. Local
  texts indicate three-clause BSD terms for colorama, ipython-pygments-lexers,
  Jinja2 and prompt-toolkit, and MIT for setuptools and wcwidth.
- Examples of component-specific or mixed terms include certifi (MPL-2.0),
  tqdm (MPL-2.0 and MIT), packaging (Apache-2.0 or BSD-2-Clause) and pyzmq
  (BSD-3-Clause with separate notices including ZeroMQ under MPL-2.0).
  The python-dateutil license also describes Apache terms for some code.
- NumPy and SciPy wheel notices cover OpenBLAS, LAPACK and compiler runtime
  terms, including the GCC Runtime Library Exception. OpenCV's third-party
  file includes LGPL terms for FFmpeg. A notice in a wheel does not establish
  that every listed component is active on every platform.

Before distributing a bundled environment, review the exact binaries, source
and modifications. Include applicable license texts, copyright and NOTICE
files and check any source availability, replacement or relinking obligations.
This inventory does not certify legal compatibility of a future bundle.

## Scientific references

Use the dataset citation above for the release itself. The following research
credits are separate from license notices and image credits.

- **Galaxy Zoo classifications** — [Willett et al., Galaxy Zoo 2](https://arxiv.org/abs/1308.3496v2)
  and [Walmsley et al., Galaxy Zoo DECaLS](https://doi.org/10.1093/mnras/stab2093),
  as requested by the respective catalog releases.
- **Related work listed by Zenodo** — [Leung and Bovy, 2019, MNRAS 483, 3255](https://doi.org/10.1093/mnras/sty3217).
- **Imaging survey** — [Dey et al., Overview of the DESI Legacy Imaging Surveys](https://arxiv.org/abs/1804.08657).

### Suggested method and implementation references

- [Martinetz and Schulten, A “Neural-Gas” Network Learns Topologies (1991)](https://www.tcbg.illinois.edu/Publications/Papers/PDF/MART91B/MART91B.pdf).
- [Kipf and Welling, Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) for graph convolution.
- [Fey and Lenssen, Fast Graph Representation Learning with PyTorch Geometric](https://arxiv.org/abs/1903.02428) for the graph learning library.
- [Kingma and Ba, Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) for the optimizer.
