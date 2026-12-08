# Demo data and reuse

The GitHub demo contains five specimens across eleven analysis routes. The source licenses below cover the third-party measurement data and the identified derivatives shipped in this demo. The original files and their SHA-256 checksums are listed in the [example catalog](../work/mm_next/app/examples/catalog.json).

| Specimen | Included input and reference material | Source and reuse |
| --- | --- | --- |
| Ames I K030iK2 | Original X3P, official grayscale snapshot, grayscale relief, and the official breech-face reference mask | [Iowa State University / CSAFE dataset, CC BY 4.0](https://doi.org/10.25380/iastate.23837100.v1) |
| FBI 061 | Original X3P, derived grayscale relief, and false-colour height display | [Daniel Ott's NIST measurement record](https://tsapps.nist.gov/NRBTD/Studies/CartridgeMeasurement/Details/ca00818a-8c98-4c2f-9c85-5afe46c9ab92) and [NIST data terms](https://www.nist.gov/open/license) |
| Cary Persistence CWCC0005 | Original ring-light and side-light reflectance photographs, also used as a pair | [Mingsi Tong's NIST measurement records](https://tsapps.nist.gov/NRBTD/Studies/Cartridge/Details/eabea13e-1a19-4231-974a-6d55969d1807) and [NIST data terms](https://www.nist.gov/open/license) |
| SYNX-9000 | One simulated view, six registered lighting views with their lighting settings, and simulation-generated reference masks | Generated for this project |
| SINGLE-53011 | One simulated grayscale image for the low-false-positive trial | Generated for this project |

## Attribution and preparation

- **Ames I.** Joseph Zemmels, Heike Hofmann, Alicia Carriquiry, and Susan Vanderplas (2023), *Topographic Scans of Breech Face Impressions on Cartridge Case Primers*, Iowa State University, version 1. The X3P is from `sample_400_balanced/firearmK/K030iK2-2.x3p`. The grayscale snapshot is from `data-summaries/raw-snapshot/K030iK2.png`. The demonstration uses a slope-lit render, a normalized height display, resized thumbnails, and an extracted official mask. The mask is resized with nearest-neighbour sampling for the relief view. CC BY 4.0 allows display, redistribution, and adaptation with attribution, a license link, and a description of changes. [Dataset](https://doi.org/10.25380/iastate.23837100.v1) · [Original snapshot archive](https://ndownloader.figshare.com/files/42400335) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **NIST.** Xiaoyu Alan Zheng (2019), *NIST Ballistics Toolmark Research Database*, National Institute of Standards and Technology, version 1.0. The selected FBI and Cary records identify these individual measurements as NIST measurements. They qualify for NIST's terms for non-SRD works, which permit publication, derivatives, and distribution with attribution and notice of changes. These are U.S. federal government works for U.S. copyright purposes and are supplied as-is under the linked terms. For FBI 061, the demo uses the past slope-lit render from 2026-12-04 and a blue-to-yellow height display mapped over the 2nd–98th valid height percentiles on 2026-12-07. The Cary pair uses the original NIST photographs. The demo thumbnails, preview conversions, and generated mask overlays were curated on 2026-12-07. [Database DOI](https://doi.org/10.18434/M32021) · [Official catalog license field](https://catalog.data.gov/dataset/nist-ballistics-toolmark-research-database-28d82) · [Reuse terms](https://www.nist.gov/open/license)
- **Generated outputs.** Coloured overlays are results of this application. The simulation reference masks come from the simulation generator. The Ames red reference comes from the source dataset's manual mask and depicts its breech-face analysis region.
- **README illustrations.** The workbench screenshot shows the Ames I K030iK2 grayscale snapshot. The comparison figure uses the bundled specimens listed above, with rotation, display rendering, resizing, and colour overlays generated for the demonstration.

The open-access archive from the third-party cartridge-case annotation project identifies the Roboflow export licenses as `Unknown`. The E3 records previously used for thumbnails identify measurements from an external team. These materials and the associated specimen-template atlas are outside the curated demo set. [Third-party annotation archive](https://github.com/jinoAlgon/Cartridge-Case-Image-Analysis-Project/blob/main/masking_catridge-2.zip) · [E3 study record](https://tsapps.nist.gov/NRBTD/Studies/Studies/Details/a023199a-b9f3-4a1a-89e8-c94054a7cf61)

## Runtime attribution

The bundled ONNX Runtime Web assets retain their published license and third-party notices. The grayscale preprocessor also retains the Pillow license for its Pillow-derived bilinear resize implementation. The notices are in the [offline model directory](../outputs/9mm_灰階模型_本機執行/). The [model manifest](../MODEL_SHA256.json) records checksums of the shipped inference assets.

## Assignment grayscale fine masks

The drag model used 252 reviewed positive training specimens. The aperture-shear model used 114 reviewed training specimens. The references include retained public labels and traceable case-by-case revisions. [Source annotation project](https://github.com/jinoAlgon/Cartridge-Case-Image-Analysis-Project)

Six source groups were held out during this round. With reference masks locked before evaluation, mean Dice on original images was 84.94% for drag (115 positive specimens) and 77.49% for aperture shear (68 positive specimens). Across these original scans, 49 drag masks and one aperture-shear mask reached 90% Dice. Both test cohorts contain only confirmed positives, so these results do not estimate the false-positive rate on cases without a mark. Some held specimens appeared in historical evaluations of earlier components.
